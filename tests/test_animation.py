import json
import time

import numpy as np
from fastapi.testclient import TestClient

from studio3d.humanoid_map import map_humanoid, role
from studio3d.mesh_ops import _read_binary, build_demo_humanoid_glb, inspect_glb
from studio3d.server import create_app
from studio3d.workers.animation_worker import PROFILES, clean_head_weights, rigid_armor_weights


def test_animation_profiles():
    assert PROFILES["standard"] == {}
    assert PROFILES["heavy"] == {
        "LeftShoulder": 0, "RightShoulder": 0, "Neck": 0, "Head": .25,
        "Spine": .75, "Spine1": .55, "Spine2": .40,
    }
    surface = {"Head": .85, "Neck": .15}
    rigid = {"Head", "LeftShoulder", "RightShoulder"}
    hardened = rigid_armor_weights(surface, rigid)
    assert np.isclose(hardened["Head"], .97)
    assert np.isclose(sum(hardened.values()), 1)
    for weights in ({"Head": .55, "Neck": .45}, {"Leg": .9, "Foot": .1}):
        assert rigid_armor_weights(weights, rigid) == weights


def test_clean_head_weights():
    leaks = {"LeftArm", "RightArm", "LeftShoulder", "RightShoulder"}
    weights = {"Head": .35, "Neck": .25, **dict.fromkeys(leaks, .1)}
    cleaned = clean_head_weights(weights, "Head", leaks)
    assert set(cleaned) == {"Head", "Neck"}
    assert np.isclose(cleaned["Head"], .35 / .60)
    assert np.isclose(sum(cleaned.values()), 1)
    for untouched in ({"Head": .34, "Neck": .33, "LeftArm": .33},
                      {"Head": .4, "LeftArm": .6}, {"RightShoulder": 1}, {}):
        assert clean_head_weights(untouched, "Head", leaks) == untouched


def test_named_bones_are_not_reused_by_inference():
    parents = {"Hips": None, "Head": "Hips"}
    positions = {"Hips": (0, 0, 1), "Head": (0, 0, 2)}
    for x in (-1, 1):
        parent = "Hips"
        for z in (.9, .5, .1):
            name = f"joint_{x}_{z}"
            parents[name] = parent
            positions[name] = (x * .2, 0, z)
            parent = name
    mapping = map_humanoid(parents, positions)
    assert mapping["Head"] == "Head" and "LeftLeg" in mapping
    assert len(set(mapping.values())) == len(mapping)



def test_mixamo_and_ue():
    names = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
    names += [s + k for s in ("Left", "Right") for k in
              ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")]
    expected = {n: "mixamorig:" + n for n in names}
    assert map_humanoid(dict.fromkeys(expected.values()), {}) == expected
    assert [role(k) for k in ("pelvis", "spine_01", "upperarm_l", "calf_r", "ball_l")] == [
        "Hips", "Spine", "LeftArm", "RightLeg", "LeftToeBase"]


def test_stocky_34_bones():
    parents, pos = {}, {}

    def bone(parent, x, z, y=0):
        n = f"bone_{len(pos)}"
        pos[n] = (x, y, z)
        parents[n] = parent
        return n

    hips = bone(None, 0, .38)
    expected = {"Hips": hips}
    prev = hips
    for part, z in zip(("Spine", "Spine1", "Spine2", "Neck", "Head"), (.55, .84, 1.2, 1.4, 1.62)):
        prev = expected[part] = bone(prev, 0, z)
    for side, sign in (("Right", 1), ("Left", -1)):
        prev = expected["Spine2"]
        for part, x, z in (("Shoulder", .12, 1.2), ("Arm", .4, 1.2),
                           ("ForeArm", .81, .9), ("Hand", 1.04, .54)):
            prev = expected[side + part] = bone(prev, sign*x, z)
        for finger in range(3):
            tip = bone(prev, sign*1.07, .47, finger*.04)
            bone(tip, sign*1.1, .4, finger*.04)
        prev = hips
        for part, z, y in (("UpLeg", .34, 0), ("Leg", .19, -.02),
                           ("Foot", .055, 0), ("ToeBase", .02, -.21)):
            prev = expected[side + part] = bone(prev, sign*.22, z, y)
    assert len(pos) == 34
    assert map_humanoid(dict(reversed(list(parents.items()))), pos) == expected


def test_demo_animate(tmp_path, monkeypatch):
    with TestClient(create_app(workspace_dir=tmp_path, demo_mode=True)) as client:
        source = tmp_path / "model.glb"
        build_demo_humanoid_glb(source)
        asset = client.post("/api/upload_glb", files={"file": ("model.glb", source.read_bytes())}).json()
        form = {"asset_id": asset["asset_id"]}
        assert client.post("/api/animate", data=form).status_code == 400

        def wait(url, **kwargs):
            response = client.post(url, data=form, **kwargs)
            assert response.status_code == 200, response.text
            for _ in range(100):
                state = client.get("/api/jobs/" + response.json()["job_id"]).json()
                if state["status"] == "done":
                    return state["result"]
                assert state["status"] != "error", state
                time.sleep(.05)
            raise AssertionError("timeout")

        wait("/api/rig")
        invalid = client.post("/api/animate", data={**form, "anim_profile": "unknown"})
        assert invalid.status_code == 400 and "profil" in invalid.json()["detail"]
        assert client.post("/api/animate", data=form, files={
            "anim_file": ("empty.glb", source.read_bytes())}).status_code == 400
        result = wait("/api/animate")
        item = client.get("/api/assets").json()["assets"][0]
        assert result["animated_file"].endswith("_animated.glb")
        manifest = json.loads(next(tmp_path.rglob("manifest.json")).read_text(encoding="utf8"))
        output = tmp_path / "download.glb"
        output.write_bytes(client.get(item["urls"]["animated_glb"]).content)
        info = inspect_glb(output)
        assert info["rigged"]
        assert info["animations"] == manifest["animations"] == ["Idle", "Walk", "Run", "Jump"]
        doc, binary = _read_binary(output)

        def values(i):
            a = doc["accessors"][i]
            view = doc["bufferViews"][a["bufferView"]]
            return np.frombuffer(binary, "<f4", view["byteLength"] // 4, view["byteOffset"]).reshape(a["count"], -1)

        for clip in doc["animations"]:
            assert clip["channels"]
            for channel in clip["channels"]:
                assert channel["target"]["node"] in doc["skins"][0]["joints"]
                sampler = clip["samplers"][channel["sampler"]]
                t, v = values(sampler["input"]), values(sampler["output"])
                assert len(t) == len(v) and np.all(np.diff(t[:, 0]) > 0)
                assert np.ptp(v, axis=0).max() > 0
                if channel["target"]["path"] == "rotation":
                    assert np.allclose(np.linalg.norm(v, axis=1), 1)

        received = []

        def fake_worker(paths, rig, target, custom, *, on_log, anim_profile):
            received.append(anim_profile)
            target.write_bytes(custom.read_bytes())

        monkeypatch.setattr("studio3d.workers.env_manager.run_animate_worker", fake_worker)
        form["anim_profile"] = "heavy"
        wait("/api/animate", files={"anim_file": ("motion.glb", output.read_bytes())})
        assert received == ["heavy"]


def test_animate_worker_reuses_rig_and_cached_downloads(tmp_path, monkeypatch):
    import io
    import os
    from pathlib import Path

    from studio3d.config import detect_paths
    from studio3d.workers import env_manager as env

    paths = detect_paths(tmp_path)
    py = paths.envs_root / "rig_mia/venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True)
    py.touch()
    calls, downloads = [], []

    def download(url, timeout):
        downloads.append(url)
        return io.BytesIO(b"fixture")

    monkeypatch.setattr(env, "_legacy_frozen_towers_dir", lambda: None)
    monkeypatch.setattr(env, "_python_ok", lambda exe, check, e: exe == py and check == "import bpy")
    monkeypatch.setattr(env.urllib.request, "urlopen", download)
    monkeypatch.setattr(env, "_stream_cmd", lambda args, **kwargs: calls.append(args))
    custom = tmp_path / "UAL1_Standard.glb"
    for source in (None, None, custom):
        env.run_animate_worker(paths, tmp_path / "rig.glb", tmp_path / "output.glb", source)
    env.run_animate_worker(paths, tmp_path / "rig.glb", tmp_path / "output.glb", custom,
                           anim_profile="heavy")
    assert json.loads(calls[0][-1])["anim_profile"] == "standard"
    assert json.loads(calls[3][-1])["anim_profile"] == "heavy"
    assert len(calls) == 4 and all(cmd[0] == str(py) for cmd in calls)
    assert downloads == [f"https://raw.githubusercontent.com/mrdoob/three.js/r170/examples/models/gltf/{n}.glb"
                         for n in ("Soldier", "Xbot")]
    assert json.loads(calls[0][-1]) == json.loads(calls[1][-1])
    for name in json.loads(calls[0][-1])["sources"]:
        assert Path(name).parent == paths.models / "Animations"
    assert json.loads(calls[2][-1])["sources"] == [str(custom)]
