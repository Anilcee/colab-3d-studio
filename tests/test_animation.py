import json
import time

import numpy as np
from fastapi.testclient import TestClient

from studio3d.humanoid_map import map_humanoid, role
from studio3d.mesh_ops import _read_binary, bake_demo_glb, build_demo_humanoid_glb, inspect_glb
from studio3d.server import create_app
from studio3d.workers.animation_worker import (bind_alignment, classify_clip,
                                               clean_head_weights, local_rotations,
                                               normalize_clip_name, rigid_armor_weights,
                                               rotation_excursion, sample_times,
                                               smooth_cyclic, stabilize_hips)


def test_two_pass_hip_stabilization_eliminates_walk_jitter():
    # 31-frame closed walk cycle with mild vertical bob + forward root drift + high-freq noise
    t = np.linspace(0.0, 2.0 * np.pi, 31)
    hips = np.column_stack([
        0.02 * np.sin(t),
        np.linspace(0.0, 1.2, 31),  # unwanted forward root drift
        0.50 + 0.04 * np.sin(2 * t) + 0.015 * np.sin(14 * t),
    ])
    # Ankle heads hovering near -0.35 (centered-origin model); swinging foot dips/lifts
    left_z = -0.35 + 0.06 * np.maximum(0.0, np.sin(t))
    right_z = -0.35 + 0.06 * np.maximum(0.0, -np.sin(t))
    stable = stabilize_hips(hips, left_z, right_z, -0.38, -0.38, "walk")

    # Forward root drift removed (in-place loop closed)
    assert np.allclose(stable[0, :2], stable[-1, :2], atol=1e-6)
    # Loop vertical seam closed cleanly
    assert np.isclose(stable[0, 2], stable[-1, 2], atol=1e-6)
    # High-frequency vertical acceleration drastically reduced vs raw noisy signal
    raw_acc = np.max(np.abs(np.diff(hips[:, 2], n=2)))
    stable_acc = np.max(np.abs(np.diff(stable[:, 2], n=2)))
    assert stable_acc < raw_acc * 0.25

    # Airborne Jump preserves full vertical jump arc; Death anchors only frame 0
    jump_hips = np.column_stack([np.zeros(11), np.zeros(11), 0.5 + 0.4 * np.sin(np.linspace(0, np.pi, 11))])
    jump_out = stabilize_hips(jump_hips, np.full(11, -0.38), np.full(11, -0.38), -0.38, -0.38, "airborne")
    assert np.isclose(np.ptp(jump_out[:, 2]), np.ptp(jump_hips[:, 2]), atol=1e-6)

    death_hips = np.column_stack([np.zeros(11), np.zeros(11), np.linspace(0.5, 0.05, 11)])
    death_out = stabilize_hips(death_hips, np.linspace(-0.38, -0.30, 11), np.linspace(-0.38, -0.30, 11),
                               -0.38, -0.38, "death")
    assert np.isclose(death_out[0, 2], 0.5, atol=1e-6)
    assert np.isclose(death_out[-1, 2], 0.05, atol=1e-6)


def test_clip_filtering_sampling_and_rigify_bones():
    assert normalize_clip_name("Armature|Walk.001") == "walk"
    assert classify_clip("Walk_Loop") == "walk"
    assert classify_clip("Death01") == "death"
    assert classify_clip("Jump_Start") == "airborne"
    assert classify_clip("Crouch_Fwd_Loop") == "crouch"
    assert classify_clip("Sword_Attack") == "action"

    # Floating-point duration 30.000002 -> 31 evenly spaced samples (no ceil hitch)
    times = sample_times(0.0, 30.000002)
    assert len(times) == 31 and np.allclose(np.diff(times), np.diff(times)[0])
    assert sample_times(5.0, 5.0) is None

    # Static clip has 0 excursion; moving clip exceeds threshold
    static_q = np.tile([1.0, 0.0, 0.0, 0.0], (10, 1))
    assert rotation_excursion(static_q) == 0.0
    moving_q = np.array([[1.0, 0.0, 0.0, 0.0], [np.cos(0.2), np.sin(0.2), 0.0, 0.0]])
    assert np.isclose(rotation_excursion(moving_q), 0.4, atol=1e-6)

    # Quaternius Rigify DEF-* bones map cleanly
    rigify = ["DEF-hips", "DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-neck", "DEF-head",
              "DEF-shoulder.L", "DEF-upper_arm.L", "DEF-forearm.L", "DEF-hand.L",
              "DEF-thigh.L", "DEF-shin.L", "DEF-foot.L", "DEF-toe.L"]
    assert [role(b) for b in rigify] == [
        "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    ]


def test_rigid_armor_weights():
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
                           ("Foot", .055, 0), ("ToeBase", .02, .21)):
            prev = expected[side + part] = bone(prev, sign*.22, z, y)
    assert len(pos) == 34
    assert map_humanoid(dict(reversed(list(parents.items()))), pos) == expected
    turned = {n: (-x, -y, z) for n, (x, y, z) in pos.items()}
    assert map_humanoid(parents, turned) == expected


def test_walk_run_forward_kinematics(tmp_path):
    from trimesh.transformations import rotation_matrix

    def rot(angle, axis):
        return rotation_matrix(angle, np.eye(3)[axis])[:3, :3]

    # Granit SkinTokens joint heads (Blender Z-up), mirrored about the midline.
    target = {"Neck": np.array([0, -.0251, .2048]), "Head": np.array([0, -.0096, .2513])}
    source = dict(target)
    parents = {"Neck": None, "Head": "Neck"}
    for side, sign in (("Left", 1), ("Right", -1)):
        for chain in (
            [("Shoulder", .062, -.0251, .2009), ("Arm", .1782, -.0251, .1893),
             ("ForeArm", .31, -.0289, .0343), ("Hand", .3836, .0137, -.0935)],
            [("UpLeg", .093, .0292, -.109), ("Leg", .1317, .0408, -.2214),
             ("Foot", .1511, .0176, -.3066), ("ToeBase", .1666, .1028, -.3919)],
        ):
            parent = None
            for i, (part, x, y, z) in enumerate(chain):
                key = side + part
                target[key] = np.array([-sign*x, y, z])
                # T-pose facing -Y, opposite Granit's +Y.
                source[key] = np.array([sign*(i+1), 0., 2.]) if chain[0][0] == "Shoulder" else (
                    np.array([sign*.3, -float(i == 3), 1. - min(i, 2)]))
                parents[key] = parent
                parent = key

    facing, correction = bind_alignment(source, target)
    forward = np.array([0., 1., 0.])
    assert np.allclose(facing @ -forward, forward)
    axes = {k: rot(i*.81, 1) @ rot(i*.32, 2) for i, k in enumerate(parents)}
    model, output = tmp_path / "demo.glb", tmp_path / "clips.glb"
    build_demo_humanoid_glb(model, rigged=True)
    bake_demo_glb(model, output)
    doc, data = _read_binary(output)
    clips = {a["name"]: a for a in doc["animations"]}
    for name, flex in (("Walk", .55), ("Run", 1.35)):
        # Read actual demo swing tracks. The demo has no wrist channels,
        # so supply a known elbow flexion on the T-pose source.
        clip = clips[name]
        angles = {}
        for channel in clip["channels"]:
            if channel["target"]["path"] != "rotation":
                continue
            key = role(doc["nodes"][channel["target"]["node"]]["name"])
            acc = doc["accessors"][clip["samplers"][channel["sampler"]]["output"]]
            offset = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
            q = np.frombuffer(data, "<f4", acc["count"]*4, offset).reshape(-1, 4)
            angles[key] = 2*np.arctan2(q[:, 0], q[:, 3])

        for side, sign in (("Left", 1), ("Right", -1)):
            hands, feet = [], []
            for swing, step, bend in zip(*(angles[side+p] for p in ("Arm", "UpLeg", "Leg"))):
                motion = {k: np.eye(3) for k in parents}
                # Axial twist leaves the T-pose direction invariant, but would
                # swing an uncorrected A-pose forearm behind the torso.
                down = rot(sign*np.pi/2, 1) @ rot(1.2, 0)
                motion[side+"Arm"] = rot(swing, 0) @ down
                motion[side+"ForeArm"] = rot(swing-flex, 0) @ down
                motion[side+"UpLeg"] = rot(step, 0)
                motion[side+"Leg"] = rot(step+bend, 0)
                motion["Neck"] = rot(.22, 0)
                motion[side+"Shoulder"] = rot(-.13, 2)
                local = local_rotations(motion, facing, correction, parents, axes)
                # Reconstruct joint positions from local rotations, as in the viewer.
                world, pos = {}, {}
                for k, parent in parents.items():
                    world[k] = axes[k] @ local[k] @ axes[k].T
                    pos[k] = target[k]
                    if parent:
                        world[k] = world[parent] @ world[k]
                        link = target[k] - target[parent]
                        pos[k] = pos[parent] + world[parent] @ link
                        assert np.isclose(np.linalg.norm(pos[k]-pos[parent]), np.linalg.norm(link))

                def link(a, b):
                    return pos[side+b] - pos[side+a]

                upper, lower = link("Arm", "ForeArm"), link("ForeArm", "Hand")
                assert lower @ forward > 0
                assert np.cross(upper, lower)[0] > 0
                for vector, angle in ((upper, swing), (lower, swing-flex),
                                      (link("UpLeg", "Leg"), step), (link("Leg", "Foot"), step+bend)):
                    expected = np.array([0., -np.sin(angle), -np.cos(angle)])
                    assert np.allclose(vector / np.linalg.norm(vector), expected, atol=1e-6)
                assert np.cross(link("UpLeg", "Leg"), link("Leg", "Foot"))[0] <= 1e-7
                assert link("Foot", "ToeBase") @ forward > 0
                hands.append(link("Arm", "Hand") @ forward)
                feet.append(link("UpLeg", "Foot") @ forward)
            assert max(hands) > .12
            assert min(feet) < -.07 and max(feet) > .07
            assert np.argmax(hands) == np.argmin(feet)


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

        def fake_worker(paths, rig, target, custom, *, on_log):
            received.append(custom.read_bytes())
            target.write_bytes(custom.read_bytes())

        monkeypatch.setattr("studio3d.workers.env_manager.run_animate_worker", fake_worker)
        wait("/api/animate", files={"anim_file": ("motion.glb", output.read_bytes())})
        assert received == [output.read_bytes()]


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
    assert set(json.loads(calls[0][-1])) == {"target", "sources", "output", "curated"}
    assert len(calls) == 3 and all(cmd[0] == str(py) for cmd in calls)
    assert downloads == [
        "https://raw.githubusercontent.com/J-Ponzo/gltf-universal-animation-library/main/glTF/AnimationLibrary_Godot_Standard.gltf",
        "https://raw.githubusercontent.com/J-Ponzo/gltf-universal-animation-library/main/glTF/AnimationLibrary_Godot_Standard.bin",
    ]
    assert json.loads(calls[0][-1]) == json.loads(calls[1][-1])
    assert json.loads(calls[0][-1])["curated"] is True
    for name in json.loads(calls[0][-1])["sources"]:
        assert Path(name).parent == paths.models / "Animations" / "quaternius_v1"
    assert json.loads(calls[2][-1])["sources"] == [str(custom)]
    assert json.loads(calls[2][-1])["curated"] is False
