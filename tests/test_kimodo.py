import numpy as np
from fastapi.testclient import TestClient

from studio3d import config, server, mesh_ops
from studio3d.workers import animation_worker, kimodo_manager as kimodo


def fake_motion(path):
    names = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"]
    for side in ("Left", "Right"):
        names.extend(side + part for part in
                     ("Leg", "Shin", "Foot", "ToeBase", "Shoulder", "Arm", "ForeArm", "Hand"))
    names.extend(str(i) for i in range(77 - len(names)))
    rest = np.zeros((77, 3))
    rest[names.index("LeftLeg")] = [1, 2, 3]
    rest[names.index("LeftShin")] = [1, 1, 3]
    np.savez(path, names=names, rest=rest, posed_joints=np.tile(rest, (30, 1, 1)),
             global_rot_mats=np.tile(np.eye(3), (30, 77, 1, 1)))


def test_soma_axes_and_legs(tmp_path):
    path = tmp_path / "sample.npz"
    fake_motion(path)
    roles, rest, xyz, rot = animation_worker.soma_track(path)
    assert roles["LeftUpLeg"] == "LeftLeg" and roles["LeftLeg"] == "LeftShin"
    np.testing.assert_allclose(rest[list(roles).index("LeftUpLeg")], [1, -3, 2])
    np.testing.assert_allclose(xyz[0], rest)
    np.testing.assert_allclose(rot[0, 0], np.eye(3))


def test_kimodo_cached_batch(tmp_path, monkeypatch):
    paths = config.detect_paths(tmp_path)
    settings = dict(prompt="A person waves", count=2, duration=3, seed=1, postprocess=False, cpu=True)
    calls = []
    monkeypatch.setattr(kimodo, "sys", type("Platform", (), {"platform": "linux"}))
    monkeypatch.setattr(kimodo, "environment", lambda *_: ("python", {}))
    def run(cmd, cwd, env, **kw):
        assert cmd[-1] == settings["prompt"] and "--no-postprocess" in cmd
        assert env["TEXT_ENCODER_DEVICE"] == "cpu"
        calls.append(cmd)
        for index in (1, 2):
            fake_motion(cwd / f"Kimodo_{index:02}.npz")
    monkeypatch.setattr(kimodo.env, "_stream_cmd", run)
    import pytest
    paths.hf_token = ""
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        kimodo.generate(paths, tmp_path, settings, print)
    for name in ("a", "b"):
        paths.hf_token = "test" if name == "a" else ""
        folder = tmp_path / name
        folder.mkdir()
        assert len(kimodo.generate(paths, folder, settings, print)) == 2
    assert len(calls) == 1


def test_kimodo_api(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_detect_gpu", lambda: {"available": False})
    with TestClient(server.create_app(tmp_path)) as client:
        src = tmp_path / "rig.glb"
        mesh_ops.build_demo_humanoid_glb(src, rigged=True)
        asset = client.post("/api/upload_glb", files={"file": ("rig.glb", src.read_bytes())}).json()
        form = dict(asset_id=asset["asset_id"], anim_pack="kimodo", prompt="A person waves.")
        assert client.post("/api/animate", data=form).status_code == 409
        monkeypatch.setattr(server, "_detect_gpu", lambda: {"available": True, "vram_gb": 15})
        for bad, code in [({"duration": 11}, 422), ({"prompt": "One. Two."}, 400), ({"count": 5}, 422)]:
            assert client.post("/api/animate", data={**form, **bad}).status_code == code
        def generate(paths, staged, settings, log):
            assert settings["cpu"] and settings["prompt"] == "A person waves"
            return [staged / "Kimodo_01.npz"]
        def bake(paths, rig, output, sources, **kw):
            assert sources[0].suffix == ".npz"
            mesh_ops.bake_demo_glb(rig, output)
        monkeypatch.setattr(kimodo, "generate", generate)
        monkeypatch.setattr(kimodo.env, "run_animate_worker", bake)
        job = client.post("/api/animate", data=form).json()["job_id"]
        client.get(f"/api/jobs/{job}/events")
        state = client.get(f"/api/jobs/{job}").json()
        assert state["status"] == "done", state
        assert state["result"]["kimodo"]["seed"] == 42
