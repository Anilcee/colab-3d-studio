import io
import json
import socket
import struct
import sys
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from skills.studio3d import cli
from studio3d import config, mesh_ops, server, tunnel
from studio3d.workers import env_manager as env


def front():
    stream = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(stream, "PNG")
    return {"front": ("view.png", stream.getvalue())}


def test_multi_seed_winner_and_original(tmp_path, monkeypatch):
    scores = iter([45, 93, 93, 72])
    seeds = []

    def generate(**kwargs):
        seeds.append(kwargs["options"]["seed"])
        mesh_ops.build_demo_humanoid_glb(kwargs["glb_path"])

    monkeypatch.setattr(server, "_detect_gpu", lambda: {"available": True})
    monkeypatch.setattr(env, "run_gen_worker", generate)
    monkeypatch.setattr(server, "run_post_gen_qa", lambda *a, **kw: dict(score_100=next(scores), mean_iou=.8))
    with TestClient(server.create_app(tmp_path)) as client:
        for count in (0, 5):
            assert client.post("/api/generate", files=front(), data={"candidate_count": count}).status_code == 422
        data = {"candidate_count": 4, "seed": 9, "auto_align": False}
        job = client.post("/api/generate", files=front(), data=data).json()["job_id"]
        events = client.get(f"/api/jobs/{job}/events")
        assert '"status": "done"' in events.text
        result = client.get(f"/api/jobs/{job}").json()["result"]
        assert seeds == [9, 10, 11, 12]
        assert result["settings"]["seed"] == 10
        assert [item["is_best"] for item in result["candidates"]] == [False, True, False, False]
        assets = client.get("/api/assets").json()["assets"]
        assert len(assets) == 4
        assert [x["asset_id"] for x in assets if x["is_best"]] == [result["asset_id"]]
        optimized = client.post("/api/optimize", data={"asset_id": result["asset_id"]})
        assert optimized.json()["glb_file"].endswith("_optimized.glb")


def test_optimize_rig_versions_and_delete(tmp_path):
    src = tmp_path / "test.glb"
    mesh_ops.build_demo_humanoid_glb(src)
    with TestClient(server.create_app(tmp_path, demo_mode=True)) as client:
        upload = client.post("/api/upload_glb", files={"file": ("test.glb", src.read_bytes())}).json()
        asset_id = upload["asset_id"]
        job = client.post("/api/rig", data={"asset_id": asset_id}).json()["job_id"]
        client.get(f"/api/jobs/{job}/events")
        urls = client.get("/api/assets").json()["assets"][0]["urls"]
        assert client.get(urls["glb"]).content == src.read_bytes()
        assert client.get(urls["rigged_glb"]).content != src.read_bytes()
        response = client.post("/api/optimize", data={"asset_id": asset_id, "rigged": True})
        assert response.is_success, response.text
        item = response.json()
        assert item["glb_info"]["joints"] == 11
        path = tmp_path / "outputs" / item["asset_id"] / item["glb_file"]
        mesh = mesh_ops.load_trimesh(path)
        assert mesh.bounds[0, 1] == pytest.approx(0, abs=1e-6)
        assert mesh.extents[1] == pytest.approx(1.8)
        raw = path.read_bytes()
        doc = json.loads(raw[20:20 + struct.unpack_from("<I", raw, 12)[0]])
        assert doc["nodes"][-1]["rotation"] == [0, 1, 0, 0]
        mat = doc["materials"][0]["pbrMetallicRoughness"]
        assert mat["metallicFactor"] == 0 and mat["roughnessFactor"] == 1
        assert client.delete("/api/assets/..%5Coutputs").status_code == 404
        assert client.post("/api/optimize", data={"asset_id": "../outputs"}).status_code == 404
        assert client.delete("/api/assets/" + asset_id).is_success
        assert client.get(urls["glb"]).status_code == 404
        assert client.delete("/api/assets/" + asset_id).status_code == 404
        assert path.is_file()


def test_island_cleanup_and_scene_fallback(tmp_path, monkeypatch):
    body = trimesh.creation.icosphere(subdivisions=4)
    speck = trimesh.creation.box().apply_translation([0, 10, 0])
    src, dest = tmp_path / "a.glb", tmp_path / "b.glb"
    trimesh.util.concatenate([body, speck]).export(str(src))
    assert mesh_ops.optimize_glb(src, dest)["removed_islands"] == 1
    monkeypatch.setattr(trimesh.Scene, "to_geometry", None, raising=False)
    mesh = mesh_ops.load_trimesh(dest)
    assert len(mesh.faces) == len(body.faces)
    assert np.max(mesh.vertices[:, 1]) == pytest.approx(1.8)
    assert mesh.extents[1] == pytest.approx(1.8)


def test_cancel_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MAX_PENDING", 2)
    app = server.create_app(tmp_path, demo_mode=True)
    started, unblock = threading.Event(), threading.Event()
    with TestClient(app) as client:
        active = app.state.manager.submit("test", lambda job: (started.set(), unblock.wait(10)))
        try:
            assert started.wait(2)
            assert client.post(f"/api/jobs/{active.job_id}/cancel").status_code == 409
            assert client.post("/api/jobs/absent/cancel").status_code == 404
            for _ in range(2):
                job = client.post("/api/generate", files=front()).json()["job_id"]
                assert client.post(f"/api/jobs/{job}/cancel").json()["status"] == "cancelled"
                assert "cancelled" in client.get(f"/api/jobs/{job}/events").text
                assert not list((tmp_path / ".scratch/jobs_cache").iterdir())
        finally:
            unblock.set()
    assert not app.state.manager._thread.is_alive()


def test_cli_cancel(monkeypatch):
    def handle(request):
        assert request.method == "POST" and request.url.path == "/api/jobs/test/cancel"
        return httpx.Response(200, json={"status": "cancelled"})
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handle), **kw))
    assert cli.main(["cancel", "--job-id", "test"]) == 0


def test_server_restart_and_port_collision(tmp_path):
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        app = server.create_app(tmp_path, demo_mode=True)
        with tunnel.local_server(app, port) as (actual, thread):
            assert actual != port and thread.is_alive()
        assert not thread.is_alive() and not app.state.manager._thread.is_alive()
    with tunnel.local_server(server.create_app(tmp_path, demo_mode=True), port) as (actual, thread):
        assert actual == port
    assert not thread.is_alive()


def test_token_scope_and_redaction(tmp_path):
    paths = config.detect_paths(tmp_path)
    paths.hf_token = "private-test-value"
    base = env._build_worker_env(paths, paths.envs_root, "gen")
    assert "HF_TOKEN" not in base and paths.hf_token not in repr(paths)
    runtime = env._model_env(paths, base)
    assert runtime["HF_TOKEN"] == paths.hf_token
    logs = []
    env._stream_cmd([sys.executable, "-c", "import os; print(os.environ['HF_TOKEN'])"],
                    env=runtime, on_log=logs.append)
    assert logs == ["[gizli]"]


def test_mixamo_and_bpy_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "_attach_rig_weight_links", lambda *a: None)
    monkeypatch.setattr(env, "_rig_file_ok", lambda p: p.suffix == ".pth")
    def fail(*a, **kw):
        raise RuntimeError("403")
    monkeypatch.setattr(env, "_stream_cmd", fail)
    with pytest.raises(RuntimeError, match="HF_TOKEN.*Mixamo"):
        env._ensure_rig_weights(config.detect_paths(tmp_path), "make_it_animatable", Path("python"), tmp_path, {}, None)
    monkeypatch.setattr(sys, "platform", "linux")
    def missing(lib):
        raise OSError(lib)
    monkeypatch.setattr(env.ctypes, "CDLL", missing)
    with pytest.raises(RuntimeError, match="libgl1 libxi6 libxrender1"):
        env._ensure_headless_libs(None)


def test_t4_restrictions(monkeypatch, tmp_path):
    paths = config.detect_paths(tmp_path)
    monkeypatch.setattr(env, "detect_gpu_tag", lambda: "t4")
    with pytest.raises(RuntimeError, match="L4"):
        env.ensure_gen_env(paths, "trellis2")
    with pytest.raises(RuntimeError, match="T4"):
        env.ensure_rig_env(paths, "skintokens")


def test_broken_fbx(tmp_path):
    fbx = tmp_path / "bones.fbx"
    fbx.write_bytes(b"<html>" + bytes(2000))
    assert not env._rig_file_ok(fbx)
    fbx.write_bytes(b"Kaydara FBX Binary" + bytes(2000))
    assert env._rig_file_ok(fbx)


def test_protect_busy_asset(tmp_path, monkeypatch):
    monkeypatch.setattr(server.JobManager, "_worker_loop", lambda self: None)
    src = tmp_path / "sample.glb"
    mesh_ops.build_demo_humanoid_glb(src)
    with TestClient(server.create_app(tmp_path, demo_mode=True)) as client:
        asset = client.post("/api/upload_glb", files={"file": (src.name, src.read_bytes())}).json()
        key = asset["asset_id"]
        job = client.post("/api/rig", data={"asset_id": key}).json()["job_id"]
        assert client.delete("/api/assets/" + key).status_code == 409
        assert client.post(f"/api/jobs/{job}/cancel").is_success
        assert client.delete("/api/assets/" + key).is_success
