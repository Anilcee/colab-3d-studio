"""Exercise real process boundaries without downloading weights or requiring CUDA."""
import json
import os
import sys
import threading
import pytest
from fastapi.testclient import TestClient

from studio3d import config, server
from studio3d.workers import env_manager as env, gen_worker


def test_ssd_reuse_resume_change_and_low_space(tmp_path):
    roots = [tmp_path / name for name in ("model", "dino", "rembg")]
    for root in roots:
        root.mkdir()
    src = roots[0] / "weights.bin"
    src.write_bytes(b"abcdefgh")
    cache = tmp_path / "ssd"
    local = gen_worker.stage_weights([src], roots, cache, 0)
    dest = local[0] / src.name
    assert dest.read_bytes() == src.read_bytes()
    stamp = dest.stat().st_mtime_ns
    gen_worker.stage_weights([src], roots, cache, 0)
    assert dest.stat().st_mtime_ns == stamp
    dest.unlink()
    dest.with_name("weights.bin.part").write_bytes(b"abc")
    gen_worker.stage_weights([src], roots, cache, 0)
    assert dest.read_bytes() == b"abcdefgh"
    src.write_bytes(b"replacement")
    assert gen_worker.stage_weights([src], roots, cache, 10**20) == roots
    gen_worker.stage_weights([src], roots, cache, 0)
    assert dest.read_bytes() == b"replacement"


def test_real_worker_preload_reuse_crash_restart(tmp_path, monkeypatch):
    paths = config.detect_paths(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "torch.py").write_text("""
import shutil
from types import SimpleNamespace
shutil.disk_usage = lambda path: SimpleNamespace(free=40 * 1024**3)
class cuda:
    is_available = lambda: True
    get_device_name = lambda i: 'Fake L4'
""")
    (repo / "huggingface_hub.py").write_text("""
def hf_hub_download(*a, **kw): return 'config.json'
def snapshot_download(*a, **kw): raise AssertionError('unexpected download')
""")
    (repo / "config.json").write_text(json.dumps({"args": {"models": {"a": "stub"},
                                                          "rembg_model": {"args": {}}}}))
    header = b'{"w":{"data_offsets":[0,1]}}'
    for name, files in [
        ("Pixal3D-mv", ["stub.json", "stub.safetensors"]),
        ("DINOv3", ["model.safetensors", "config.json", "preprocessor_config.json"]),
        ("BiRefNet", ["model.safetensors", "config.json", "birefnet.py", "BiRefNet_config.py"]),
    ]:
        folder = paths.models / name
        folder.mkdir()
        for file in files:
            data = len(header).to_bytes(8, "little") + header + b"x" if file.endswith(".safetensors") else b"{}"
            (folder / file).write_bytes(data)
    (repo / "inference_mv.py").write_text("""
from pathlib import Path
from types import SimpleNamespace
IMAGE_COND_CONFIGS = {'dino': {}}
def init_pipeline(folder, low_vram):
    assert Path(folder).parent.name == 'pixal3d_mv'
    assert Path(IMAGE_COND_CONFIGS['dino']['model_name']).name == 'dino'
    print('INIT')
    return Pipe()
def make_rembg(pipe): pass
def check_main_view(views): pass
def load_views(*a, **kw): return []
class Pipe:
    pbr_attr_layout = {}
    def run_mv(self, views, seed, **kw):
        if seed == 99: raise RuntimeError('test failure')
        return [SimpleNamespace(vertices=[], faces=[], attrs=[], coords=[])], [512]
""")
    (repo / "o_voxel.py").write_text("""
import numpy as np
from pathlib import Path
class postprocess:
    def to_glb(**kw): return Mesh()
class Mesh:
    bounds = np.array([[0,0,0],[1,1,1]])
    faces = []
    def apply_transform(self, m): pass
    def apply_scale(self, s): pass
    def apply_translation(self, t): pass
    def export(self, path): Path(path).write_bytes(b'test')
""")
    monkeypatch.setattr(env, "ensure_gen_env", lambda *a, **kw: (
        sys.executable, repo, dict(os.environ, PYTHONPATH=str(repo))))
    logs = []
    session = env.GenerationSession()
    opts = dict(engine="pixal3d_mv", seed=42, faces=10, tex=256, res=512, tokens=10, fov=20)
    def call(folder):
        env.run_gen_worker(paths, folder, tmp_path / "out.glb", opts, logs.append, session)
    try:
        call(None)
        proc = session.proc
        assert session.status()["ready"]
        for name in ("front", "back"):
            (tmp_path / f"{name}.png").touch()
        call(tmp_path)
        call(tmp_path)
        assert session.proc is proc and logs.count("INIT") == 1
        assert (tmp_path / "out.glb").read_bytes() == b"test"
        opts["seed"] = 99
        with pytest.raises(RuntimeError, match="test failure"):
            call(tmp_path)
        assert session.proc is None and proc.poll() is not None
        call(None)
        assert logs.count("INIT") == 2
        proc = session.proc
    finally:
        session.close()
    assert proc.poll() is not None


def test_preload_is_background_and_releases_before_rig(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    order = []
    def preload(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        order.append("loaded")
    monkeypatch.setattr(server, "_detect_gpu", lambda: {"available": True})
    monkeypatch.setattr(env, "run_gen_worker", preload)
    app = server.create_app(tmp_path, preload=True)
    manager = app.state.manager
    monkeypatch.setattr(manager.generation, "close", lambda: order.append("released"))
    with TestClient(app) as client:
        assert entered.wait(3)
        assert client.get("/api/model-status").json()["preload"] == "running"
        job = manager.submit("rig", lambda job: order.append("rig"))
        assert job.status == "queued"
        release.set()
        client.get(f"/api/jobs/{job.job_id}/events")
        assert order == ["loaded", "released", "rig"]

def test_preload_failure_does_not_block_next_job(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_detect_gpu", lambda: {"available": True})
    def fail(*a, **kw):
        raise RuntimeError("startup failed")
    monkeypatch.setattr(env, "ensure_gen_env", fail)
    app = server.create_app(tmp_path, preload=True)
    with TestClient(app) as client:
        status = client.get("/api/model-status").json()
        client.get(f"/api/jobs/{status['preload_job_id']}/events")
        status = client.get("/api/model-status").json()
        assert status["preload"] == "error" and not status["engine"]
        assert status["error"] == "startup failed"
        job = app.state.manager.submit("rig", lambda job: {"ok": True})
        client.get(f"/api/jobs/{job.job_id}/events")
        assert job.status == "done"


def test_demo_does_not_preload(tmp_path):
    with TestClient(server.create_app(tmp_path, demo_mode=True, preload=True)) as client:
        assert "preload_job_id" not in client.get("/api/model-status").json()
