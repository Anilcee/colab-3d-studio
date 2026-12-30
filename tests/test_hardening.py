import io
import json
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from skills.studio3d import cli
from studio3d import config, server, tunnel
from studio3d.cv_tools import align_multiview_images
from studio3d.mesh_ops import load_trimesh
from studio3d.workers import env_manager as env, gen_worker, rig_worker, snapshots


def test_colab_explicit_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setattr(config.StudioPaths, "ensure_dirs", lambda self: None)
    paths = config.detect_paths(tmp_path)
    for directory in (paths.jobs_cache, paths.envs_root):
        assert directory.parent == Path("/content/studio3d_runtime")


def test_session(tmp_path, monkeypatch):
    paths = config.StudioPaths(tmp_path / "drive", tmp_path / "ssd", True)
    monkeypatch.setenv("STUDIO3D_TOKEN", "private")
    client = TestClient(server.create_app(paths=paths))
    assert client.get("/health").json() == {"status": "ok"}
    for path in ("/", "/api/status", "/api/jobs/x/events", "/api/files/a/b", "/static/app.js"):
        assert client.get(path).status_code == 401
    assert client.get("/api/assets", headers={"Authorization": "Bearer private"}).is_success
    assert client.get("/?token=wrong").status_code == 401
    assert "httponly" in client.get("/?token=private", follow_redirects=False).headers["set-cookie"].lower()
    assert client.get("/api/status").json()["workspace"] == str(paths.root)
    assert not (paths.root / ".scratch").exists()


def test_upload_limits_and_queue(tmp_path, monkeypatch):
    paths = config.detect_paths(tmp_path, demo_mode=True)
    client = TestClient(server.create_app(paths=paths))
    assert client.post("/api/rig", data={"asset_id": "a", "rig_engine": "../x"}).status_code == 400
    (tmp_path / "outputs_bad").mkdir()
    assert client.post("/api/rig", data={"asset_id": "../outputs_bad"}).status_code == 404
    for api in ("generate", "preflight"):
        assert client.post("/api/" + api, files={"front": b"no"}).status_code == 400
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "PNG")
    files = {"front": ("a.png", buf.getvalue())}
    monkeypatch.setattr(server, "MAX_PIXELS", 99)
    assert client.post("/api/generate", files=files).status_code == 413
    monkeypatch.setattr(server, "MAX_PIXELS", 100)
    monkeypatch.setattr(server, "MAX_IMAGE_BYTES", 2)
    assert client.post("/api/generate", files=files).status_code == 413
    assert not list(paths.jobs_cache.iterdir())
    monkeypatch.setattr(server, "MAX_IMAGE_BYTES", 1000)
    monkeypatch.setattr(server, "MAX_PENDING", 1)
    monkeypatch.setattr(server.JobManager, "_worker_loop", lambda self: None)
    client = TestClient(server.create_app(paths=paths))
    assert client.post("/api/generate", files=files).is_success
    assert client.post("/api/generate", files=files).status_code == 429
    assert len(list(paths.jobs_cache.glob("*/front.png"))) == 1


def test_workers(tmp_path, monkeypatch):
    paths = config.StudioPaths(tmp_path / "drive", tmp_path / "ssd")
    opts = env._build_worker_env(paths, paths.envs_root, "gen", engine="trellis2")
    assert opts["ATTN_BACKEND"] == opts["SPARSE_ATTN_BACKEND"] == "flash_attn"
    assert Path(opts["UV_CACHE_DIR"]).parent == paths.local_scratch
    monkeypatch.setattr(env, "detect_gpu_tag", lambda: "t4")
    with pytest.raises(RuntimeError, match="T4"):
        env.ensure_rig_env(paths, "skintokens")
    monkeypatch.setattr(env.subprocess, "call", lambda *a, **kw: pytest.fail("unexpected call"))
    assert not env._python_ok(tmp_path / "absent", "", {})
    def fail(*args, **kwargs):
        raise OSError()
    monkeypatch.setattr(env.subprocess, "call", fail)
    assert not env._python_ok(tmp_path, "", {})


@pytest.mark.parametrize("engine,first", [
    ("make_it_animatable", "output/best/new/bw.pth"),
    ("skintokens", "experiments/skin_vae_2_10_32768/last.ckpt"),
])
def test_partial_weights(tmp_path, monkeypatch, engine, first):
    paths = config.detect_paths(tmp_path)
    file = tmp_path / first
    file.parent.mkdir(parents=True)
    file.write_bytes(b"one")
    if engine == "make_it_animatable":
        mixamo = tmp_path / "data/Mixamo"
        mixamo.mkdir(parents=True)
        for name in ("bones.fbx", "bones_vroid.fbx"):
            (mixamo / name).write_bytes(b"Kaydara FBX Binary" + bytes(2000))
    calls = []
    monkeypatch.setattr(env, "_attach_rig_weight_links", lambda *args: None)
    monkeypatch.setattr(env, "_stream_cmd", lambda cmd, **kwargs: calls.append(cmd))
    with pytest.raises(RuntimeError, match="Incomplete"):
        env._ensure_rig_weights(paths, engine, Path("python"), tmp_path, {}, None)
    assert calls and first in calls[0][-1]


def test_pixal_needs_json(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"args": {"models": {"a": "net"}}}))
    model = tmp_path / "Pixal3D-single"
    model.mkdir()
    (model / "net.safetensors").write_bytes(b"x")
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda *a, **kw: cfg,
        snapshot_download=lambda *a, **kw: calls.append(kw)))
    with pytest.raises(RuntimeError, match="net.json"):
        gen_worker.prepare_weights_on_drive(tmp_path, "pixal3d")
    assert "net.json" in calls[0]["allow_patterns"]


def test_mia_headless(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    db = SimpleNamespace(output_dir=work, anim_vis_path=work / "out.glb")
    calls = []
    app = SimpleNamespace(DB=lambda: db, init_models=lambda: None)
    def stage(name):
        def run(*args):
            calls.append(name)
            if name == "vis_blender":
                db.anim_vis_path.write_bytes(b"glTF")
            return {app.state: db, app.output_anim_vis: app.change_Model3D("x")}
        return run
    stages = ["prepare_input", "preprocess", "infer", "vis", "vis_blender"]
    for name in stages:
        setattr(app, name, stage(name))
    dest = tmp_path / "final.glb"
    rig_worker._run_mia(app, tmp_path / "src.glb", dest)
    assert calls == stages and dest.read_bytes() == b"glTF" and not work.exists()


@pytest.mark.parametrize("entry", ["rig_mia/../../escape", "rig_mia/repo/app.py"])
def test_invalid_snapshot_keeps_previous(tmp_path, entry):
    root = tmp_path / "envs"
    old = root / "rig_mia" / "old"
    old.parent.mkdir(parents=True)
    old.touch()
    archive = tmp_path / f"rig_mia_{snapshots.SNAPSHOT_SCHEMA_VERSION}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.addfile(tarfile.TarInfo(entry))
    assert not snapshots.restore_env_snapshot(root, "rig_mia", tmp_path)
    assert old.exists() and not (root / "escape").exists()


def test_tunnel_timeout_and_drain(tmp_path, monkeypatch):
    stopped = threading.Event()
    drained = threading.Event()
    def read():
        stopped.wait(2)
        return ""
    proc = SimpleNamespace(stdout=SimpleNamespace(readline=read), terminate=stopped.set)
    monkeypatch.setattr(tunnel, "ensure_cloudflared", lambda *a, **kw: "cf")
    monkeypatch.setattr(tunnel.subprocess, "Popen", lambda *a, **kw: proc)
    with pytest.raises(RuntimeError, match="Timed out"):
        tunnel.start_cloudflared_tunnel(8000, tmp_path, timeout_seconds=0.02)
    assert stopped.is_set()
    def lines():
        yield "https://studio.trycloudflare.com"
        yield "still writing"
        drained.set()
        yield ""
    proc.stdout = SimpleNamespace(readline=lines().__next__)
    _, url = tunnel.start_cloudflared_tunnel(8000, tmp_path)
    assert url.endswith(".com") and drained.wait(1)


def test_transforms_and_alpha(tmp_path):
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(), transform=trimesh.transformations.translation_matrix([3, 0, 0]))
    scene.export(str(tmp_path / "box.glb"))
    assert load_trimesh(tmp_path / "box.glb").centroid[0] == pytest.approx(3)
    image = Image.new("RGBA", (100, 100))
    image.paste((10, 20, 30, 128), (5, 40, 95, 60))
    aligned = align_multiview_images({"front": image}, canvas_size=512)
    assert aligned.aligned_images["front"].getchannel("A").getextrema()[1] == 128
    assert aligned.report["per_view_after"]["front"]["height_ratio"] < 0.3


def test_cli_qa_and_gallery(tmp_path, monkeypatch):
    calls = []
    def handle(request):
        assert request.headers["authorization"] == "Bearer secret"
        path = request.url.path
        calls.append(path)
        if path.startswith("/api/files/"):
            return httpx.Response(200, content=b"glTF")
        return httpx.Response(200, json={"job_id": "x", "assets": [
            {"asset_id": "a", "urls": {"glb": "/api/files/a/file.glb"}}]})
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setenv("STUDIO3D_TOKEN", "secret")
    monkeypatch.setattr(cli, "_wait_for_job", lambda *a: {
        "asset_id": "a", "glb_file": "file.glb", "rigged_file": "rig.glb", "qa": {"score_100": 71}})
    dest = tmp_path / "test.glb"
    assert cli.main(["assets"]) == 0
    assert cli.main(["download", "--asset-id", "a", "--out", str(dest)]) == 0
    assert dest.read_bytes() == b"glTF"
    assert cli.main(["upload", "--file", str(dest)]) == 0
    args = ["--token", "secret", "generate", "--front", str(dest), "--rig", "skintokens"]
    assert cli.main(args) == 2 and "/api/rig" not in calls
    assert cli.main(args + ["--force-rig"]) == 0 and "/api/rig" in calls


def test_truncated_weight_files(tmp_path):
    path = tmp_path / "model.safetensors"
    header = json.dumps({"a": {"data_offsets": [0, 4]}}).encode()
    raw = len(header).to_bytes(8, "little") + header + b"abcd"
    path.write_bytes(raw)
    assert gen_worker._valid_weight_file(path)
    path.write_bytes(raw[:-1])
    assert not gen_worker._valid_weight_file(path)
    checkpoint = tmp_path / "bw.pth"
    checkpoint.write_bytes(b"PK" + bytes(1024))
    assert not env._rig_file_ok(checkpoint)


def test_notebook():
    path = Path(__file__).parents[1] / "notebooks/Colab_3D_Studio.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        compile(cell, str(path), "exec")
    assert "create_app(paths=paths" in cells[2]
    assert "secrets.token_urlsafe(24)" in cells[2]
