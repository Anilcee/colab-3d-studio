"""End-to-end API tests for Colab 3D Studio FastAPI backend (demo mode)."""

import io
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from studio3d.server import create_app


def _png_bytes(color=(90, 60, 50)) -> bytes:
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((88, 24, 168, 232), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(80):
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for job")


def test_full_demo_workflow_preflight_generate_rig(tmp_path: Path):
    app = create_app(workspace_dir=tmp_path, demo_mode=True)
    client = TestClient(app)

    # 1. Status & Index
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Colab 3D Studio" in r_idx.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.json()["demo_mode"] is True

    # 2. Pre-flight OpenCV alignment
    files = {
        "front": ("front.png", _png_bytes((90, 60, 50)), "image/png"),
        "right": ("right.png", _png_bytes((80, 60, 55)), "image/png"),
        "back": ("back.png", _png_bytes((70, 55, 50)), "image/png"),
    }
    r_pre = client.post("/api/preflight", files=files)
    assert r_pre.status_code == 200
    assert r_pre.json()["preview_data_url"].startswith("data:image/png;base64,")

    # 3. Generate GLB in Demo Mode
    r_gen = client.post(
        "/api/generate",
        data={"name": "mezarci_test", "engine": "pixal3d_mv", "profile": "Boss", "right_angle": 65},
        files=files,
    )
    assert r_gen.status_code == 200
    gen_job = _wait_job(client, r_gen.json()["job_id"])
    assert gen_job["status"] == "done", gen_job
    asset_id = gen_job["result"]["asset_id"]
    assert gen_job["result"]["qa"]["score_100"] > 0
    assert gen_job["result"]["qa"]["angles"]["right"] == 65
    assert not list((tmp_path / ".scratch/jobs_cache").iterdir())

    # 4. Auto-Rig the generated asset
    r_rig = client.post(
        "/api/rig",
        data={"asset_id": asset_id, "rig_engine": "make_it_animatable"},
    )
    assert r_rig.status_code == 200
    rig_job = _wait_job(client, r_rig.json()["job_id"])
    assert rig_job["status"] == "done", rig_job
    assert rig_job["result"]["rig_info"]["rigged"] is True
    assert rig_job["result"]["rig_info"]["joints"] == 11

    # 5. Gallery & File Download
    r_gal = client.get("/api/assets")
    assert r_gal.status_code == 200
    assets = r_gal.json()["assets"]
    assert len(assets) == 1
    assert assets[0]["urls"]["rigged_glb"] is not None
    assert assets[0]["urls"]["heatmap"] is not None

    r_glb = client.get(assets[0]["urls"]["rigged_glb"])
    assert r_glb.status_code == 200
    assert r_glb.content[:4] == b"glTF"


def test_upload_existing_glb_and_rig(tmp_path: Path):
    from studio3d.mesh_ops import build_demo_humanoid_glb

    app = create_app(workspace_dir=tmp_path, demo_mode=True)
    client = TestClient(app)

    src_glb = tmp_path / "custom_hero.glb"
    build_demo_humanoid_glb(src_glb, rigged=False)

    r_up = client.post(
        "/api/upload_glb",
        files={"file": ("custom_hero.glb", src_glb.read_bytes(), "model/gltf-binary")},
    )
    assert r_up.status_code == 200
    asset_id = r_up.json()["asset_id"]
    assert r_up.json()["glb_info"]["rigged"] is False

    r_rig = client.post("/api/rig", data={"asset_id": asset_id, "rig_engine": "skintokens"})
    assert r_rig.status_code == 200
    rig_job = _wait_job(client, r_rig.json()["job_id"])
    assert rig_job["status"] == "done"
    assert rig_job["result"]["rig_info"]["rigged"] is True

