"""FastAPI backend for Colab 3D Studio (REST API + SSE live logs + Three.js Web UI)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import queue
import secrets
import tempfile
from urllib.parse import urlencode
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from studio3d.config import DEFAULT_MV_ANGLES, PROFILES, QUALITY_PRESETS, StudioPaths, detect_paths, safe_name
from studio3d.cv_tools import align_multiview_images, run_post_gen_qa
from studio3d.mesh_ops import build_demo_humanoid_glb, inspect_glb, load_trimesh
from studio3d.review import generate_review_sheet
from studio3d.workers.snapshots import list_snapshot_statuses

MAX_IMAGE_BYTES = 16 * 1024**2
MAX_PIXELS = 16_000_000
MAX_GLB_BYTES = 128 * 1024**2
MAX_PENDING = 8
MAX_HISTORY = 64

WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class JobState:
    job_id: str
    kind: str  # "generate" | "rig"
    status: str = "queued"  # queued | running | done | error
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    logs: List[str] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def append(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{stamp}] {message}")


class JobManager:
    """Single-GPU sequential job runner so generation and rigging never collide in VRAM."""

    def __init__(self, paths: StudioPaths) -> None:
        self.paths = paths
        self.jobs: Dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[Tuple[str, Any]] = queue.Queue(maxsize=MAX_PENDING)
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def submit(self, kind: str, fn) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        state = JobState(job_id=job_id, kind=kind)
        state.append(f"Job queued ({kind})")
        with self._lock:
            completed = [k for k, j in self.jobs.items() if j.status in ("done", "error")]
            if len(self.jobs) - len(completed) >= MAX_PENDING:
                raise HTTPException(429, "Job queue full.")
            for key in completed[:-MAX_HISTORY]:
                del self.jobs[key]
            self.jobs[job_id] = state
            self._queue.put_nowait((job_id, fn))
        return state

    def _worker_loop(self) -> None:
        while True:
            job_id, fn = self._queue.get()
            state = self.jobs[job_id]
            state.status = "running"
            state.append("Starting execution...")
            try:
                res = fn(state)
                state.result = res
                state.status = "done"
                state.append("Completed successfully.")
            except Exception as exc:
                state.error = str(exc)
                state.status = "error"
                state.append(f"ERROR: {exc}")
                state.append(traceback.format_exc()[-800:])
            finally:
                del fn
                self._queue.task_done()


def _detect_gpu() -> Dict[str, Any]:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / (1024**3), 1),
            }
    except Exception:
        pass
    return {"available": False, "name": "CPU / Demo Mode", "vram_gb": 0.0}


def _pil_to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _read_upload_image(upload: Optional[UploadFile]) -> Optional[Image.Image]:
    if upload is None:
        return None
    if upload.size is not None and upload.size > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image too large.")
    try:
        with Image.open(upload.file, formats=("PNG", "JPEG", "WEBP")) as img:
            if img.width * img.height > MAX_PIXELS:
                raise HTTPException(413, "Image pixel limit exceeded.")
            return img.convert("RGBA")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image pixel limit exceeded.") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise HTTPException(400, "Invalid image.") from exc


def create_app(
    workspace_dir: str | Path | None = None,
    demo_mode: bool = False,
    paths: StudioPaths | None = None,
    auth_token: str | None = None,
) -> FastAPI:
    paths = paths or detect_paths(workspace_dir=workspace_dir, demo_mode=demo_mode)
    paths.ensure_dirs()
    manager = JobManager(paths)
    token = auth_token if auth_token is not None else os.getenv("STUDIO3D_TOKEN")
    app = FastAPI(title="Colab 3D Studio API", version="0.1.0")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        initial = request.query_params.get("token") if path == "/" else None
        if token and path != "/health":
            supplied = (initial or request.headers.get("authorization", "").removeprefix("Bearer ")
                        or request.headers.get("x-studio3d-token") or request.cookies.get("studio3d_token", ""))
            if not secrets.compare_digest(supplied.encode(), token.encode()):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        if request.method == "POST":
            limit = MAX_GLB_BYTES if path == "/api/upload_glb" else 4 * MAX_IMAGE_BYTES
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or int(length) > limit + 1024**2:
                return JSONResponse({"detail": "Missing or excessive content length"}, status_code=413)
        # Remove the secret before loading scripts or other page resources.
        if token and initial and request.method == "GET":
            response = RedirectResponse("/", status_code=303)
        else:
            response = await call_next(request)
        if token:
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["Cache-Control"] = "no-store"
            if initial:
                response.set_cookie("studio3d_token", token, httponly=True, samesite="lax",
                                    secure=request.url.scheme == "https")
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = WEB_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        gpu = _detect_gpu()
        active = next((j.job_id for j in manager.jobs.copy().values() if j.status == "running"), None)
        return {
            "version": "0.1.0",
            "demo_mode": paths.demo_mode or not gpu["available"],
            "gpu": gpu,
            "workspace": str(paths.root),
            "active_job": active,
            "profiles": {k: {"triangles": v[0], "texture": v[1]} for k, v in PROFILES.items()},
            "quality_presets": {
                k: {"resolution": v[0], "tokens": v[1]} for k, v in QUALITY_PRESETS.items()
            },
            "engines": ["pixal3d_mv", "pixal3d", "trellis2"],
            "rig_engines": ["make_it_animatable", "skintokens"],
            "snapshots": list_snapshot_statuses(paths.snapshots),
        }

    @app.post("/api/preflight")
    def preflight_align(
        front: UploadFile = File(...),
        right: Optional[UploadFile] = File(None),
        back: Optional[UploadFile] = File(None),
        left: Optional[UploadFile] = File(None),
        canvas_size: int = Form(1024),
    ) -> Dict[str, Any]:
        images: Dict[str, Image.Image] = {}
        for name, uf in (("front", front), ("right", right), ("back", back), ("left", left)):
            im = _read_upload_image(uf)
            if im is not None:
                images[name] = im
        if "front" not in images:
            raise HTTPException(status_code=400, detail="Front view image is required.")
        try:
            aligned = align_multiview_images(images, canvas_size=max(512, min(1536, canvas_size)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "report": aligned.report,
            "preview_data_url": _pil_to_data_url(aligned.diagnostic_sheet),
        }

    @app.post("/api/generate")
    def start_generate(
        name: str = Form("character"),
        engine: str = Form("pixal3d_mv"),
        profile: str = Form("Boss"),
        quality: str = Form("balanced"),
        seed: int = Form(42),
        fov: int = Form(20),
        right_angle: int = Form(90),
        back_angle: int = Form(180),
        left_angle: int = Form(270),
        auto_align: bool = Form(True),
        matte: bool = Form(True),
        target_height: float = Form(1.80),
        front: UploadFile = File(...),
        right: Optional[UploadFile] = File(None),
        back: Optional[UploadFile] = File(None),
        left: Optional[UploadFile] = File(None),
    ) -> Dict[str, Any]:
        if engine not in ("pixal3d_mv", "pixal3d", "trellis2"):
            raise HTTPException(400, "Invalid generation engine.")
        angles = dict(DEFAULT_MV_ANGLES, right=right_angle, back=back_angle, left=left_angle)
        slug = safe_name(name)
        faces_target, tex_target = PROFILES.get(profile, PROFILES["Boss"])
        res_target, tokens_target = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
        use_demo = paths.demo_mode or not _detect_gpu()["available"]

        def run_task(job: JobState) -> Dict[str, Any]:
            try:
                raw_images = {}
                for image_path in image_paths:
                    with Image.open(image_path) as img:
                        raw_images[image_path.stem] = img.copy()
            finally:
                shutil.rmtree(staged, ignore_errors=True)
            folder_name = f"{slug}_{datetime.now():%Y%m%d_%H%M%S}_{job.job_id[:6]}"
            out_dir = paths.outputs / folder_name
            out_dir.mkdir(parents=True, exist_ok=True)

            # 1. OpenCV Pre-Flight Multi-View Alignment
            align_report: Dict[str, Any] = {}
            if auto_align:
                job.append(f"Running OpenCV Pre-Flight alignment on {list(raw_images.keys())}...")
                align_res = align_multiview_images(raw_images, canvas_size=min(1024, res_target))
                work_images = align_res.aligned_images
                align_res.diagnostic_sheet.save(out_dir / "preflight_align.png")
                align_report = align_res.report
                for w in align_report.get("warnings", []):
                    job.append(f"Pre-flight: {w}")
            else:
                work_images = raw_images

            for k, im in work_images.items():
                im.save(out_dir / f"{k}.png")

            glb_path = out_dir / f"{slug}_mobile.glb"
            t0 = time.monotonic()

            if use_demo:
                job.append("Demo/CPU mode active — generating stylized A-pose humanoid GLB...")
                time.sleep(0.4)
                glb_info = build_demo_humanoid_glb(glb_path, rigged=False)
            else:
                from studio3d.workers.env_manager import run_gen_worker

                job.append(f"Dispatching to isolated GPU worker ({engine}, res={res_target}, seed={seed})...")
                worker_opts = {
                    "engine": engine,
                    "name": slug,
                    "faces": faces_target,
                    "tex": tex_target,
                    "res": res_target,
                    "tokens": tokens_target,
                    "seed": seed,
                    "fov": fov,
                    "matte": matte,
                    "target_height": target_height,
                    "mv_angles": angles,
                }
                run_gen_worker(
                    paths=paths,
                    out_dir=out_dir,
                    glb_path=glb_path,
                    options=worker_opts,
                    on_log=job.append,
                )
                glb_info = inspect_glb(glb_path)

            # 2. CPU Orthographic Review + OpenCV Post-Gen Auto-QA
            job.append("Rendering 12-angle review sheet & OpenCV QA diff heatmap...")
            tm = load_trimesh(glb_path)
            review_stats = generate_review_sheet(
                tm.vertices, tm.faces, out_dir / "review.png", visual=tm.visual
            )
            qa_report = run_post_gen_qa(
                tm.vertices, tm.faces, work_images, out_dir, visual=tm.visual, mv_angles=angles
            )
            job.append(
                f"OpenCV Auto-QA score: {qa_report['score_100']}% (mean silhouette IoU={qa_report['mean_iou']})"
            )

            duration = round(time.monotonic() - t0, 2)
            manifest = {
                "asset_id": folder_name,
                "name": slug,
                "engine": "demo_humanoid" if use_demo else engine,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "duration_seconds": duration,
                "profile": profile,
                "settings": {
                    "seed": seed,
                    "fov": fov,
                    "resolution": res_target,
                    "faces_target": faces_target,
                    "texture": tex_target,
                    "matte": matte,
                    "views": list(work_images.keys()),
                    "mv_angles": angles,
                },
                "glb_file": glb_path.name,
                "glb_info": glb_info,
                "preflight": align_report,
                "review": review_stats,
                "qa": qa_report,
            }
            (out_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return manifest

        staged = Path(tempfile.mkdtemp(dir=paths.jobs_cache))
        image_paths = []
        try:
            for key, uf in (("front", front), ("right", right), ("back", back), ("left", left)):
                if uf is not None:
                    image_paths.append(staged / f"{key}.png")
                    with _read_upload_image(uf) as image:
                        image.save(image_paths[-1])
            state = manager.submit("generate", run_task)
        except Exception:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return {"job_id": state.job_id, "status": state.status}

    @app.post("/api/upload_glb")
    def upload_glb(
        file: UploadFile = File(...),
        name: str = Form(""),
    ) -> Dict[str, Any]:
        orig_name = file.filename or "uploaded.glb"
        if not orig_name.lower().endswith(".glb"):
            raise HTTPException(status_code=400, detail="Yalnızca .glb dosyaları desteklenir.")
        if file.size and file.size > MAX_GLB_BYTES:
            raise HTTPException(413, "GLB too large.")
        if not file.size:
            raise HTTPException(status_code=400, detail="Boş dosya yüklendi.")

        slug = safe_name(name or Path(orig_name).stem, default="uploaded")
        folder_name = f"{slug}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        out_dir = paths.outputs / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        glb_path = out_dir / f"{slug}.glb"
        try:
            with glb_path.open("wb") as dest:
                shutil.copyfileobj(file.file, dest)
            glb_info = inspect_glb(glb_path)
        except Exception as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Geçersiz GLB dosyası: {exc}")

        review_stats: Dict[str, Any] = {}
        try:
            tm = load_trimesh(glb_path)
            review_stats = generate_review_sheet(
                tm.vertices, tm.faces, out_dir / "review.png", visual=tm.visual
            )
        except Exception:
            pass

        manifest = {
            "asset_id": folder_name,
            "name": slug,
            "engine": "uploaded_glb",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "duration_seconds": 0.0,
            "profile": "Uploaded",
            "settings": {},
            "glb_file": glb_path.name,
            "glb_info": glb_info,
            "review": review_stats,
        }
        if glb_info.get("rigged"):
            manifest["rigged_file"] = glb_path.name
            manifest["rig_info"] = glb_info

        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest

    @app.post("/api/rig")
    def start_rig(
        asset_id: str = Form(...),
        rig_engine: str = Form("make_it_animatable"),
    ) -> Dict[str, Any]:
        if rig_engine not in ("make_it_animatable", "skintokens"):
            raise HTTPException(400, "Invalid rig engine.")
        asset_dir = (paths.outputs / asset_id).resolve()
        if not asset_dir.is_relative_to(paths.outputs.resolve()) or asset_dir == paths.outputs.resolve() or not asset_dir.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found.")

        manifest_path = asset_dir / "manifest.json"
        if not manifest_path.resolve().is_relative_to(asset_dir) or not manifest_path.is_file():
            raise HTTPException(status_code=404, detail="Asset manifest not found.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        src_glb = asset_dir / manifest["glb_file"]
        if not src_glb.resolve().is_relative_to(asset_dir) or not src_glb.is_file():
            raise HTTPException(status_code=404, detail="Source GLB not found.")

        use_demo = paths.demo_mode or not _detect_gpu()["available"]

        def run_rig_task(job: JobState) -> Dict[str, Any]:
            t0 = time.monotonic()
            rig_name = f"{safe_name(manifest['name'])}_rigged_{rig_engine}.glb"
            dest_glb = asset_dir / rig_name
            if dest_glb.is_symlink():
                raise ValueError("Invalid output path")

            if use_demo:
                job.append(f"Demo/CPU mode — building Mixamo-compatible rigged GLB ({rig_engine})...")
                time.sleep(0.35)
                rig_info = build_demo_humanoid_glb(dest_glb, rigged=True)
            else:
                from studio3d.workers.env_manager import run_rig_worker

                job.append(f"Dispatching to isolated Rig worker ({rig_engine})...")
                run_rig_worker(
                    paths=paths,
                    input_glb=src_glb,
                    output_glb=dest_glb,
                    rig_engine=rig_engine,
                    on_log=job.append,
                )
                rig_info = inspect_glb(dest_glb)
                if not rig_info["rigged"]:
                    raise RuntimeError("Rigging output missing skin/bone weights.")

            duration = round(time.monotonic() - t0, 2)
            manifest["rigged_file"] = dest_glb.name
            manifest["rig_engine"] = rig_engine
            manifest["rig_info"] = rig_info
            manifest["rig_duration_seconds"] = duration
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            job.append(f"Rig ready: {rig_info['joints']} joints ({duration}s).")
            return manifest

        state = manager.submit("rig", run_rig_task)
        return {"job_id": state.job_id, "status": state.status}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        job = manager.jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {
            "job_id": job.job_id,
            "kind": job.kind,
            "status": job.status,
            "created_at": job.created_at,
            "logs": job.logs,
            "result": job.result,
            "error": job.error,
        }

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        job = manager.jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")

        async def stream():
            sent = 0
            while True:
                while sent < len(job.logs):
                    payload = json.dumps({"type": "log", "line": job.logs[sent]})
                    yield f"data: {payload}\n\n"
                    sent += 1
                if job.status in ("done", "error"):
                    done_payload = json.dumps(
                        {
                            "type": "status",
                            "status": job.status,
                            "result": job.result,
                            "error": job.error,
                        }
                    )
                    yield f"data: {done_payload}\n\n"
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/assets")
    def list_assets() -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        for mpath in sorted(
            paths.outputs.glob("*/manifest.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                if not mpath.resolve().is_relative_to(paths.outputs.resolve()):
                    continue
                data = json.loads(mpath.read_text(encoding="utf-8"))
                folder = mpath.parent.name
                data["asset_id"] = folder
                data["urls"] = {
                    "glb": f"/api/files/{folder}/{data['glb_file']}",
                    "rigged_glb": (
                        f"/api/files/{folder}/{data['rigged_file']}"
                        if data.get("rigged_file")
                        else None
                    ),
                    "review": (
                        f"/api/files/{folder}/review.png"
                        if (mpath.parent / "review.png").exists()
                        else None
                    ),
                    "heatmap": (
                        f"/api/files/{folder}/qa_heatmap.png"
                        if (mpath.parent / "qa_heatmap.png").exists()
                        else None
                    ),
                    "preflight": (
                        f"/api/files/{folder}/preflight_align.png"
                        if (mpath.parent / "preflight_align.png").exists()
                        else None
                    ),
                }
                items.append(data)
            except Exception:
                continue
        return {"assets": items}

    @app.get("/api/files/{asset_id}/{filename}")
    def get_asset_file(asset_id: str, filename: str) -> FileResponse:
        target = (paths.outputs / asset_id / filename).resolve()
        if not target.is_relative_to(paths.outputs.resolve()) or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        media = "model/gltf-binary" if target.suffix.lower() == ".glb" else None
        return FileResponse(path=str(target), filename=target.name, media_type=media)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Colab 3D Studio Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--demo", action="store_true", help="Force CPU demo mode without GPU")
    parser.add_argument("--tunnel", action="store_true", help="Expose via cloudflared trycloudflare.com")
    args = parser.parse_args()

    import uvicorn

    token = os.getenv("STUDIO3D_TOKEN") or (secrets.token_urlsafe(24) if args.tunnel else None)
    app = create_app(workspace_dir=args.workspace, demo_mode=args.demo, auth_token=token)
    tunnel_proc = None
    if args.tunnel:
        from studio3d.tunnel import start_cloudflared_tunnel

        paths = detect_paths(workspace_dir=args.workspace, demo_mode=args.demo)
        tunnel_proc, public_url = start_cloudflared_tunnel(
            args.port, paths.local_scratch / "bin", drive_cache_dir=paths.cache / "bin"
        )
        print(f"\n=== Colab 3D Studio Public URL: {public_url}?{urlencode(dict(token=token))} ===\n", flush=True)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=not token)
    finally:
        if tunnel_proc is not None:
            tunnel_proc.terminate()


if __name__ == "__main__":
    main()
