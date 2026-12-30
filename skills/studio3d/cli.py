"""Local CLI client for communicating with a running Colab 3D Studio FastAPI server."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx


def _wait_for_job(client: httpx.Client, job_id: str, poll_interval: float = 1.0) -> Dict[str, Any]:
    print(f"Job ID: {job_id}", flush=True)
    printed = 0
    while True:
        r = client.get(f"/api/jobs/{job_id}")
        r.raise_for_status()
        data = r.json()
        logs = data.get("logs", [])
        for line in logs[printed:]:
            print(line, flush=True)
        printed = len(logs)
        if data["status"] == "done":
            return data["result"]
        if data["status"] == "cancelled":
            raise RuntimeError("İş iptal edildi.")
        if data["status"] == "error":
            raise RuntimeError(data.get("error") or "Remote job failed.")
        time.sleep(poll_interval)


def _open_image_files(args: argparse.Namespace) -> Dict[str, tuple]:
    files = {}
    for key in ("front", "right", "back", "left"):
        val = getattr(args, key, None)
        if val:
            p = Path(val)
            if not p.is_file():
                raise FileNotFoundError(f"Image not found: {p}")
            files[key] = (p.name, p.read_bytes(), "image/png")
    return files


def download_file(client: httpx.Client, url_path: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = client.get(url_path)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab 3D Studio Remote CLI")
    parser.add_argument(
        "--url",
        default=os.environ.get("STUDIO3D_URL", "http://127.0.0.1:8000"),
        help="Base URL of Colab 3D Studio server",
    )
    parser.add_argument("--token", default=os.getenv("STUDIO3D_TOKEN"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Check remote server & GPU status")

    sub.add_parser("assets", help="List gallery assets")
    sub.add_parser("cancel").add_argument("--job-id", required=True)
    upload = sub.add_parser("upload")
    upload.add_argument("--file", type=Path, required=True)
    upload.add_argument("--name", default="")
    download = sub.add_parser("download")
    download.add_argument("--asset-id", required=True)
    download.add_argument("--rigged", action="store_true")
    download.add_argument("--out", type=Path, required=True)

    p_pre = sub.add_parser("preflight", help="Run OpenCV multi-view alignment check")
    p_pre.add_argument("--front", required=True)
    p_pre.add_argument("--right")
    p_pre.add_argument("--back")
    p_pre.add_argument("--left")
    p_pre.add_argument("--save-preview", default=None)

    p_gen = sub.add_parser("generate", help="Generate 3D GLB (and optionally auto-rig)")
    p_gen.add_argument("--name", default="character")
    p_gen.add_argument("--engine", default="pixal3d_mv", choices=["pixal3d_mv", "pixal3d", "trellis2"])
    p_gen.add_argument("--profile", default="Boss")
    p_gen.add_argument("--quality", default="balanced", choices=["balanced", "high", "low_vram"])
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--candidate-count", type=int, choices=range(1, 5), default=1)
    p_gen.add_argument("--front", required=True)
    p_gen.add_argument("--right")
    p_gen.add_argument("--back")
    p_gen.add_argument("--left")
    p_gen.add_argument("--rig", default=None, choices=["make_it_animatable", "skintokens"])
    p_gen.add_argument("--force-rig", action="store_true", help="Override missing QA or score below 72")
    p_gen.add_argument("--out", default=None, help="Local path to save resulting GLB")

    p_rig = sub.add_parser("rig", help="Auto-rig an existing gallery asset")
    p_rig.add_argument("--asset-id", required=True)
    p_rig.add_argument("--rig-engine", default="make_it_animatable", choices=["make_it_animatable", "skintokens"])
    p_rig.add_argument("--out", default=None)

    args = parser.parse_args(argv)

    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
    with httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=180.0) as client:
        if args.cmd == "cancel":
            response = client.post(f"/api/jobs/{args.job_id}/cancel")
            response.raise_for_status()
            print(response.json()["status"])
            return 0

        if args.cmd == "upload":
            with args.file.open("rb") as stream:
                r = client.post("/api/upload_glb", data={"name": args.name},
                                files={"file": (args.file.name, stream, "model/gltf-binary")})
            r.raise_for_status()
            print(json.dumps(r.json(), indent=2, ensure_ascii=False))
            return 0

        if args.cmd in ("assets", "download"):
            r = client.get("/api/assets")
            r.raise_for_status()
            if args.cmd == "assets":
                print(json.dumps(r.json(), indent=2, ensure_ascii=False))
                return 0
            asset = next((a for a in r.json()["assets"] if a["asset_id"] == args.asset_id), None)
            key = "rigged_glb" if args.rigged else "glb"
            url = asset and asset["urls"].get(key)
            if not url or not url.startswith("/api/files/"):
                parser.error("Requested asset or GLB unavailable")
            print(download_file(client, url, args.out))
            return 0

        if args.cmd == "status":
            r = client.get("/api/status")
            r.raise_for_status()
            print(json.dumps(r.json(), indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "preflight":
            files = _open_image_files(args)
            r = client.post("/api/preflight", files=files)
            r.raise_for_status()
            data = r.json()
            if args.save_preview and data.get("preview_data_url"):
                b64 = data["preview_data_url"].split(",", 1)[1]
                Path(args.save_preview).write_bytes(base64.b64decode(b64))
            print(json.dumps(data["report"], indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "generate":
            files = _open_image_files(args)
            form = {
                "name": args.name,
                "engine": args.engine,
                "profile": args.profile,
                "quality": args.quality,
                "seed": str(args.seed),
                "candidate_count": str(args.candidate_count),
                "auto_align": "true",
                "matte": "true",
            }
            r = client.post("/api/generate", data=form, files=files)
            r.raise_for_status()
            job_id = r.json()["job_id"]
            manifest = _wait_for_job(client, job_id)
            asset_id = manifest["asset_id"]
            glb_rel = f"/api/files/{asset_id}/{manifest['glb_file']}"

            if args.rig:
                qa = manifest.get("qa") or {}
                for warning in qa.get("warnings", []):
                    print(f"QA: {warning}", file=sys.stderr)
                score = qa.get("score_100")
                if score is None or score < 72:
                    print(f"QA {score}/100 (minimum 72), asset {asset_id}", file=sys.stderr)
                    if not args.force_rig:
                        print("Rig skipped. Use --force-rig to override.", file=sys.stderr)
                        if args.out:
                            download_file(client, glb_rel, Path(args.out))
                        return 2
                r2 = client.post("/api/rig", data={"asset_id": asset_id, "rig_engine": args.rig})
                r2.raise_for_status()
                manifest = _wait_for_job(client, r2.json()["job_id"])
                glb_rel = f"/api/files/{asset_id}/{manifest['rigged_file']}"

            if args.out:
                saved = download_file(client, glb_rel, Path(args.out))
                print(f"Downloaded GLB -> {saved}", flush=True)

            print(
                json.dumps(
                    {
                        "asset_id": asset_id,
                        "qa_score": manifest.get("qa", {}).get("score_100"),
                        "rigged": bool(manifest.get("rigged_file")),
                        "download_path": glb_rel,
                    },
                    indent=2,
                )
            )
            return 0

        if args.cmd == "rig":
            r = client.post("/api/rig", data={"asset_id": args.asset_id, "rig_engine": args.rig_engine})
            r.raise_for_status()
            manifest = _wait_for_job(client, r.json()["job_id"])
            glb_rel = f"/api/files/{args.asset_id}/{manifest['rigged_file']}"
            if args.out:
                saved = download_file(client, glb_rel, Path(args.out))
                print(f"Downloaded rigged GLB -> {saved}", flush=True)
            print(json.dumps(manifest.get("rig_info", {}), indent=2))
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
