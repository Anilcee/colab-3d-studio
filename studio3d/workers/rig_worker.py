"""Isolated GPU worker for Auto-Rigging (Make-It-Animatable + SkinTokens).

Executed inside venv_rig (Python 3.11 + PyTorch 2.7 + bpy) so it never conflicts with generation deps.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_skintokens(repo_dir: Path, input_glb: Path, output_glb: Path) -> None:
    print("[rig_worker] Running VAST-AI SkinTokens (--use_transfer)...", flush=True)
    cmd = [
        sys.executable,
        "demo.py",
        "--input",
        str(input_glb),
        "--output",
        str(output_glb),
        "--use_transfer",
    ]
    subprocess.run(cmd, cwd=str(repo_dir), check=True)


def run_make_it_animatable(repo_dir: Path, input_glb: Path, output_glb: Path) -> None:
    print("[rig_worker] Loading Make-It-Animatable headless pipeline...", flush=True)
    import os

    sys.path.insert(0, str(repo_dir))
    os.chdir(str(repo_dir))

    import app as mia_app  # type: ignore

    mia_app.init_models()
    db = mia_app.DB()
    print(f"[rig_worker] Running MIA inference on {input_glb.name}...", flush=True)
    for _ in mia_app._pipeline(
        str(input_glb),
        is_gs=False,
        no_fingers=True,
        bw_fix=True,
        reset_to_rest=False,
        db=db,
    ):
        pass

    # Locate exported rigged GLB from MIA's DB fields or output_dir
    candidates = []
    for attr in ("anim_vis_path", "anim_path", "rest_vis_path"):
        val = getattr(db, attr, None)
        if val and Path(val).is_file() and str(val).lower().endswith(".glb"):
            candidates.append(Path(val))
    if not candidates and db.output_dir and Path(db.output_dir).is_dir():
        candidates = sorted(
            Path(db.output_dir).glob("*.glb"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    if not candidates:
        raise RuntimeError(
            f"Make-It-Animatable completed but no .glb was found (anim_path={db.anim_path}, anim_vis_path={db.anim_vis_path})."
        )

    shutil.copyfile(candidates[0], output_glb)
    print(f"[rig_worker] Copied MIA rigged GLB from {candidates[0].name}", flush=True)


def main() -> None:
    payload = json.loads(sys.argv[1])
    repo_dir = Path(payload["repo_dir"])
    input_glb = Path(payload["input_glb"])
    output_glb = Path(payload["output_glb"])
    rig_engine = payload["rig_engine"]

    if rig_engine == "skintokens":
        run_skintokens(repo_dir, input_glb, output_glb)
    elif rig_engine == "make_it_animatable":
        run_make_it_animatable(repo_dir, input_glb, output_glb)
    else:
        raise ValueError(f"Unknown rig_engine: {rig_engine}")

    if not output_glb.exists():
        raise RuntimeError(f"Rig worker finished without producing {output_glb}")
    print(f"[rig_worker] Rigged GLB saved to {output_glb.name}", flush=True)


if __name__ == "__main__":
    main()
