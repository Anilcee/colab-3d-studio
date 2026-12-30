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
    print("[rig_worker] Running Make-It-Animatable (Mixamo-compatible humanoid rig)...", flush=True)
    # Invoke Make-It-Animatable headless inference pipeline
    work_dir = output_glb.parent / "_mia_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    script = repo_dir / "inference.py"
    if not script.exists():
        script = repo_dir / "app_v2.py"
    cmd = [
        sys.executable,
        str(script),
        "--input",
        str(input_glb),
        "--output",
        str(output_glb),
    ]
    subprocess.run(cmd, cwd=str(repo_dir), check=True)
    if not output_glb.exists():
        # Check if MIA wrote into work_dir
        candidates = list(work_dir.glob("*.glb"))
        if candidates:
            shutil.copyfile(candidates[0], output_glb)
    shutil.rmtree(work_dir, ignore_errors=True)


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
