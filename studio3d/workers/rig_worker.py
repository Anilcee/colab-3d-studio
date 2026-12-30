"""Isolated GPU worker for Auto-Rigging (Make-It-Animatable + SkinTokens).

Executed inside venv_rig (Python 3.11 + PyTorch + bpy) so it never conflicts with generation deps.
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

    try:
        import bpy  # type: ignore
        import app as mia_app  # type: ignore
    except (ImportError, OSError) as exc:
        raise RuntimeError("Blender veya MIA açılamadı. libgl1, libxi6, libxrender1 ve "
                           "data/Mixamo içindeki bones FBX dosyalarını kontrol edin.") from exc

    _run_mia(mia_app, input_glb, output_glb)


def _run_mia(app, input_glb: Path, output_glb: Path) -> None:
    # The pinned app uses Gradio components only as dictionary keys in these stages.
    for key in ("state", "output_joints_coarse", "output_normed_input", "output_sample",
                "output_joints", "output_bw", "output_rest_lbs", "output_rest_vis",
                "output_anim", "output_anim_vis"):
        setattr(app, key, object())
    app.change_Model3D = lambda value, **kwargs: value
    app.init_models()
    db = app.DB()
    try:
        app.prepare_input(str(input_glb), False, 0.0, db, True)
        app.preprocess(db)
        app.infer(False, db)
        app.vis(True, "LeftArm", True, db)
        app.vis_blender(False, True, None, None, None, True, True, db)
        if not db.anim_vis_path or not Path(db.anim_vis_path).is_file():
            raise RuntimeError("Rigli GLB üretilemedi. Blender bpy ve util/FBX2glTF çalıştırma izinlerini kontrol edin.")
        shutil.copyfile(db.anim_vis_path, output_glb)
    finally:
        if getattr(db, "output_dir", None):
            shutil.rmtree(db.output_dir, ignore_errors=True)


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
