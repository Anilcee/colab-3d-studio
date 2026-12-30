"""Isolated uv virtualenv manager for GPU generation (Py 3.12) and rigging (Py 3.11) workers.

Keeping generation and rigging in separate subprocesses guarantees:
1. Zero dependency clashes between Pixal3D/TRELLIS.2 and SkinTokens/Make-It-Animatable.
2. Full 24 GB L4 VRAM is released immediately when each job finishes.
3. Model weights & repos stay cached on Google Drive across Colab restarts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from studio3d.config import PINNED_MODELS, StudioPaths

LogFn = Callable[[str], None]


def _stream_cmd(
    cmd: list[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    on_log: Optional[LogFn] = None,
) -> None:
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip()
        if text and on_log:
            on_log(text)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}: {' '.join(map(str, cmd[:4]))}")


def _ensure_uv(on_log: Optional[LogFn] = None) -> str:
    found = shutil.which("uv")
    if found:
        return found
    if on_log:
        on_log("Installing uv package manager...")
    _stream_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], on_log=on_log)
    found = shutil.which("uv")
    if not found:
        raise RuntimeError("uv installation succeeded but binary not found in PATH.")
    return found


def _worker_env(paths: StudioPaths, venv_dir: Path, cache_subdir: str) -> Dict[str, str]:
    hf_cache = paths.cache / cache_subdir / "hf"
    hf_cache.mkdir(parents=True, exist_ok=True)
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    env = dict(os.environ)
    env.update(
        {
            "VIRTUAL_ENV": str(venv_dir),
            "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
            "HF_HOME": str(hf_cache),
            "HF_HUB_DISABLE_XET": "1",
            "UV_LINK_MODE": "copy",
            "PYTHONNOUSERSITE": "1",
            "MAX_JOBS": "2",
        }
    )
    return env


def ensure_gen_env(paths: StudioPaths, on_log: Optional[LogFn] = None) -> Tuple[Path, Path, Dict[str, str]]:
    """Prepare isolated Python 3.12 + PyTorch CUDA environment and pinned Pixal3D source."""
    uv = _ensure_uv(on_log)
    venv_dir = paths.venvs / "venv_gen"
    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = _worker_env(paths, venv_dir, "gen")

    commit = PINNED_MODELS["pixal3d"]["code_commit"]
    repo_dir = paths.local_scratch / f"Pixal3D-{commit}"
    if not (repo_dir / "inference_mv.py").exists():
        if on_log:
            on_log(f"Downloading pinned Pixal3D source ({commit[:8]})...")
        archive = paths.cache / f"pixal3d_{commit[:8]}.zip"
        if not archive.exists():
            urllib.request.urlretrieve(
                f"https://github.com/TencentARC/Pixal3D/archive/{commit}.zip", archive
            )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(paths.local_scratch)

    marker = venv_dir / ".studio3d_gen_ready"
    if not marker.exists():
        if on_log:
            on_log("Creating isolated Python 3.12 generation environment...")
        _stream_cmd([uv, "venv", "--python", "3.12", str(venv_dir)], env=env, on_log=on_log)
        _stream_cmd(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(py),
                "torch",
                "torchvision",
                "--index-url",
                "https://download.pytorch.org/whl/cu128",
            ],
            env=env,
            on_log=on_log,
        )
        _stream_cmd(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(py),
                "pillow",
                "numpy",
                "trimesh",
                "transformers",
                "diffusers",
                "huggingface_hub",
                "scipy",
                "einops",
                "safetensors",
            ],
            env=env,
            on_log=on_log,
        )
        marker.write_text("ok", encoding="utf-8")

    return py, repo_dir, env


def ensure_rig_env(
    paths: StudioPaths, rig_engine: str, on_log: Optional[LogFn] = None
) -> Tuple[Path, Path, Dict[str, str]]:
    """Prepare isolated Python 3.11 environments for Make-It-Animatable (cu121) or SkinTokens (cu128)."""
    uv = _ensure_uv(on_log)
    venv_name = "venv_rig_skintokens" if rig_engine == "skintokens" else "venv_rig_mia"
    venv_dir = paths.venvs / venv_name
    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = _worker_env(paths, venv_dir, f"rig_{rig_engine}")

    if rig_engine == "skintokens":
        commit = PINNED_MODELS["skintokens"]["code_commit"]
        repo_dir = paths.local_scratch / f"SkinTokens-{commit}"
        if not (repo_dir / "demo.py").exists():
            if on_log:
                on_log(f"Downloading pinned SkinTokens source ({commit[:8]})...")
            archive = paths.cache / f"skintokens_{commit[:8]}.zip"
            if not archive.exists():
                urllib.request.urlretrieve(
                    f"https://github.com/VAST-AI-Research/SkinTokens/archive/{commit}.zip", archive
                )
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(paths.local_scratch)
        for sub in ("experiments", "models"):
            drive_target = paths.cache / "rig" / commit / sub
            drive_target.mkdir(parents=True, exist_ok=True)
            link = repo_dir / sub
            if not link.exists():
                link.symlink_to(drive_target, target_is_directory=True)
    else:
        repo_dir = paths.local_scratch / "Make-It-Animatable"
        if not (repo_dir / "app.py").exists():
            if on_log:
                on_log("Cloning Make-It-Animatable (MIT)...")
            _stream_cmd(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    PINNED_MODELS["make_it_animatable"]["code_repo"],
                    str(repo_dir),
                ],
                env=env,
                on_log=on_log,
            )
        for sub in ("output", "data"):
            drive_target = paths.cache / "rig" / "mia" / sub
            drive_target.mkdir(parents=True, exist_ok=True)
            link = repo_dir / sub
            if not link.exists():
                link.symlink_to(drive_target, target_is_directory=True)

    marker = venv_dir / f".studio3d_rig_{rig_engine}_ready"
    if not marker.exists():
        if not py.exists():
            if on_log:
                on_log(f"Creating isolated Python 3.11 environment ({venv_name})...")
            _stream_cmd([uv, "venv", "--python", "3.11", str(venv_dir)], env=env, on_log=on_log)

        if rig_engine == "skintokens":
            if on_log:
                on_log("Installing PyTorch 2.7 + SkinTokens dependencies...")
            _stream_cmd(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(py),
                    "torch==2.7.0",
                    "torchvision==0.22.0",
                    "torchaudio==2.7.0",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu128",
                ],
                env=env,
                on_log=on_log,
            )
            _stream_cmd(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(py),
                    "-r",
                    str(repo_dir / "requirements.txt"),
                    "torch==2.7.0",
                    "torchvision==0.22.0",
                    "packaging",
                    "ninja",
                    "wheel",
                    "setuptools",
                    "psutil",
                    "trimesh",
                ],
                cwd=repo_dir,
                env=env,
                on_log=on_log,
            )
            _stream_cmd(
                [uv, "pip", "install", "--python", str(py), "flash-attn>=2.8,<3", "--no-build-isolation", "--no-deps"],
                cwd=repo_dir,
                env=env,
                on_log=on_log,
            )
            if (repo_dir / "download.py").exists():
                if on_log:
                    on_log("Checking/downloading SkinTokens weights to Drive cache...")
                _stream_cmd([str(py), "download.py", "--model"], cwd=repo_dir, env=env, on_log=on_log)
        else:
            if on_log:
                on_log("Installing Make-It-Animatable dependencies (first run takes ~2-3 min)...")
            _stream_cmd(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(py),
                    "-r",
                    str(repo_dir / "requirements.txt"),
                    "huggingface_hub",
                ],
                cwd=repo_dir,
                env=env,
                on_log=on_log,
            )
            if not (repo_dir / "output" / "best" / "new" / "bw.pth").exists():
                if on_log:
                    on_log("Downloading Make-It-Animatable checkpoints to Drive cache...")
                dl_code = (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download('jasongzy/Make-It-Animatable', "
                    f"allow_patterns=['output/best/new/**', 'data/**'], local_dir={str(repo_dir)!r})"
                )
                _stream_cmd([str(py), "-c", dl_code], cwd=repo_dir, env=env, on_log=on_log)

        marker.write_text("ok", encoding="utf-8")

    return py, repo_dir, env


def run_gen_worker(
    paths: StudioPaths,
    out_dir: Path,
    glb_path: Path,
    options: Dict[str, Any],
    on_log: Optional[LogFn] = None,
) -> None:
    """Invoke gen_worker.py in the isolated generation virtualenv."""
    py, repo_dir, env = ensure_gen_env(paths, on_log=on_log)
    worker_script = Path(__file__).resolve().parent / "gen_worker.py"
    payload = {
        "repo_dir": str(repo_dir),
        "out_dir": str(out_dir),
        "glb_path": str(glb_path),
        "options": options,
    }
    _stream_cmd([str(py), str(worker_script), json.dumps(payload)], cwd=repo_dir, env=env, on_log=on_log)


def run_rig_worker(
    paths: StudioPaths,
    input_glb: Path,
    output_glb: Path,
    rig_engine: str,
    on_log: Optional[LogFn] = None,
) -> None:
    """Invoke rig_worker.py in the isolated rigging virtualenv."""
    py, repo_dir, env = ensure_rig_env(paths, rig_engine=rig_engine, on_log=on_log)
    worker_script = Path(__file__).resolve().parent / "rig_worker.py"
    payload = {
        "repo_dir": str(repo_dir),
        "input_glb": str(input_glb),
        "output_glb": str(output_glb),
        "rig_engine": rig_engine,
    }
    _stream_cmd([str(py), str(worker_script), json.dumps(payload)], cwd=repo_dir, env=env, on_log=on_log)
