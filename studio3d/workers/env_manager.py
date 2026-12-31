"""Isolated uv virtualenv + tar.zst Drive Snapshot manager for GPU workers.

Lifecycle per worker (`gen_<gpu_tag>`, `rig_mia`, `rig_skintokens`):
1. Same Colab session (2nd job): `/content/.../envs/<key>` already unpacked -> 0s startup.
2. New Colab session (snapshot on Drive): `restore_env_snapshot` unpacks single `.tar.zst`
   to local NVMe SSD -> ~15-25s startup (zero pip/uv/git/nvcc).
3. First-ever run (no snapshot yet): builds self-contained `uv_python + venv + repo`,
   verifies imports, saves `.tar.zst` snapshot to Google Drive for all future sessions.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import re
import ctypes
import secrets
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from studio3d.config import PINNED_MODELS, StudioPaths
from studio3d.workers.snapshots import restore_env_snapshot, save_env_snapshot

LogFn = Callable[[str], None]

PIXAL_CODE_COMMIT = "f7cf38429b0bd264f1995f0f8743a88b1c728b94"
NAF_CODE_COMMIT = "37f2dfc180f2de53d98bd601109c0da0dd6b0f43"
TRELLIS_CODE_COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"

WHEEL_HASHES: Dict[str, str] = {
    "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl": "ff63440827d6933807dd06c8a5a2db7e51fd5f33c7f3dddcc766a80e0f419252",
    "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.6/natten-0.21.6%2Btorch2110cu128-cp312-cp312-linux_x86_64.whl": "b68ed41344b1f55e2b52fd54fc6a5849604f1ab929e221935051bce5351f24f4",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-a100-v1.0/cumesh-0.0.1-cp312-cp312-linux_x86_64.whl": "f8ad5972854915a1128b2338e79bba5841f25f09ba8d0e2fa18ff32d97211418",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-a100-v1.0/flex_gemm-1.0.0-cp312-cp312-linux_x86_64.whl": "46dd66c72b414d5e2396c0ba1c4ff24fe41ba06a59cf8f1ecb1975cd0eaa20cf",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-a100-v1.0/o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl": "23f601c69d5477f55822e2593baa7bd43b0a92ff47dad952ab59d27f7eadc31c",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-l4-v1.1/cumesh-0.0.1-cp312-cp312-linux_x86_64.whl": "0f37228ac3e617683f2a864839b23890c68e12450937f49098059fa52bc68b8c",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-l4-v1.1/flex_gemm-1.0.0-cp312-cp312-linux_x86_64.whl": "eba0ad5d5798d61877e73d47e0e8de59b547e6edbd97b982ae8973014b997c6e",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-l4-v1.1/o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl": "6c6c568990d809d404c441b3220cc73bb9b051f6164f9082e519587e090901f4",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-t4-v1.0/cumesh-0.0.1-cp312-cp312-linux_x86_64.whl": "538e501ebd00f9004a1c1902a2869621dff640b011b16597e545f945264ea7a0",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-t4-v1.0/flex_gemm-1.0.0-cp312-cp312-linux_x86_64.whl": "8dac63848c6849be2e7e0dc2c6a1fc781311ea86d5a4d297c0be4f2a1e79ae91",
    "https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-t4-v1.0/o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl": "a4d80cd507e8f610f287c2820123b17dd23f55081939296abe6254198faaea12",
}


def redact(message: str, secret: str | None = None) -> str:
    for token in (secret, os.getenv("HF_TOKEN")):
        if token:
            message = message.replace(token, "[gizli]")
    return re.sub(r"hf_[a-zA-Z0-9]{8,}", "[gizli]", message)


def _stream_cmd(
    cmd: list[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    on_log: Optional[LogFn] = None,
) -> None:
    secret = (env or os.environ).get("HF_TOKEN")
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        text = redact(line.rstrip(), secret)
        if text and on_log:
            on_log(text)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} hata koduyla çıktı ({rc}).")


def detect_gpu_tag() -> str:
    """Detect GPU architecture tag ('t4', 'l4', 'a100') for prebuilt CUDA wheels & snapshot naming."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            sm = f"{cap[0]}{cap[1]}"
            return {"75": "t4", "80": "a100", "89": "l4"}.get(sm, f"sm{sm}")
    except Exception:
        pass
    return "unknown"


def _legacy_frozen_towers_dir() -> Optional[Path]:
    """Return existing MyDrive/FrozenTowers3D path if the user already has V3/V4 caches on Drive."""
    p = Path("/content/drive/MyDrive/FrozenTowers3D")
    return p if p.is_dir() else None


def _ensure_uv(on_log: Optional[LogFn] = None) -> str:
    found = shutil.which("uv")
    if found:
        return found
    if on_log:
        on_log("uv paket yöneticisi kuruluyor...")
    _stream_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], on_log=on_log)
    found = shutil.which("uv")
    if not found:
        raise RuntimeError("uv kuruldu ancak PATH içinde bulunamadı.")
    return found


def _download_cached(url: str, dest: Path, on_log: Optional[LogFn] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = WHEEL_HASHES.get(url)

    def _valid(p: Path) -> bool:
        if not p.is_file() or p.stat().st_size == 0:
            return False
        if expected:
            with p.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
                return digest.hexdigest() == expected
        return True

    if _valid(dest):
        return dest

    # Also check legacy FrozenTowers3D wheel cache to avoid re-downloading!
    legacy = _legacy_frozen_towers_dir()
    if legacy is not None:
        for cand in (legacy / "cache" / "wheels").rglob(dest.name):
            if _valid(cand):
                if on_log:
                    on_log(f"Eski FrozenTowers3D önbelleğinden kopyalandı: {dest.name}")
                shutil.copyfile(cand, dest)
                return dest

    if on_log:
        on_log(f"İndiriliyor (Drive önbelleğine): {dest.name}...")
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
    if not _valid(part):
        part.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 doğrulaması başarısız: {url}")
    os.replace(part, dest)
    return dest


def _build_worker_env(
    paths: StudioPaths,
    env_box: Path,
    cache_subdir: str,
    extra_cuda_dir: Optional[Path] = None,
    engine: str = "",
) -> Dict[str, str]:
    venv_dir = env_box / "venv"
    uv_py_dir = env_box / "uv_python"
    hf_cache = paths.cache / cache_subdir / "hf"
    torch_cache = paths.cache / "torch"
    uv_cache = paths.local_scratch / "uv_cache"
    for d in (hf_cache, torch_cache, uv_cache, uv_py_dir):
        d.mkdir(parents=True, exist_ok=True)

    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    path_parts = [str(bin_dir)]
    if extra_cuda_dir is not None and (extra_cuda_dir / "bin").exists():
        path_parts.append(str(extra_cuda_dir / "bin"))
    path_parts.append(os.environ.get("PATH", ""))

    env = dict(os.environ)
    env.update(
        {
            "VIRTUAL_ENV": str(venv_dir),
            "UV_PYTHON_INSTALL_DIR": str(uv_py_dir),
            "UV_CACHE_DIR": str(uv_cache),
            "UV_LINK_MODE": "copy",
            "PATH": os.pathsep.join(path_parts),
            "HF_HOME": str(hf_cache),
            "TORCH_HOME": str(torch_cache),
            "HF_HUB_DISABLE_XET": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "ATTN_BACKEND": "flash_attn" if engine == "trellis2" else "sdpa",
            "SPARSE_ATTN_BACKEND": "flash_attn" if engine == "trellis2" else "sdpa",
            "TOKENIZERS_PARALLELISM": "false",
            "MAX_JOBS": "2",
        }
    )
    env.pop("PYTHONPATH", None)
    env.pop("HF_TOKEN", None)  # Only model downloads / inference need credentials.
    env.pop("STUDIO3D_TOKEN", None)
    if extra_cuda_dir is not None and extra_cuda_dir.exists():
        env["CUDA_HOME"] = str(extra_cuda_dir)
        libs = venv_dir / "lib/python3.12/site-packages/nvidia"
        if libs.exists():
            env["CPATH"] = ":".join([str(extra_cuda_dir / "include")] + [str(d) for d in libs.glob("*/include")])
            env["LIBRARY_PATH"] = ":".join([str(extra_cuda_dir / "lib")] + [str(d) for d in libs.glob("*/lib")])
    return env


def _python_ok(py: Path, import_check: str, env: Dict[str, str]) -> bool:
    if not py.exists():
        return False
    try:
        return subprocess.call([str(py), "-c", import_check], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def _ensure_cuda128_toolkit(cuda_dir: Path, cache_dir: Path, on_log: Optional[LogFn] = None) -> None:
    if (cuda_dir / "bin/nvcc").exists():
        return
    if on_log:
        on_log("CUDA 12.8 nvcc derleyici araçları hazırlanıyor...")
    base_url = "https://developer.download.nvidia.com/compute/cuda/redist/"
    data = json.loads(urllib.request.urlopen(base_url + "redistrib_12.8.1.json", timeout=60).read().decode("utf-8"))
    cuda_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cuda_nvcc", "cuda_cudart", "cuda_cccl"):
        info = data[name]["linux-x86_64"]
        archive = cache_dir / f"{name}_12.8.1.tar.xz"
        if not archive.is_file():
            urllib.request.urlretrieve(base_url + info["relative_path"], archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != info["sha256"]:
            archive.unlink(missing_ok=True)
            raise RuntimeError(f"CUDA arşivi SHA-256 hatası: {name}")
        subprocess.run(["tar", "-xf", str(archive), "--strip-components=1", "-C", str(cuda_dir)], check=True)
    if not (cuda_dir / "lib64").exists() and (cuda_dir / "lib").exists():
        (cuda_dir / "lib64").symlink_to(cuda_dir / "lib", target_is_directory=True)


def ensure_gen_env(
    paths: StudioPaths, engine: str = "pixal3d_mv", on_log: Optional[LogFn] = None
) -> Tuple[Path, Path, Dict[str, str]]:
    """Prepare or restore isolated Python 3.12 + CUDA 12.8 environment for Pixal3D / TRELLIS.2."""
    gpu_tag = detect_gpu_tag()
    if gpu_tag not in ("t4", "l4", "a100"):
        raise RuntimeError(f"Desteklenmeyen GPU mimarisi ({gpu_tag}). L4 veya A100 seçin.")
    if engine == "trellis2" and gpu_tag == "t4":
        raise RuntimeError("TRELLIS.2 için L4 veya A100 GPU gereklidir.")

    env_key = f"gen_{gpu_tag}"
    env_box = paths.envs_root / env_key
    venv_dir = env_box / "venv"
    repo_dir = env_box / "repo"
    cuda_dir = env_box / "cuda"
    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    check_stmt = "import torch,natten,cumesh,flex_gemm,o_voxel,nvdiffrast.torch; assert natten.HAS_LIBNATTEN"

    def ready():
        return ((repo_dir / "inference_mv.py").is_file()
                and (engine != "trellis2" or (env_box / "trellis2_repo/trellis2/pipelines").is_dir())
                and _python_ok(py, check_stmt, env))

    env = _build_worker_env(paths, env_box, "gen", extra_cuda_dir=cuda_dir, engine=engine)

    # 1. Already unpacked in current Colab VM?
    if ready():
        if engine != "trellis2" or _python_ok(py, "import flash_attn", env):
            return py, repo_dir, env

    # 2. Try fast ~20s tar.zst snapshot restore from Google Drive!
    if restore_env_snapshot(paths.envs_root, env_key, paths.snapshots, on_log=on_log):
        env = _build_worker_env(paths, env_box, "gen", extra_cuda_dir=cuda_dir, engine=engine)
        if ready():
            if engine == "trellis2" and not _python_ok(py, "import flash_attn", env):
                uv = _ensure_uv(on_log)
                _stream_cmd(
                    [uv, "pip", "install", "--python", str(py), "flash-attn>=2.8,<3", "--no-build-isolation", "--no-deps"],
                    env=env,
                    on_log=on_log,
                )
                save_env_snapshot(paths.envs_root, env_key, paths.snapshots, on_log=on_log)
            return py, repo_dir, env

    # 3. First-time build (runs ONCE, then snapshots to Drive forever)
    if on_log:
        on_log(f"İlk kurulum: {env_key} ortamı hazırlanıyor (bitince Drive'a snapshot alınacak, bir daha kurulmayacak)...")
    shutil.rmtree(env_box, ignore_errors=True)
    env_box.mkdir(parents=True, exist_ok=True)
    uv = _ensure_uv(on_log)
    env = _build_worker_env(paths, env_box, "gen", extra_cuda_dir=cuda_dir, engine=engine)

    _stream_cmd([uv, "venv", "--managed-python", "--seed", "--python", "3.12", str(venv_dir)], env=env, on_log=on_log)
    _stream_cmd(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "torch==2.11.0+cu128",
            "torchvision==0.26.0+cu128",
            "torchaudio==2.11.0+cu128",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
            "--extra-index-url",
            "https://pypi.org/simple",
            "--index-strategy",
            "unsafe-best-match",
        ],
        env=env,
        on_log=on_log,
    )

    _ensure_cuda128_toolkit(cuda_dir, paths.wheels, on_log=on_log)
    env = _build_worker_env(paths, env_box, "gen", extra_cuda_dir=cuda_dir, engine=engine)

    py_pkgs = [
        "ninja", "wheel", "setuptools", "packaging", "safetensors", "huggingface_hub",
        "pillow==12.0.0", "imageio==2.37.2", "imageio-ffmpeg==0.6.0",
        "tqdm==4.67.1", "easydict==1.13", "opencv-python-headless==4.12.0.88",
        "trimesh==4.10.1", "pygltflib", "plyfile==1.1.3", "zstandard==0.25.0",
        "transformers==4.57.3", "kornia==0.8.2", "kornia-rs", "timm==1.0.22",
        "diffusers==0.37.1", "accelerate==1.13.0", "tensorboard",
        "psutil", "einops", "scipy",
    ]
    _stream_cmd([uv, "pip", "install", "--python", str(py), *py_pkgs], env=env, on_log=on_log)

    if engine == "trellis2":
        _stream_cmd(
            [uv, "pip", "install", "--python", str(py), "flash-attn>=2.8,<3", "--no-build-isolation", "--no-deps"],
            env=env,
            on_log=on_log,
        )

    utils3d_whl = _download_cached(
        "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl",
        paths.wheels / "utils3d-0.0.2-py3-none-any.whl",
        on_log=on_log,
    )
    _stream_cmd([uv, "pip", "install", "--python", str(py), "--no-deps", str(utils3d_whl)], env=env, on_log=on_log)

    rel_ver = "v1.1" if gpu_tag == "l4" else "v1.0"
    rel_base = f"https://github.com/Skquark/AEI-Colab-Notebooks/releases/download/wheels-{gpu_tag}-{rel_ver}"
    for wname in (
        "o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl",
        "cumesh-0.0.1-cp312-cp312-linux_x86_64.whl",
        "flex_gemm-1.0.0-cp312-cp312-linux_x86_64.whl",
    ):
        whl = _download_cached(
            f"{rel_base}/{wname}",
            paths.wheels / f"py312_cu128_{gpu_tag}_{rel_ver}" / wname,
            on_log=on_log,
        )
        _stream_cmd([uv, "pip", "install", "--python", str(py), "--no-deps", "--reinstall", str(whl)], env=env, on_log=on_log)

    natten_whl = _download_cached(
        "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.6/natten-0.21.6%2Btorch2110cu128-cp312-cp312-linux_x86_64.whl",
        paths.wheels / "natten-0.21.6+torch2110cu128-cp312-cp312-linux_x86_64.whl",
        on_log=on_log,
    )
    _stream_cmd([uv, "pip", "install", "--python", str(py), "--no-deps", "--reinstall", str(natten_whl)], env=env, on_log=on_log)

    nv_dir = paths.wheels / f"nvdiffrast040_py312_torch2110cu128_{gpu_tag}"
    nv_dir.mkdir(parents=True, exist_ok=True)
    nv_wheels = sorted(nv_dir.glob("nvdiffrast*.whl"))
    if not nv_wheels:
        legacy = _legacy_frozen_towers_dir()
        if legacy is not None:
            nv_wheels = sorted((legacy / "cache" / "wheels").rglob(f"*nvdiffrast*{gpu_tag}*/*.whl"))
            if nv_wheels:
                shutil.copyfile(nv_wheels[-1], nv_dir / nv_wheels[-1].name)
                nv_wheels = sorted(nv_dir.glob("nvdiffrast*.whl"))
    if not nv_wheels:
        if on_log:
            on_log("nvdiffrast ilk kez derlenip Drive'a kaydediliyor (yalnızca 1 kez yapılır)...")
        _stream_cmd(
            [
                str(py), "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
                "--wheel-dir", str(nv_dir),
                "git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0",
            ],
            env=env,
            on_log=on_log,
        )
        nv_wheels = sorted(nv_dir.glob("nvdiffrast*.whl"))
    _stream_cmd([uv, "pip", "install", "--python", str(py), "--no-deps", "--reinstall", str(nv_wheels[-1])], env=env, on_log=on_log)

    # Extract pinned Pixal3D & TRELLIS.2 sources into repo_dir
    pix_zip = _download_cached(
        f"https://github.com/TencentARC/Pixal3D/archive/{PIXAL_CODE_COMMIT}.zip",
        paths.cache / f"Pixal3D-{PIXAL_CODE_COMMIT[:8]}.zip",
        on_log=on_log,
    )
    with zipfile.ZipFile(pix_zip) as zf:
        zf.extractall(env_box)
    extracted_pix = env_box / f"Pixal3D-{PIXAL_CODE_COMMIT}"
    extracted_pix.rename(repo_dir)

    naf_file = repo_dir / "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py"
    if naf_file.exists():
        txt = naf_file.read_text(encoding="utf-8")
        naf_file.write_text(
            txt.replace('"valeoai/NAF", "naf"', f'"valeoai/NAF:{NAF_CODE_COMMIT}", "naf"'),
            encoding="utf-8",
        )

    tre_zip = _download_cached(
        f"https://github.com/microsoft/TRELLIS.2/archive/{TRELLIS_CODE_COMMIT}.zip",
        paths.cache / f"TRELLIS2-{TRELLIS_CODE_COMMIT[:8]}.zip",
        on_log=on_log,
    )
    with zipfile.ZipFile(tre_zip) as zf:
        zf.extractall(env_box)
    (env_box / f"TRELLIS.2-{TRELLIS_CODE_COMMIT}").rename(env_box / "trellis2_repo")

    _stream_cmd([str(py), "-c", check_stmt], env=env, on_log=on_log)
    save_env_snapshot(paths.envs_root, env_key, paths.snapshots, on_log=on_log)
    return py, repo_dir, env


def _attach_rig_weight_links(paths: StudioPaths, rig_engine: str, repo_dir: Path) -> None:
    """Point repo weight subdirectories to persistent Google Drive model storage."""
    legacy = _legacy_frozen_towers_dir()
    if rig_engine == "skintokens":
        commit = PINNED_MODELS["skintokens"]["code_commit"]
        for sub in ("experiments", "models"):
            drive_target = paths.models / "SkinTokens" / sub
            if not any(drive_target.glob("*")) and legacy is not None:
                legacy_cand = legacy / "cache" / "rig" / commit / sub
                if legacy_cand.is_dir() and any(legacy_cand.glob("*")):
                    drive_target = legacy_cand
            drive_target.mkdir(parents=True, exist_ok=True)
            link = repo_dir / sub
            if link.is_symlink() or link.exists():
                if link.is_symlink():
                    link.unlink()
                elif link.is_dir() and not any(link.iterdir()):
                    link.rmdir()
            if not link.exists():
                link.symlink_to(drive_target, target_is_directory=True)
    else:
        # GitHub source archives can already contain data/Mixamo as an empty submodule.
        for parent, child in (("data", "Mixamo"), ("output", "best/new")):
            base = repo_dir / parent
            if base.is_symlink():  # Older snapshots linked the whole parent.
                base.unlink()
            link = base / child
            drive_target = paths.models / "MakeItAnimatable" / parent / child
            drive_target.mkdir(parents=True, exist_ok=True)
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            elif link.is_dir() and not any(link.iterdir()):
                link.rmdir()
            if not link.exists():
                link.symlink_to(drive_target, target_is_directory=True)


def _detach_rig_weight_links(rig_engine: str, repo_dir: Path) -> None:
    subs = ("experiments", "models") if rig_engine == "skintokens" else ("output", "data", "output/best/new", "data/Mixamo")
    for sub in subs:
        link = repo_dir / sub
        if link.is_symlink():
            link.unlink()


def _rig_file_ok(path: Path) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    if path.suffix == ".json":
        try:
            return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        except ValueError:
            return False
    if path.suffix == ".fbx":
        with path.open("rb") as stream:
            prefix = stream.read(128).lstrip()
        return path.stat().st_size > 1024 and prefix.startswith((b"Kaydara FBX Binary", b"; FBX"))
    if path.suffix in (".pth", ".ckpt"):
        with path.open("rb") as stream:
            magic = stream.read(2)
        # Modern torch.save writes a zip central directory at EOF.
        if magic == b"PK":
            return zipfile.is_zipfile(path)
        return magic.startswith(b"\x80") and path.stat().st_size > 1024
    return path.stat().st_size > 1024


def _model_env(paths, env):
    token = paths.hf_token if paths.hf_token is not None else os.getenv("HF_TOKEN")
    return {**env, "HF_TOKEN": token} if token else env


def _ensure_headless_libs(on_log):
    if not sys.platform.startswith("linux"):
        return
    packages = {"libGL.so.1": "libgl1", "libXi.so.6": "libxi6", "libXrender.so.1": "libxrender1",
                "libXfixes.so.3": "libxfixes3", "libXext.so.6": "libxext6",
                "libXxf86vm.so.1": "libxxf86vm1", "libSM.so.6": "libsm6", "libEGL.so.1": "libegl1"}
    missing = []
    for lib, package in packages.items():
        try:
            ctypes.CDLL(lib)
        except OSError:
            missing.append(package)
    if missing:
        try:
            _stream_cmd(["apt-get", "update", "-qq"], on_log=on_log)
            _stream_cmd(["apt-get", "install", "-y", "-qq", *missing], on_log=on_log)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError("Blender bpy için eksik Linux kitaplıklarını kurun. "
                               "apt-get update && apt-get install -y " + " ".join(missing)) from exc


def _ensure_rig_weights(
    paths: StudioPaths, rig_engine: str, py: Path, repo_dir: Path, env: Dict[str, str], on_log: Optional[LogFn]
) -> None:
    """Ensure model weights exist on persistent Google Drive (zero download if already cached)."""
    _attach_rig_weight_links(paths, rig_engine, repo_dir)
    if rig_engine == "skintokens":
        groups = [
            ("VAST-AI/SkinTokens", "model", repo_dir, [
                "experiments/skin_vae_2_10_32768/last.ckpt",
                "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
            ]),
            ("Qwen/Qwen3-0.6B", "model", repo_dir / "models/Qwen3-0.6B",
             ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"]),
        ]
    else:
        checkpoints = [f"output/best/new/{name}.pth" for name in
                       ("bw", "bw_normal", "joints", "joints_coarse", "pose")]
        groups = [
            ("jasongzy/Mixamo", "dataset", repo_dir / "data/Mixamo", ["bones.fbx", "bones_vroid.fbx"]),
            ("jasongzy/Make-It-Animatable", "model", repo_dir, checkpoints),
        ]

    for repo, kind, dest, names in groups:
        missing = [name for name in names if not _rig_file_ok(dest / name)]
        if not missing:
            continue
        if on_log:
            on_log(f"{repo} eksik dosyalar indiriliyor: {missing}")
        # Run the hub client inside the isolated environment.
        code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download({repo!r}, repo_type={kind!r}, allow_patterns={missing!r}, "
            f"local_dir={str(dest)!r}, force_download=True)"
        )
        hint = (f"{repo} indirilemedi. Bağlantıyı, Drive alanını ve 2. hücredeki HF_TOKEN okuma iznini kontrol edin.")
        if repo == "jasongzy/Mixamo":
            hint += (" https://huggingface.co/datasets/jasongzy/Mixamo sayfasında koşulları kabul edin "
                     "ve aynı hesabın erişim izni olan tokenını kullanın.")
        try:
            _stream_cmd([str(py), "-c", code], cwd=repo_dir, env=_model_env(paths, env), on_log=on_log)
        except RuntimeError as exc:
            raise RuntimeError(hint) from exc
        failed = [name for name in missing if not _rig_file_ok(dest / name)]
        if failed:
            raise RuntimeError(f"Incomplete · Eksik dosyalar {failed}. {hint}")


def ensure_rig_env(
    paths: StudioPaths, rig_engine: str, on_log: Optional[LogFn] = None
) -> Tuple[Path, Path, Dict[str, str]]:
    """Prepare or restore isolated Python 3.11 environment for Make-It-Animatable or SkinTokens."""
    if rig_engine == "skintokens" and detect_gpu_tag() in ("t4", "sm75"):
        raise RuntimeError("SkinTokens requires SM80+ (T4/SM75 unsupported).")
    _ensure_headless_libs(on_log)
    env_key = "rig_skintokens" if rig_engine == "skintokens" else "rig_mia"
    env_box = paths.envs_root / env_key
    venv_dir = env_box / "venv"
    repo_dir = env_box / "repo"
    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    check_stmt = (
        "import torch,bpy,flash_attn,scipy" if rig_engine == "skintokens" else "import torch,bpy,trimesh,pytorch3d,torch_cluster,gradio,spaces"
    )
    entry_file = "demo.py" if rig_engine == "skintokens" else "app.py"

    env = _build_worker_env(paths, env_box, env_key)

    def _patch_skintokens_scipy() -> bool:
        if rig_engine != "skintokens" or not (repo_dir / entry_file).exists():
            return False
        if not _python_ok(py, "import torch,bpy,flash_attn", env):
            return False
        uv_bin = _ensure_uv(on_log)
        if on_log:
            on_log("SkinTokens ortamına eksik scipy paketi ekleniyor (~2 sn)...")
        _stream_cmd([uv_bin, "pip", "install", "--python", str(py), "scipy"], env=env, on_log=on_log)
        if not _python_ok(py, check_stmt, env):
            return False
        _detach_rig_weight_links(rig_engine, repo_dir)
        save_env_snapshot(paths.envs_root, env_key, paths.snapshots, on_log=on_log)
        return True

    # 1. Already unpacked in current Colab VM?
    if (repo_dir / entry_file).exists() and (_python_ok(py, check_stmt, env) or _patch_skintokens_scipy()):
        _ensure_rig_weights(paths, rig_engine, py, repo_dir, env, on_log)
        return py, repo_dir, env

    # 2. Try ~15-20s tar.zst snapshot restore from Google Drive!
    if restore_env_snapshot(paths.envs_root, env_key, paths.snapshots, on_log=on_log):
        env = _build_worker_env(paths, env_box, env_key)
        if (repo_dir / entry_file).exists() and (_python_ok(py, check_stmt, env) or _patch_skintokens_scipy()):
            _ensure_rig_weights(paths, rig_engine, py, repo_dir, env, on_log)
            return py, repo_dir, env

    # 3. First-time build (runs ONCE, then snapshots to Drive forever)
    if on_log:
        on_log(f"İlk kurulum: {env_key} ortamı hazırlanıyor (bitince Drive'a snapshot alınacak, bir daha kurulmayacak)...")
    shutil.rmtree(env_box, ignore_errors=True)
    env_box.mkdir(parents=True, exist_ok=True)
    uv = _ensure_uv(on_log)
    env = _build_worker_env(paths, env_box, env_key)

    _stream_cmd([uv, "venv", "--managed-python", "--seed", "--python", "3.11", str(venv_dir)], env=env, on_log=on_log)

    if rig_engine == "skintokens":
        commit = PINNED_MODELS["skintokens"]["code_commit"]
        archive = _download_cached(
            f"https://github.com/VAST-AI-Research/SkinTokens/archive/{commit}.zip",
            paths.cache / f"skintokens_{commit[:8]}.zip",
            on_log=on_log,
        )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(env_box)
        (env_box / f"SkinTokens-{commit}").rename(repo_dir)

        _stream_cmd(
            [
                uv, "pip", "install", "--python", str(py),
                "torch==2.7.0", "torchvision==0.22.0", "torchaudio==2.7.0",
                "--index-url", "https://download.pytorch.org/whl/cu128",
            ],
            env=env,
            on_log=on_log,
        )
        _stream_cmd(
            [
                uv, "pip", "install", "--python", str(py),
                "-r", str(repo_dir / "requirements.txt"),
                "torch==2.7.0", "torchvision==0.22.0",
                "transformers==4.57.3", "diffusers==0.37.1",
                "packaging", "ninja", "wheel", "setuptools", "psutil", "numpy<2.3", "trimesh", "scipy",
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
    else:
        mia = PINNED_MODELS["make_it_animatable"]
        commit = mia["code_commit"]
        archive = _download_cached(
            f"{mia['code_repo']}/archive/{commit}.zip", paths.cache / f"mia_{commit}.zip", on_log
        )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(env_box)
        (env_box / f"Make-It-Animatable-{commit}").rename(repo_dir)
        converter = _download_cached(
            "https://github.com/facebookincubator/FBX2glTF/releases/download/v0.9.7/FBX2glTF-linux-x64",
            paths.cache / "FBX2glTF-0.9.7", on_log
        )
        binary = repo_dir / "util/FBX2glTF"
        shutil.copyfile(converter, binary)
        binary.chmod(0o755)
        # Preserve upstream CUDA indexes and PyG find-links, including the PyTorch3D build.
        _stream_cmd(
            [uv, "pip", "install", "--python", str(py), "-r", "requirements.txt",
             "--index-strategy", "unsafe-best-match", "gradio<6", "huggingface_hub<1",
             "torch-cluster==1.6.3+pt21cu121"],
            cwd=repo_dir, env=env, on_log=on_log,
        )

    try:
        _stream_cmd([str(py), "-c", check_stmt], cwd=repo_dir, env=env, on_log=on_log)
    except RuntimeError as exc:
        raise RuntimeError("Rig ortamı açılamadı. Günlükte bpy için eksik .so dosyalarını "
                           "ve PyTorch/CUDA sürümlerini kontrol edin.") from exc

    # Detach Drive weight symlinks before packing so snapshot holds ONLY code+venv (~1.8 GB)
    _detach_rig_weight_links(rig_engine, repo_dir)
    save_env_snapshot(paths.envs_root, env_key, paths.snapshots, on_log=on_log)

    # Now ensure weights are downloaded once to Drive and linked
    _ensure_rig_weights(paths, rig_engine, py, repo_dir, env, on_log)
    return py, repo_dir, env


class GenerationSession:
    """One child per GPU queue. Only the queue thread dispatches requests."""

    def __init__(self, use_ssd=True):
        self.use_ssd = use_ssd
        self.stopping = False
        self.proc = None
        self.engine = None
        self.detail = ""
        self.ready = False

    def status(self):
        proc = self.proc
        alive = proc is not None and proc.poll() is None
        engine = self.engine if proc is None or alive else None
        return {"engine": engine, "ready": alive and self.ready, "detail": self.detail}

    def close(self):
        proc, self.proc = self.proc, None
        self.engine = None
        self.detail = ""
        self.ready = False
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            proc.stdin.close()
            proc.stdout.close()

    def request(self, paths, engine, payload, on_log):
        try:
            self._dispatch(paths, engine, payload, on_log)
        except BaseException:
            self.close()
            raise

    def _dispatch(self, paths, engine, payload, on_log):
        def log(message):
            message = redact(message, paths.hf_token)
            if message.startswith(("[SSD]", "[Model]", "[Snapshot]")):
                self.detail = message[:160]
            if on_log:
                on_log(message)

        if self.engine != engine or self.proc is None or self.proc.poll() is not None:
            self.close()
            self.engine = engine
            self.detail = "Çalışma ortamı hazırlanıyor"
            py, repo, env = ensure_gen_env(paths, engine=engine, on_log=log)
            if self.stopping and payload["preload"]:
                raise RuntimeError("Sunucu kapanıyor")
            script = Path(__file__).with_name("gen_worker.py")
            self.proc = subprocess.Popen(
                [str(py), "-u", str(script), "--serve"], cwd=repo,
                env={**_model_env(paths, env), "PYTHONIOENCODING": "utf-8"},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            self.repo = str(repo)
            if self.stopping and payload["preload"]:
                raise RuntimeError("Sunucu kapanıyor")
        else:
            log(f"[Model] {engine} bellekte hazır, yeniden kullanılıyor")
        proc = self.proc
        ack = "studio3d_done_" + secrets.token_hex(16)
        payload.update(repo_dir=self.repo, models_root=str(paths.models), ack=ack)
        if self.use_ssd:
            payload["ssd"] = str(paths.local_scratch / "weights")
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        last = ""
        for line in proc.stdout:
            line = line.rstrip()
            if line == ack:
                self.ready = True
                self.detail = "Hazır"
                return
            if line:
                log(line)
                last = redact(line, paths.hf_token)
        raise RuntimeError(f"Pixal3D kapandı ({proc.wait()}): {last[-400:]}")


def run_gen_worker(
    paths: StudioPaths,
    out_dir: Path | None,
    glb_path: Path | None,
    options: Dict[str, Any],
    on_log: Optional[LogFn] = None,
    session: GenerationSession | None = None,
) -> None:
    engine = options.get("engine", "pixal3d_mv")
    preload = out_dir is None
    if engine == "pixal3d_mv" and not preload and not any(
        (out_dir / f"{name}.png").exists() for name in ("right", "back", "left")
    ):
        engine = "pixal3d"
    payload = dict(out_dir=str(out_dir), glb_path=str(glb_path), preload=preload,
                   options={**options, "engine": engine})
    if session is not None:
        if engine in ("pixal3d_mv", "pixal3d"):
            session.request(paths, engine, payload, on_log)
            return
        session.close()
    py, repo_dir, env = ensure_gen_env(paths, engine=engine, on_log=on_log)
    payload.update(repo_dir=str(repo_dir), trellis_repo_dir=str(repo_dir.parent / "trellis2_repo"),
                   models_root=str(paths.models))
    worker_script = Path(__file__).with_name("gen_worker.py")
    _stream_cmd([str(py), "-u", str(worker_script), json.dumps(payload)], cwd=repo_dir,
                env=_model_env(paths, env), on_log=on_log)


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
    _stream_cmd([str(py), "-u", str(worker_script), json.dumps(payload)], cwd=repo_dir, env=env, on_log=on_log)


def run_animate_worker(paths: StudioPaths, input_glb: Path, output_glb: Path,
                       anim_file: Optional[Path | list[Path]] = None, on_log: Optional[LogFn] = None) -> None:
    """Reuse a live Blender interpreter. Never bootstrap a rig environment here."""
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for key in ("rig_skintokens", "rig_mia"):
        box = paths.envs_root / key
        for venv in (box / "venv", paths.envs_root / f"venv_{key}", paths.venvs / f"venv_{key}",
                     paths.local_scratch / f"venv_{key}", Path("/content") / f"venv_{key}"):
            py = venv / exe
            if not py.is_file():
                continue
            env = _build_worker_env(paths, box, key) if venv.parent == box else dict(os.environ)
            for variable in ("PYTHONPATH", "HF_TOKEN", "STUDIO3D_TOKEN"):
                env.pop(variable, None)
            if _python_ok(py, "import bpy", env):
                break
        else:
            continue
        break
    else:
        if not isinstance(anim_file, list):
            raise RuntimeError("bpy içeren hazır SkinTokens veya MIA rig ortamı bulunamadı.")
        from .kimodo_manager import blender
        py, env = blender(paths, on_log)

    if anim_file:
        sources = anim_file if isinstance(anim_file, list) else [anim_file]
    else:
        quaternius_dir = paths.models / "Animations" / "quaternius_v1"
        base_url = "https://raw.githubusercontent.com/J-Ponzo/gltf-universal-animation-library/main/glTF"
        try:
            gltf_path = _download_cached(
                f"{base_url}/AnimationLibrary_Godot_Standard.gltf",
                quaternius_dir / "AnimationLibrary_Godot_Standard.gltf",
                on_log,
            )
            _download_cached(
                f"{base_url}/AnimationLibrary_Godot_Standard.bin",
                quaternius_dir / "AnimationLibrary_Godot_Standard.bin",
                on_log,
            )
            sources = [gltf_path]
        except Exception as exc:
            if on_log:
                on_log(f"Quaternius CC0 kütüphanesi indirilemedi ({exc}); Soldier.glb yedeğine geçiliyor.")
            sources = [
                _download_cached(
                    "https://raw.githubusercontent.com/mrdoob/three.js/r170/examples/models/gltf/Soldier.glb",
                    paths.models / "Animations" / "Soldier.glb",
                    on_log,
                )
            ]
    payload = dict(target=str(input_glb.resolve()), output=str(output_glb.resolve()),
                   sources=[str(path.resolve()) for path in sources],
                   curated=anim_file is None)
    script = Path(__file__).resolve().with_name("animation_worker.py")
    _stream_cmd([str(py), "-u", str(script), json.dumps(payload)], env=env, on_log=on_log)
