"""Single-file tar.zst virtualenv + repo snapshot manager for Google Colab + Google Drive.

Why this exists:
- Google Drive FUSE chokes on 30,000 tiny Python/CUDA files in an unpacked virtualenv.
- Re-running `uv pip install` + compiling wheels on every Colab session wastes 10-20 minutes.
- Streaming ONE sequential `.tar.zst` archive from Google Drive to Colab's local NVMe SSD (`/content/`)
  and decompressing with multi-threaded `zstd -T0` restores an entire 3 GB PyTorch+CUDA+bpy
  environment in ~15-25 seconds with zero internet calls.
"""

from __future__ import annotations

import gzip
import tempfile
import os
import platform
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

LogFn = Callable[[str], None]

SNAPSHOT_SCHEMA_VERSION = "v2"


def _log(on_log: Optional[LogFn], msg: str) -> None:
    if on_log:
        on_log(msg)


def has_zstd_cli() -> bool:
    """Ensure `zstd` & `tar` CLI are available on Linux/Colab for multi-threaded tar.zst."""
    if platform.system() != "Linux":
        return False
    if shutil.which("zstd") and shutil.which("unzstd") and shutil.which("tar"):
        return True
    try:
        subprocess.run(
            ["apt-get", "update", "-qq"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "zstd"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        return False
    return bool(shutil.which("zstd") and shutil.which("unzstd") and shutil.which("tar"))


def snapshot_archive_path(snapshots_dir: Path, env_key: str) -> Path:
    """Return canonical archive path on Drive (.tar.zst on Linux if zstd exists, else .tar.gz fallback)."""
    zst = snapshots_dir / f"{env_key}_{SNAPSHOT_SCHEMA_VERSION}.tar.zst"
    if zst.exists() or has_zstd_cli():
        return zst
    return snapshots_dir / f"{env_key}_{SNAPSHOT_SCHEMA_VERSION}.tar.gz"


def find_existing_snapshot(snapshots_dir: Path, env_key: str) -> Optional[Path]:
    """Locate an existing complete snapshot archive on Drive for `env_key`."""
    for ext in (".tar.zst", ".tar.gz"):
        candidate = snapshots_dir / f"{env_key}_{SNAPSHOT_SCHEMA_VERSION}{ext}"
        if candidate.is_file() and candidate.stat().st_size > 64:
            return candidate
    return None


def list_snapshot_statuses(snapshots_dir: Path) -> Dict[str, Dict[str, object]]:
    """Inspect Drive snapshots directory and return human-readable status per worker."""
    known = {
        "rig_mia": "Make-It-Animatable (Rig)",
        "rig_skintokens": "SkinTokens (Rig)",
        "gen_l4": "Pixal3D / TRELLIS.2 (L4)",
        "gen_a100": "Pixal3D / TRELLIS.2 (A100)",
        "gen_t4": "Pixal3D (T4)",
    }
    out: Dict[str, Dict[str, object]] = {}
    for key, label in known.items():
        found = find_existing_snapshot(snapshots_dir, key)
        out[key] = {
            "label": label,
            "cached": found is not None,
            "size_mb": round(found.stat().st_size / (1024 * 1024), 1) if found else 0.0,
            "file": found.name if found else None,
        }
    return out


def save_env_snapshot(
    envs_root: Path,
    env_key: str,
    snapshots_dir: Path,
    exclude_rel_paths: Optional[List[str]] = None,
    on_log: Optional[LogFn] = None,
) -> Path:
    """Pack `envs_root / env_key` into a single sequential archive on Google Drive atomically."""
    target_dir = envs_root / env_key
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Environment directory missing: {target_dir}")

    snapshots_dir.mkdir(parents=True, exist_ok=True)
    use_zstd = has_zstd_cli()
    dest = snapshots_dir / f"{env_key}_{SNAPSHOT_SCHEMA_VERSION}{'.tar.zst' if use_zstd else '.tar.gz'}"
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()

    t0 = time.monotonic()
    _log(on_log, f"[Snapshot] Ortam Google Drive'a tek dosya olarak paketleniyor ({dest.name})...")

    # Stage archive on fast local SSD first so Drive write is one clean sequential stream!
    local_tmp = envs_root / f".tmp_{dest.name}"
    if local_tmp.exists():
        local_tmp.unlink()

    excludes = exclude_rel_paths or []

    try:
        if use_zstd:
            cmd = ["tar", "--use-compress-program=zstd -T0 -3", "-cf", str(local_tmp)]
            for ex in excludes:
                cmd.append(f"--exclude={env_key}/{ex}")
            cmd.extend(["-C", str(envs_root), env_key])
            subprocess.run(cmd, check=True)
        else:
            norm_ex = {f"{env_key}/{ex}".replace("\\", "/").rstrip("/") for ex in excludes}

            def _filter(ti: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
                n = ti.name.replace("\\", "/").rstrip("/")
                if any(n == ex or n.startswith(ex + "/") for ex in norm_ex):
                    return None
                return ti

            with tarfile.open(local_tmp, "w:gz") as tf:
                tf.add(target_dir, arcname=env_key, filter=_filter)

        size_mb = local_tmp.stat().st_size / (1024 * 1024)
        _log(on_log, f"[Snapshot] Drive'a aktarılıyor ({size_mb:.1f} MB)...")
        shutil.copyfile(local_tmp, part)
        os.replace(part, dest)
    finally:
        if local_tmp.exists():
            local_tmp.unlink()
        if part.exists():
            part.unlink()

    dt = time.monotonic() - t0
    _log(
        on_log,
        f"[Snapshot] Kaydedildi: {dest.name} ({size_mb:.1f} MB, {dt:.1f} sn). Sonraki Colab oturumlarında ~20 sn'de açılacak!",
    )
    return dest


def _extract(stream, stage: Path, key: str, original: Path) -> None:
    # uv can create absolute interpreter links within this environment.
    root = (stage / key).resolve()
    with tarfile.open(fileobj=stream, mode="r|") as tf:
        tf.errorlevel = 2
        for member in tf:
            name = Path(member.name)
            if not name.parts or name.parts[0] != key or ".." in name.parts:
                raise ValueError("Invalid archive path")
            dest = stage / name
            if not dest.resolve().is_relative_to(root) or dest.is_symlink():
                raise ValueError("Unsafe snapshot destination")
            if member.issym() or member.islnk():
                link = Path(member.linkname)
                if member.issym() and link.is_absolute():
                    link = root / link.relative_to(original.absolute())
                    member.linkname = os.path.relpath(link, dest.parent)
                base = dest.parent if member.issym() else stage
                if not (base / member.linkname).resolve().is_relative_to(root):
                    raise ValueError("Unsafe snapshot link")
            elif not (member.isfile() or member.isdir()):
                raise ValueError("Unsupported snapshot entry")
            if hasattr(tarfile, "data_filter"):
                tf.extract(member, path=stage, filter="data")
            else:
                # Earlier Python 3.10 patch releases lack extraction filters.
                if member.issym() or member.islnk():
                    raise ValueError("Update Python for safe link support")
                member.mode &= 0o755
                tf.extract(member, path=stage, set_attrs=False)
                if member.isfile():
                    dest.chmod(member.mode)
    # Drain padding and check gzip CRC / zstd process exit before swapping.
    while stream.read(1024 * 1024):
        pass


def restore_env_snapshot(
    envs_root: Path,
    env_key: str,
    snapshots_dir: Path,
    on_log: Optional[LogFn] = None,
) -> bool:
    """Restore `envs_root / env_key` from Drive snapshot in ~15-25s if present. Returns True on success."""
    archive = find_existing_snapshot(snapshots_dir, env_key)
    if archive is None:
        return False

    envs_root.mkdir(parents=True, exist_ok=True)
    target_dir = envs_root / env_key
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=envs_root) as tmp:
            stage = Path(tmp)
            local_copy = stage / "archive"
            shutil.copyfile(archive, local_copy)
            if archive.name.endswith(".tar.zst"):
                if not has_zstd_cli():
                    raise RuntimeError("Snapshot için zstd kurulamadı.")
                with subprocess.Popen(["unzstd", "-c", str(local_copy)], stdout=subprocess.PIPE) as proc:
                    _extract(proc.stdout, stage, env_key, target_dir)
                if proc.returncode:
                    raise RuntimeError("Invalid zstd stream")
            else:
                with gzip.open(local_copy, "rb") as stream:
                    _extract(stream, stage, env_key, target_dir)
            ready = stage / env_key
            entry = {"rig_mia": "app.py", "rig_skintokens": "demo.py"}.get(env_key, "inference_mv.py")
            if env_key.startswith("motion_"):
                entry = "kimodo.ready"
            if not (ready / "repo" / entry).is_file() or not any(
                (ready / "venv" / py).is_file() for py in ("bin/python", "Scripts/python.exe")
            ):
                raise ValueError("Incomplete environment")
            backup = stage / "previous"
            if target_dir.exists():
                os.replace(target_dir, backup)
            try:
                os.replace(ready, target_dir)
            except BaseException:
                if backup.exists():
                    os.replace(backup, target_dir)
                raise
    except Exception as exc:
        _log(on_log, f"[Snapshot] Geri yükleme başarısız: {exc}")
        return False

    dt = time.monotonic() - t0
    _log(on_log, f"[Snapshot] Ortam {dt:.1f} saniyede hazır! (pip/uv kurulumu atlandı)")
    return target_dir.is_dir()
