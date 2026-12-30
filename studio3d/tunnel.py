"""Colab and local tunnel helpers (cloudflared public URL + Colab native port proxy)."""

from __future__ import annotations

import queue
import os
import socket
import time
from contextlib import contextmanager
import threading
import platform
import re
import shutil
import stat
import subprocess
import urllib.request
from pathlib import Path
from typing import Optional, Tuple


CLOUDFLARED_LINUX_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)


def ensure_cloudflared(bin_dir: Path, drive_cache_dir: Optional[Path] = None) -> Path:
    """Return path to executable cloudflared on local SSD, caching binary on Google Drive."""
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    bin_dir.mkdir(parents=True, exist_ok=True)
    fname = "cloudflared.exe" if platform.system() == "Windows" else "cloudflared"
    target = bin_dir / fname
    if target.exists() and target.stat().st_size > 1_000_000:
        if platform.system() != "Windows":
            target.chmod(target.stat().st_mode | stat.S_IEXEC)
        return target

    if platform.system() != "Linux":
        raise RuntimeError(
            "cloudflared not found in PATH. Install cloudflared or use localhost directly."
        )

    # Check persistent Google Drive cache first so we don't re-download every Colab session
    cached_bin = (drive_cache_dir / fname) if drive_cache_dir is not None else None
    if cached_bin is not None and cached_bin.is_file() and cached_bin.stat().st_size > 1_000_000:
        shutil.copyfile(cached_bin, target)
    else:
        part = target.with_suffix(".part")
        urllib.request.urlretrieve(CLOUDFLARED_LINUX_URL, part)
        part.replace(target)
        if cached_bin is not None:
            cached_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, cached_bin)

    target.chmod(target.stat().st_mode | stat.S_IEXEC)
    return target


def stop_tunnel(proc):
    proc.terminate()
    if hasattr(proc, "wait"):
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@contextmanager
def local_server(app, preferred_port=8000):
    """Reserve the actual loopback socket before starting Uvicorn, including fallback."""
    import uvicorn

    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", preferred_port))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                access_log=False, timeout_graceful_shutdown=3)
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        try:
            thread.start()
            for _ in range(200):
                if server.started:
                    break
                if not thread.is_alive():
                    raise RuntimeError("Sunucu başlatılamadı.")
                time.sleep(0.05)
            else:
                raise RuntimeError("Sunucu başlatma süresi doldu.")
            yield port, thread
        finally:
            server.should_exit = True
            if thread.is_alive():
                thread.join()


def start_cloudflared_tunnel(
    port: int,
    bin_dir: Path,
    timeout_seconds: float = 60,
    drive_cache_dir: Optional[Path] = None,
) -> Tuple[subprocess.Popen, str]:
    """Start a quick Cloudflare Tunnel pointing to localhost:port and return (process, public_url)."""
    binary = ensure_cloudflared(bin_dir, drive_cache_dir=drive_cache_dir)
    proc = subprocess.Popen(
        [
            str(binary),
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--protocol",
            "http2",
            "--no-autoupdate",
        ],
        env={k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "STUDIO3D_TOKEN")},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    assert proc.stdout is not None
    result = queue.Queue()

    def drain():
        found = False
        try:
            for line in iter(proc.stdout.readline, ""):
                if not found and (match := pattern.search(line)):
                    result.put(match.group(0))
                    found = True
        finally:
            if not found:
                result.put(None)

    try:
        threading.Thread(target=drain, daemon=True).start()
        try:
            url = result.get(timeout=timeout_seconds)
        except queue.Empty as exc:
            raise RuntimeError("Timed out waiting for trycloudflare.com URL.") from exc
        if not url:
            raise RuntimeError("Cloudflared exited before publishing a URL.")
        return proc, url
    except BaseException:
        stop_tunnel(proc)
        raise


def open_colab_proxy_window(port: int, path: str = "/") -> bool:
    """Expose port via Colab's built-in authenticated proxy if running inside Google Colab."""
    try:
        from google.colab import output  # type: ignore

        output.serve_kernel_port_as_window(port, path=path)
        return True
    except Exception:
        return False


def open_colab_proxy_iframe(port: int, path: str = "/", height: int = 860) -> bool:
    """Embed the Web Studio directly inside the Colab cell output (same tab — never suspends on mobile)."""
    try:
        from google.colab import output  # type: ignore

        output.serve_kernel_port_as_iframe(port, path=path, height=height)
        return True
    except Exception:
        return False
