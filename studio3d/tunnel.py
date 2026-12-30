"""Colab and local tunnel helpers (cloudflared public URL + Colab native port proxy)."""

from __future__ import annotations

import os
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


def ensure_cloudflared(bin_dir: Path) -> Path:
    """Return path to cloudflared binary, downloading on Linux/Colab if missing."""
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ("cloudflared.exe" if platform.system() == "Windows" else "cloudflared")
    if target.exists():
        return target
    if platform.system() != "Linux":
        raise RuntimeError(
            "cloudflared not found in PATH. Install cloudflared or use localhost directly."
        )
    urllib.request.urlretrieve(CLOUDFLARED_LINUX_URL, target)
    target.chmod(target.stat().st_mode | stat.S_IEXEC)
    return target


def start_cloudflared_tunnel(
    port: int, bin_dir: Path, timeout_lines: int = 120
) -> Tuple[subprocess.Popen, str]:
    """Start a quick Cloudflare Tunnel pointing to localhost:port and return (process, public_url)."""
    binary = ensure_cloudflared(bin_dir)
    proc = subprocess.Popen(
        [str(binary), "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    assert proc.stdout is not None
    for _ in range(timeout_lines):
        line = proc.stdout.readline()
        if not line:
            break
        match = pattern.search(line)
        if match:
            return proc, match.group(0)
    proc.terminate()
    raise RuntimeError("Timed out waiting for trycloudflare.com URL.")


def open_colab_proxy_window(port: int) -> bool:
    """Expose port via Colab's built-in authenticated proxy if running inside Google Colab."""
    try:
        from google.colab import output  # type: ignore

        output.serve_kernel_port_as_window(port, path="/")
        return True
    except Exception:
        return False
