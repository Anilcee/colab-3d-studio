"""Configuration, paths, profiles, and pinned model constants for Colab 3D Studio."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

# Target (triangles, texture_size) per game-ready asset profile
PROFILES: Dict[str, Tuple[int, int]] = {
    "Boss": (20_000, 2048),
    "Kahraman": (16_000, 2048),
    "Elit": (9_000, 1024),
    "Kule": (8_000, 1024),
    "Dusman": (5_000, 1024),
    "Dekor": (1_500, 512),
}

# Quality presets: (resolution, max_num_tokens)
QUALITY_PRESETS: Dict[str, Tuple[int, int]] = {
    "balanced": (1024, 49_152),
    "high": (1536, 65_536),
    "low_vram": (1024, 16_384),
}

DEFAULT_MV_ANGLES: Dict[str, int] = {
    "front": 0,
    "right": 90,
    "back": 180,
    "left": 270,
}

# Pinned open-source model revisions (commercial-friendly defaults)
PINNED_MODELS = {
    "pixal3d": {
        "repo": "TencentARC/Pixal3D",
        "code_repo": "https://github.com/TencentARC/Pixal3D",
        "code_commit": "f7cf38429b0bd264f1995f0f8743a88b1c728b94",
        "license": "MIT",
    },
    "trellis2": {
        "repo": "microsoft/TRELLIS.2-4B",
        "code_repo": "https://github.com/microsoft/TRELLIS.2",
        "license": "MIT",
    },
    "birefnet": {
        "repo": "ZhengPeng7/BiRefNet",
        "license": "MIT",
    },
    "skintokens": {
        "code_repo": "https://github.com/VAST-AI-Research/SkinTokens",
        "code_commit": "273b691d35989d71cd17ff2895fdc735097b92d1",
        "license": "Check upstream repo",
    },
    "make_it_animatable": {
        "code_commit": "d60cc7e01ff8da46448e458dbf450e8967b34e77",
        "code_repo": "https://github.com/jasongzy/Make-It-Animatable",
        "license": "MIT",
    },
}


@dataclass
class StudioPaths:
    """Resolved workspace and cache paths (works on Google Colab Drive or local PC)."""

    root: Path
    local_scratch: Path
    demo_mode: bool = False
    hf_token: str | None = field(default=None, repr=False)

    inputs: Path = field(init=False)
    outputs: Path = field(init=False)
    models: Path = field(init=False)
    cache: Path = field(init=False)
    snapshots: Path = field(init=False)
    wheels: Path = field(init=False)
    jobs_cache: Path = field(init=False)
    venvs: Path = field(init=False)
    envs_root: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if Path("/content/drive/MyDrive").exists() or "COLAB_RELEASE_TAG" in os.environ:
            self.local_scratch = Path("/content/studio3d_runtime")
        else:
            self.local_scratch = Path(self.local_scratch)
        self.inputs = self.root / "inputs"
        self.outputs = self.root / "outputs"
        self.models = self.root / "models"
        self.cache = self.root / "cache"
        self.snapshots = self.root / "snapshots"
        self.wheels = self.cache / "wheels"
        self.jobs_cache = self.local_scratch / "jobs_cache"
        self.venvs = self.local_scratch / "venvs"
        self.envs_root = self.local_scratch / "envs"

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.inputs,
            self.outputs,
            self.models,
            self.cache,
            self.snapshots,
            self.wheels,
            self.local_scratch,
            self.jobs_cache,
            self.venvs,
            self.envs_root,
        ):
            d.mkdir(parents=True, exist_ok=True)


def detect_paths(
    workspace_dir: str | Path | None = None,
    drive_folder: str = "Colab3DStudio",
    demo_mode: bool = False,
) -> StudioPaths:
    """Resolve storage paths automatically for Colab Drive or local machine."""
    drive = Path("/content/drive/MyDrive")
    if workspace_dir:
        root = Path(workspace_dir).resolve()
    elif drive.exists():
        root = drive / drive_folder
    else:
        root = Path(os.environ.get("STUDIO3D_HOME", Path.cwd() / ".studio3d_workspace")).resolve()
    paths = StudioPaths(root=root, local_scratch=root / ".scratch", demo_mode=demo_mode)
    paths.ensure_dirs()
    return paths


def safe_name(name: str, default: str = "asset") -> str:
    """Sanitize an asset name into a safe filesystem slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_")
    return cleaned[:48] or default
