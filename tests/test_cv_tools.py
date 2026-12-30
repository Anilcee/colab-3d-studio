"""Tests for OpenCV Pre-Flight Multi-View Alignment and Post-Gen Auto-QA."""

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from studio3d.cv_tools import align_multiview_images, extract_foreground_mask, mask_bbox, run_post_gen_qa
from studio3d.mesh_ops import build_demo_humanoid_glb, load_trimesh



def _make_synthetic_silhouette(height_px: int, y_offset: int, size: int = 512) -> Image.Image:
    im = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    cx = size // 2
    y1 = y_offset
    y2 = y_offset + height_px
    draw.rectangle((cx - 60, y1, cx + 60, y2), fill=(70, 50, 40))
    return im


def test_align_fixes_vertical_and_scale_drift():
    images = {
        "front": _make_synthetic_silhouette(height_px=360, y_offset=60),
        "right": _make_synthetic_silhouette(height_px=280, y_offset=180),
        "back": _make_synthetic_silhouette(height_px=340, y_offset=90),
    }
    res = align_multiview_images(images, canvas_size=512, fill_ratio=0.84)
    assert res.report["height_drift_before"] > 0.10
    assert res.report["warnings"]

    # After alignment, all views should have nearly identical foreground height & bottom Y
    heights = []
    bottoms = []
    for k, aligned_im in res.aligned_images.items():
        m = extract_foreground_mask(aligned_im)
        x1, y1, x2, y2 = mask_bbox(m)
        heights.append(y2 - y1)
        bottoms.append(y2)
    assert max(heights) - min(heights) <= 4
    assert max(bottoms) - min(bottoms) <= 4


def test_align_and_qa_multiview(tmp_path: Path):
    # Optional external fixture, with deterministic coverage on clean CI checkouts.
    source = os.getenv("STUDIO3D_TEST_VIEWS")
    images = {
        k: (Image.open(Path(source) / f"{k}.png").convert("RGBA") if source
            else _make_synthetic_silhouette(340 + i * 10, 50 + i * 5).convert("RGBA"))
        for i, k in enumerate(("front", "right", "back"))
    }
    aligned = align_multiview_images(images, canvas_size=512)
    assert aligned.diagnostic_sheet.size[0] == 320 * 3
    assert set(aligned.aligned_images.keys()) == {"front", "right", "back"}

    glb_path = tmp_path / "demo.glb"
    build_demo_humanoid_glb(glb_path, rigged=False)
    tm = load_trimesh(glb_path)
    qa = run_post_gen_qa(tm.vertices, tm.faces, aligned.aligned_images, tmp_path, size=192)
    assert 0.0 < qa["mean_iou"] <= 1.0
    assert (tmp_path / "qa_heatmap.png").is_file()
    assert "y_5" in qa["section_components"]
