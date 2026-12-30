"""CPU-only orthographic Z-buffer renderer & Y-axis cross-section reviewer.

Adapted and extended from V4 review.py so it requires no OpenGL/GPU context
and also exports clean orthographic silhouettes/color views for OpenCV Auto-QA.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


def slice_y_section(vertices: np.ndarray, faces: np.ndarray, fraction: float) -> np.ndarray:
    """Intersect mesh triangles with horizontal plane at `fraction` of Y height."""
    y = vertices[:, 1]
    span = float(np.ptp(y))
    if span <= 1e-8:
        return np.empty((0, 2, 2), dtype=np.float32)
    h = float(y.min()) + fraction * span
    side = y[faces] > h
    crossing = side.any(1) & ~side.all(1)
    tri = vertices[faces[crossing]]
    if not len(tri):
        return np.empty((0, 2, 2), dtype=np.float32)
    nxt = np.roll(tri, 1, axis=1)
    mask = (tri[:, :, 1] > h) != (nxt[:, :, 1] > h)
    a, b = tri[mask], nxt[mask]
    denom = np.where(np.abs(b[:, 1:2] - a[:, 1:2]) < 1e-10, 1e-10, b[:, 1:2] - a[:, 1:2])
    p = a + (b - a) * ((h - a[:, 1:2]) / denom)
    return p[:, [0, 2]].reshape(-1, 2, 2)


def raster_orthographic(
    xy: np.ndarray,
    depth: np.ndarray,
    faces: np.ndarray,
    light: np.ndarray,
    size: int,
    texcoords: Optional[np.ndarray] = None,
    texture: Optional[np.ndarray] = None,
    bg_color: Tuple[int, int, int] = (29, 42, 55),
) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Orthographic Z-buffer rasterizer returning (shaded_rgb, textured_rgb, alpha_mask)."""
    zbuf = np.full(size * size, -np.inf, dtype=np.float64)
    gray = np.full((size * size, 3), bg_color, dtype=np.uint8)
    rgb = gray.copy()
    mask_buf = np.zeros(size * size, dtype=np.uint8)

    points = xy[faces]
    lo = np.ceil(points.min(1)).astype(int).clip(0, size - 1)
    hi = np.floor(points.max(1)).astype(int).clip(0, size - 1)
    span = (hi - lo + 1).clip(0)
    budget = np.cumsum(span[:, 0] * span[:, 1])

    start = 0
    while start < len(faces):
        end = int(np.searchsorted(budget, budget[start] + 150_000, side="right"))
        if end <= start:
            end = start + 1
        counts = span[start:end].prod(1)
        idx = np.repeat(np.arange(start, end), counts)
        start = end
        if not len(idx):
            continue
        pos = np.arange(len(idx)) - np.repeat(np.cumsum(counts) - counts, counts)
        y, x = np.divmod(pos, span[idx, 0])
        x += lo[idx, 0]
        y += lo[idx, 1]
        a, b, c = points[idx].transpose(1, 2, 0)
        dx, dy = b - a
        ex, ey = c - a
        det = dx * ey - ex * dy
        valid = np.abs(det) > 1e-10
        det = np.where(valid, det, 1.0)
        u = ((x - a[0]) * ey - (y - a[1]) * ex) / det
        v = ((y - a[1]) * dx - (x - a[0]) * dy) / det
        valid &= (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0000001)
        idx = idx[valid]
        pixels = (x + y * size)[valid]
        weights = np.column_stack((1.0 - u[valid] - v[valid], u[valid], v[valid]))
        z = (depth[faces[idx]] * weights).sum(1)
        np.maximum.at(zbuf, pixels, z)
        front = z >= zbuf[pixels]
        ids = idx[front]
        px = pixels[front]
        gray[px] = light[ids, None]
        mask_buf[px] = 255
        if texture is not None and texcoords is not None:
            uv = (texcoords[faces[ids]] * weights[front, :, None]).sum(1)
            th, tw = texture.shape[:2]
            rgb[px] = texture[
                ((1.0 - uv[:, 1]) * th).astype(int).clip(0, th - 1),
                (uv[:, 0] * tw).astype(int).clip(0, tw - 1),
                :3,
            ]
    return (
        Image.fromarray(gray.reshape(size, size, 3)),
        Image.fromarray(rgb.reshape(size, size, 3)),
        mask_buf.reshape(size, size),
    )


def render_canonical_views(
    vertices: np.ndarray,
    faces: np.ndarray,
    angles: Dict[str, Tuple[float, float]] | None = None,
    size: int = 288,
    visual: object = None,
) -> Dict[str, Dict[str, object]]:
    """Render canonical orthographic views (shaded, color, silhouette mask) for OpenCV QA."""
    if angles is None:
        angles = {
            "front": (0.0, 0.0),
            "right": (90.0, 0.0),
            "back": (180.0, 0.0),
            "left": (270.0, 0.0),
        }

    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    extent = np.ptp(v, axis=0)
    if extent.max() <= 0:
        raise ValueError("Degenerate mesh with zero extent.")
    v_norm = (v - (v.max(0) + v.min(0)) / 2.0) / extent.max()

    base = getattr(getattr(visual, "material", None), "baseColorTexture", None)
    texture = None if base is None else np.asarray(base.convert("RGB"))
    texcoords = None if texture is None else np.asarray(getattr(visual, "uv", None))
    if texcoords is not None and texcoords.ndim != 2:
        texcoords = None

    results: Dict[str, Dict[str, object]] = {}
    for name, (az, el) in angles.items():
        a, b = np.radians([az, el])
        c, s = np.cos(a), np.sin(a)
        h, u = np.cos(b), np.sin(b)
        rot = np.array([[c, -s * u, s * h], [0, h, u], [-s, -c * u, c * h]], dtype=np.float32)
        xyz = v_norm @ rot
        t = xyz[f]
        norm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        norm *= np.where(norm[:, 2:3] < 0, -1.0, 1.0)
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keep_dims=True) if False else np.linalg.norm(norm, axis=1, keepdims=True), 1e-10)
        light = np.clip(118 + 118 * (norm @ np.array([-0.38, 0.64, 0.66], dtype=np.float32)), 45, 245).astype(np.uint8)
        span_xy = np.ptp(xyz[:, :2], axis=0).max().clip(1e-8)
        scale = (size - 34) / span_xy
        uv = (xyz[:, :2] - (xyz[:, :2].max(0) + xyz[:, :2].min(0)) / 2.0) * [scale, -scale] + size / 2.0
        shaded, color, mask = raster_orthographic(uv, xyz[:, 2], f, light, size, texcoords, texture)
        results[name] = {"shaded": shaded, "color": color, "mask": mask}
    return results


def generate_review_sheet(
    vertices: np.ndarray,
    faces: np.ndarray,
    path: Path,
    flip: bool = False,
    visual: object = None,
    size: int = 288,
) -> Dict[str, object]:
    """Render 12-angle orthographic review sheet + 4 horizontal Y cross-sections."""
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    if not len(f) or f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid mesh geometry.")
    extent = np.ptp(v, axis=0)
    if extent.max() <= 0:
        raise ValueError("Mesh collapsed to a single point.")
    v = (v - (v.max(0) + v.min(0)) / 2.0) / extent.max()
    if flip:
        v[:, [0, 2]] *= -1.0

    sheet = Image.new("RGB", (4 * size, 4 * size), "#16212d")
    colors = Image.new("RGB", (4 * size, 3 * size), "#16212d")
    base = getattr(getattr(visual, "material", None), "baseColorTexture", None)
    texture = None if base is None else np.asarray(base.convert("RGB"))
    texcoords = None if texture is None else np.asarray(getattr(visual, "uv", None))

    angles: List[Tuple[int, int]] = [
        (0, 0), (90, 0), (180, 0), (270, 0),
        (0, 90), (0, -90), (45, 25), (225, 25),
        (0, 62), (90, 62), (180, 62), (270, 62),
    ]
    for i, (az, el) in enumerate(angles):
        a, b = np.radians([az, el])
        c, s = np.cos(a), np.sin(a)
        h, u = np.cos(b), np.sin(b)
        xyz = v @ np.array([[c, -s * u, s * h], [0, h, u], [-s, -c * u, c * h]], dtype=np.float32)
        t = xyz[f]
        norm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        norm *= np.where(norm[:, 2:3] < 0, -1.0, 1.0)
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-10)
        light = np.clip(118 + 118 * (norm @ np.array([-0.38, 0.64, 0.66], dtype=np.float32)), 45, 245).astype(np.uint8)
        scale = (size - 34) / np.ptp(xyz[:, :2], axis=0).max().clip(1e-8)
        uv = (xyz[:, :2] - (xyz[:, :2].max(0) + xyz[:, :2].min(0)) / 2.0) * [scale, -scale] + size / 2.0
        shaded, color, _ = raster_orthographic(uv, xyz[:, 2], f, light, size, texcoords, texture)
        for tile, target in ((shaded, sheet), (color, colors)):
            ImageDraw.Draw(tile).text((8, 5), f"{az} / {el}", fill="#88edd9")
            target.paste(tile, (size * (i % 4), size * (i // 4)))

    if texture is not None:
        colors.save(path.with_name("color.png"))

    draw = ImageDraw.Draw(sheet)
    counts: List[int] = []
    for i, level in enumerate((0.03, 0.16, 0.30, 0.43)):
        seg = slice_y_section(v, f, level)
        counts.append(len(seg))
        for line in seg * (size * 0.875) + [size * i + size / 2.0, 3 * size + size / 2.0]:
            draw.line(line.flatten().tolist(), fill="#ffbd74", width=2)
        draw.text((size * i + 8, 3 * size + 5), f"Y {level:.0%}", fill="white")

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return {"extent": extent.tolist(), "section_segments": counts}
