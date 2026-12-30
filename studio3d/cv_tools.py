"""OpenCV Pre-Flight Multi-View Auto-Alignment & Post-Generation Visual QA.

Inspired by the OpenCV visual ruler methodology:
1. Pre-flight: Extracts foreground silhouettes (alpha or uniform-background segmentation),
   aligns vertical head-to-foot bounding boxes across front/right/back/left views to the
   exact same Y-baseline & scale, and renders an alignment diagnostic strip.
2. Post-gen QA: Compares canonical orthographic renders of the generated 3D GLB against
   reference input views, computing silhouette IoU, pixel diff heatmaps, zoomed defect
   crops, and Y-axis cross-section component checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from studio3d.review import render_canonical_views, slice_y_section


def extract_foreground_mask(image: Image.Image) -> np.ndarray:
    """Extract clean binary uint8 mask (0 or 255) from RGBA alpha or solid-backdrop RGB."""
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]

    # If image already has meaningful transparency, use alpha channel directly
    if int(alpha.min()) < 240 and int(alpha.max()) > 30:
        mask = (alpha > 20).astype(np.uint8) * 255
    else:
        # Estimate backdrop color from the 4 corners (works great for white/gray/studio sheets)
        rgb = arr[:, :, :3].astype(np.float32)
        h, w = rgb.shape[:2]
        pad = max(4, min(h, w) // 40)
        corners = np.concatenate(
            [
                rgb[:pad, :pad].reshape(-1, 3),
                rgb[:pad, -pad:].reshape(-1, 3),
                rgb[-pad:, :pad].reshape(-1, 3),
                rgb[-pad:, -pad:].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
        # Adaptive threshold based on corner noise
        corner_noise = float(np.percentile(np.linalg.norm(corners - bg[None, :], axis=1), 95))
        thresh = max(18.0, corner_noise * 2.5 + 10.0)
        mask = (dist > thresh).astype(np.uint8) * 255

    # Morphological cleanup: close small holes, remove isolated specks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Keep only significant connected components (>= 0.5% of largest component)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        clean = np.zeros_like(mask)
        for lbl_idx in range(1, num_labels):
            if stats[lbl_idx, cv2.CC_STAT_AREA] >= max(16, int(max_area * 0.005)):
                clean[labels == lbl_idx] = 255
        mask = clean
    return mask


def mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) bounding box of non-zero pixels, or None."""
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


@dataclass
class AlignResult:
    aligned_images: Dict[str, Image.Image]
    diagnostic_sheet: Image.Image
    report: Dict[str, Any]


def align_multiview_images(
    images: Dict[str, Image.Image],
    canvas_size: int = 1024,
    fill_ratio: float = 0.84,
) -> AlignResult:
    """Auto-align multi-view character images so head-top and foot-bottom match across all angles.

    Fixes subtle scale/vertical drift common in AI-generated turnaround sheets before
    feeding them into pixel-aligned multi-view generators like Pixal3D MV.
    """
    if not images:
        raise ValueError("No images provided for alignment.")

    per_view_before: Dict[str, Dict[str, Any]] = {}
    masks: Dict[str, np.ndarray] = {}
    bboxes: Dict[str, Tuple[int, int, int, int]] = {}
    rgba_sources: Dict[str, Image.Image] = {}

    per_view_after = {}
    for key, img in images.items():
        rgba = ImageOps.exif_transpose(img).convert("RGBA")
        rgba_sources[key] = rgba
        m = extract_foreground_mask(rgba)
        bb = mask_bbox(m)
        if bb is None:
            raise ValueError(f"View '{key}' has no detectable foreground object.")
        masks[key] = m
        bboxes[key] = bb
        x1, y1, x2, y2 = bb
        h_ratio = (y2 - y1) / float(rgba.height)
        w_ratio = (x2 - x1) / float(rgba.width)
        per_view_before[key] = {
            "orig_size": [rgba.width, rgba.height],
            "bbox": [x1, y1, x2, y2],
            "height_ratio": round(h_ratio, 4),
            "width_ratio": round(w_ratio, 4),
            "bottom_y_ratio": round(y2 / float(rgba.height), 4),
        }

    # Compute drift before alignment
    heights = [v["height_ratio"] for v in per_view_before.values()]
    bottoms = [v["bottom_y_ratio"] for v in per_view_before.values()]
    height_drift = round(max(heights) - min(heights), 4) if len(heights) > 1 else 0.0
    baseline_drift = round(max(bottoms) - min(bottoms), 4) if len(bottoms) > 1 else 0.0

    # Target vertical placement: every view's object spans exactly `target_h` pixels,
    # centered horizontally, with identical top_y and bottom_y.
    target_h = int(round(canvas_size * fill_ratio))
    margin_y = (canvas_size - target_h) // 2
    target_bottom_y = margin_y + target_h

    aligned: Dict[str, Image.Image] = {}
    warnings: List[str] = []

    if height_drift > 0.05:
        warnings.append(
            f"Açılar arasında %{height_drift*100:.1f} boy farkı vardı; OpenCV ile otomatik eşitlendi."
        )
    if baseline_drift > 0.04:
        warnings.append(
            f"Ayak tabanı hizasında %{baseline_drift*100:.1f} kayma vardı; ortak çizgiye kilitlendi."
        )

    for key, rgba in rgba_sources.items():
        x1, y1, x2, y2 = bboxes[key]
        obj_w = max(1, x2 - x1)
        obj_h = max(1, y2 - y1)

        # Preserve original transparency if present, else apply soft background cutout only when needed
        has_alpha = int(np.asarray(rgba.getchannel("A")).min()) < 240
        crop = rgba.crop((x1, y1, x2, y2))

        scale = target_h / float(obj_h)
        new_w = max(1, int(round(obj_w * scale)))
        new_h = target_h

        # Guard against ultra-wide objects overflowing horizontally
        max_w = int(round(canvas_size * 0.92))
        if new_w > max_w:
            shrink = max_w / float(new_w)
            new_w = max_w
            new_h = max(1, int(round(new_h * shrink)))
            warnings.append(f"View '{key}' was very wide; scaled down slightly to keep horizontal margins.")

        resized = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
        bg = (0, 0, 0, 0) if has_alpha else (255, 255, 255, 255)
        canvas = Image.new("RGBA", (canvas_size, canvas_size), bg)
        paste_x = (canvas_size - new_w) // 2
        paste_y = target_bottom_y - new_h
        canvas.paste(resized, (paste_x, paste_y))
        measured = mask_bbox(extract_foreground_mask(canvas))
        if measured is None:
            raise ValueError(f"No foreground after alignment for {key}")
        _, top, _, bottom = measured
        per_view_after[key] = {
            "height_ratio": round((bottom - top) / canvas_size, 4),
            "bottom_y_ratio": round(bottom / canvas_size, 4),
        }
        aligned[key] = canvas

    # Build 2-row OpenCV diagnostic sheet: Row 1 = BEFORE (raw + red bbox), Row 2 = AFTER (aligned + green rulers)
    tile = 320
    header_h = 26
    footer_h = 34
    sheet = Image.new("RGB", (tile * len(aligned), header_h + tile * 2 + footer_h), "#182230")
    draw = ImageDraw.Draw(sheet)
    ruler_levels = [0.08, 0.25, 0.45, 0.65, 0.85, 0.92]
    for i, (key, im) in enumerate(aligned.items()):
        x0 = i * tile
        b_info = per_view_before[key]
        orig_rgba = rgba_sources[key]
        ox1, oy1, ox2, oy2 = bboxes[key]
        ow, oh = orig_rgba.size

        # Row 1: Raw input with original red bounding box
        raw_bg = Image.new("RGB", (tile, tile), "#1e293b")
        raw_thumb = orig_rgba.resize((tile, tile), Image.Resampling.LANCZOS)
        raw_bg.paste(raw_thumb, (0, 0), raw_thumb)
        sheet.paste(raw_bg, (x0, header_h))
        rx1 = int(round(ox1 / ow * tile))
        ry1 = int(round(oy1 / oh * tile))
        rx2 = int(round(ox2 / ow * tile))
        ry2 = int(round(oy2 / oh * tile))
        draw.rectangle((x0 + rx1, header_h + ry1, x0 + rx2, header_h + ry2), outline="#f87171", width=2)
        draw.text((x0 + 8, 6), f"{key.upper()}  ONCE (h:{b_info['height_ratio']*100:.1f}%)", fill="#fca5a5")

        # Row 2: OpenCV aligned output with green top/bottom ruler + blue center axis
        y_row2 = header_h + tile
        thumb = im.resize((tile, tile), Image.Resampling.LANCZOS)
        bg_tile = Image.new("RGB", (tile, tile), "#233042")
        bg_tile.paste(thumb, (0, 0), thumb)
        sheet.paste(bg_tile, (x0, y_row2))
        for frac in ruler_levels:
            yy = y_row2 + int(round(frac * tile))
            color = "#34d399" if frac in (0.08, 0.92) else "#64748b"
            draw.line((x0, yy, x0 + tile - 1, yy), fill=color, width=2 if frac in (0.08, 0.92) else 1)
        draw.line((x0 + tile // 2, y_row2, x0 + tile // 2, y_row2 + tile - 1), fill="#38bdf8", width=1)
        draw.text(
            (x0 + 8, y_row2 + tile + 10),
            f"{key.upper()}  SONRA -> {per_view_after[key]['height_ratio']*100:.1f}%",
            fill="#6ee7b7",
        )

    def drift(metric):
        values = [v[metric] for v in per_view_after.values()]
        return round(max(values) - min(values), 4)

    report = {
        "per_view_after": per_view_after,
        "height_drift_after": drift("height_ratio"),
        "baseline_drift_after": drift("bottom_y_ratio"),
        "views": list(aligned.keys()),
        "canvas_size": canvas_size,
        "height_drift_before": height_drift,
        "baseline_drift_before": baseline_drift,
        "per_view_before": per_view_before,
        "warnings": warnings,
    }
    return AlignResult(aligned_images=aligned, diagnostic_sheet=sheet, report=report)


def _normalize_mask_to_box(mask: np.ndarray, size: int = 256, fill: float = 0.84) -> np.ndarray:
    """Normalize a binary mask so its bounding box sits in a canonical centered square for fair IoU."""
    bb = mask_bbox(mask)
    canvas = np.zeros((size, size), dtype=np.uint8)
    if bb is None:
        return canvas
    x1, y1, x2, y2 = bb
    crop = mask[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    scale = (size * fill) / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    px = (size - nw) // 2
    py = (size - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    return canvas


def run_post_gen_qa(
    vertices: np.ndarray,
    faces: np.ndarray,
    reference_images: Dict[str, Image.Image],
    output_dir: Path,
    visual: object = None,
    size: int = 288,
    mv_angles: Dict[str, int] | None = None,
) -> Dict[str, Any]:
    """Compare generated 3D mesh renders against reference views using OpenCV IoU & Diff Heatmap."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    angle_map = {"front": (0.0, 0.0), "right": (90.0, 0.0), "back": (180.0, 0.0), "left": (270.0, 0.0)}
    angle_map.update({k: (float(v), 0.0) for k, v in (mv_angles or {}).items()})
    active_angles = {k: angle_map[k] for k in reference_images if k in angle_map}
    if not active_angles:
        active_angles = {"front": (0.0, 0.0)}

    rendered = render_canonical_views(vertices, faces, angles=active_angles, size=size, visual=visual)

    per_view_scores: Dict[str, Any] = {}
    tiles: List[Image.Image] = []

    for key, ref_img in reference_images.items():
        if key not in rendered:
            continue
        ref_mask_raw = extract_foreground_mask(ref_img)
        gen_mask_raw = rendered[key]["mask"]

        ref_m = _normalize_mask_to_box(ref_mask_raw, size=size)
        gen_m = _normalize_mask_to_box(gen_mask_raw, size=size)

        inter = np.logical_and(ref_m > 0, gen_m > 0).sum()
        union = np.logical_or(ref_m > 0, gen_m > 0).sum()
        iou = float(inter) / float(union) if union > 0 else 0.0

        # Build intuitive color-coded diff heatmap:
        # Green = matched silhouette, Red = extra/overflow in 3D mesh, Blue = missing from 3D mesh
        heat = np.full((size, size, 3), (22, 33, 45), dtype=np.uint8)
        matched = (ref_m > 0) & (gen_m > 0)
        overflow = (gen_m > 0) & (ref_m == 0)
        missing = (ref_m > 0) & (gen_m == 0)
        heat[matched] = (46, 204, 113)    # Green
        heat[overflow] = (239, 68, 68)    # Red
        heat[missing] = (59, 130, 246)    # Blue

        # Distance transform contour highlight for high-error regions
        diff_bin = (overflow | missing).astype(np.uint8) * 255
        contours, _ = cv2.findContours(diff_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        worst_defect_area = 0
        worst_box = None
        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if area > worst_defect_area:
                worst_defect_area = area
                worst_box = cv2.boundingRect(cnt)

        if worst_box is not None and worst_defect_area > 40:
            bx, by, bw, bh = worst_box
            cv2.rectangle(heat, (bx, by), (bx + bw, by + bh), (250, 204, 21), 2)

        tile_img = Image.fromarray(heat)
        draw = ImageDraw.Draw(tile_img)
        draw.text((8, 6), f"{key.upper()}  IoU: {iou*100:.1f}%", fill="#f8fafc")
        draw.text((8, size - 18), "G:Match  R:Extra  B:Missing", fill="#cbd5e1")
        tiles.append(tile_img)

        per_view_scores[key] = {
            "iou": round(iou, 4),
            "overflow_ratio": round(float(overflow.sum()) / float(max(1, union)), 4),
            "missing_ratio": round(float(missing.sum()) / float(max(1, union)), 4),
            "worst_defect_px": worst_defect_area,
        }

    # Save combined OpenCV diff heatmap sheet
    heatmap_path = output_dir / "qa_heatmap.png"
    if tiles:
        combined = Image.new("RGB", (size * len(tiles), size), "#16212d")
        for idx, t in enumerate(tiles):
            combined.paste(t, (idx * size, 0))
        combined.save(heatmap_path)

    # Check Y-axis horizontal sections for foot separation / floating artifacts
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    extent = np.ptp(v, axis=0)
    v_norm = (v - (v.max(0) + v.min(0)) / 2.0) / max(float(extent.max()), 1e-6)
    section_components: Dict[str, int] = {}
    for frac in (0.05, 0.18, 0.35):
        segs = slice_y_section(v_norm, f, frac)
        section_img = np.zeros((160, 160), dtype=np.uint8)
        for line in segs * 120.0 + 80.0:
            p1 = (int(np.clip(line[0, 0], 0, 159)), int(np.clip(line[0, 1], 0, 159)))
            p2 = (int(np.clip(line[1, 0], 0, 159)), int(np.clip(line[1, 1], 0, 159)))
            cv2.line(section_img, p1, p2, 255, 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(section_img, cv2.MORPH_CLOSE, kernel)
        n_comp, _ = cv2.connectedComponents(closed)
        section_components[f"y_{int(frac*100)}"] = max(0, int(n_comp) - 1)

    mean_iou = (
        round(sum(s["iou"] for s in per_view_scores.values()) / len(per_view_scores), 4)
        if per_view_scores
        else 0.0
    )
    qa_warnings: List[str] = []
    if mean_iou < 0.72:
        qa_warnings.append(
            f"Silüet uyumu düşük (%{mean_iou*100:.1f}). Farklı tohum (seed) dene veya kamera açılarını kontrol et."
        )
    if section_components.get("y_5", 0) == 1:
        qa_warnings.append(
            "Ayak seviyesinde (Y %5 kesitinde) bacaklar tek parça görünüyor; rig öncesi alt bacakları kontrol et."
        )

    return {
        "angles": {k: v[0] for k, v in active_angles.items()},
        "mean_iou": mean_iou,
        "score_100": round(mean_iou * 100.0, 1),
        "per_view": per_view_scores,
        "section_components": section_components,
        "heatmap_file": heatmap_path.name if tiles else None,
        "warnings": qa_warnings,
    }
