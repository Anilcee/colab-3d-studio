---
name: colab-3d-studio
description: Generate textured 3D GLB models from single or multi-view A-pose images, run OpenCV silhouette QA, auto-rig characters with Make-It-Animatable or SkinTokens, and download game-ready GLB assets from a remote Colab 3D Studio server into the local project.
---

# Colab 3D Studio Skill

Use this skill whenever the user wants to generate, inspect, auto-rig, or download 3D `.glb` assets using their running **Colab 3D Studio** server (either via a `https://*.trycloudflare.com` Colab tunnel URL or local `http://127.0.0.1:8000` demo server).

## Prerequisites

1. The user has started `notebooks/Colab_3D_Studio.ipynb` in Google Colab (or `python -m studio3d.server --demo` locally) and provided the base URL.
2. Set the server URL via `--url <URL>` or environment variable `STUDIO3D_URL`.

## Commands

All operations go through `python -m skills.studio3d.cli`:

### 1. Check server & GPU status
```bash
python -m skills.studio3d.cli --url "$STUDIO3D_URL" status
```

### 2. Pre-flight OpenCV Multi-View Alignment Check
Before spending GPU minutes, verify A-pose front/right/back images align cleanly:
```bash
python -m skills.studio3d.cli --url "$STUDIO3D_URL" preflight \
  --front front.png --right right.png --back back.png \
  --save-preview preflight_check.png
```
Inspect `preflight_check.png` and warnings before generating.

### 3. Generate 3D Model (+ Optional Auto-Rig) and Download GLB
```bash
python -m skills.studio3d.cli --url "$STUDIO3D_URL" generate \
  --name mezarci \
  --engine pixal3d_mv \
  --profile Boss \
  --front front.png --right right.png --back back.png \
  --rig make_it_animatable \
  --out ./assets/models/mezarci.glb
```

### 4. Auto-Rig an Existing Asset from Gallery
```bash
python -m skills.studio3d.cli --url "$STUDIO3D_URL" rig \
  --asset-id <asset_id> \
  --rig-engine skintokens \
  --out ./assets/models/mezarci_rigged.glb
```

## Quality Checklist (OpenCV Auto-QA)
- Always inspect the returned `qa.score_100` (mean silhouette IoU) and `qa.warnings`.
- If `qa.score_100 < 72` or feet appear merged at `Y=5%`, inform the user and suggest trying a new `--seed` or fixing the input A-pose images before rigging.
