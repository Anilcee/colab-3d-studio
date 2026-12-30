"""Tests for GLB inspection, rigged GLB generation, and game-ready mesh normalization."""

from pathlib import Path

import numpy as np
import trimesh

from studio3d.mesh_ops import build_demo_humanoid_glb, inspect_glb, normalize_mesh_for_game


def test_demo_static_and_rigged_glb(tmp_path: Path):
    static_glb = tmp_path / "static.glb"
    s_info = build_demo_humanoid_glb(static_glb, rigged=False)
    assert s_info["triangles"] > 100
    assert s_info["rigged"] is False

    rigged_glb = tmp_path / "rigged.glb"
    r_info = build_demo_humanoid_glb(rigged_glb, rigged=True)
    assert r_info["triangles"] > 100
    assert r_info["rigged"] is True
    assert r_info["joints"] == 11


def test_normalize_mesh_pivot_and_islands():
    main_box = trimesh.creation.box(extents=[1.0, 4.0, 1.0])
    main_box.apply_translation([5.0, 10.0, -3.0])
    tiny_speck = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
    tiny_speck.apply_translation([20.0, 20.0, 20.0])
    # Subdivide main box so tiny speck (12 faces) is <0.5% of faces
    main_box = main_box.subdivide().subdivide().subdivide().subdivide()
    combined = trimesh.util.concatenate([main_box, tiny_speck])

    norm, stats = normalize_mesh_for_game(combined, target_height=1.80, remove_floating_islands=True)
    assert stats["removed_islands"] == 1
    b = norm.bounds
    assert abs(b[0][1]) < 1e-4  # Bottom rests on Y=0
    assert abs((b[1][1] - b[0][1]) - 1.80) < 1e-3
    assert abs((b[0][0] + b[1][0]) * 0.5) < 1e-3
    assert abs((b[0][2] + b[1][2]) * 0.5) < 1e-3
