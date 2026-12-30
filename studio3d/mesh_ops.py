"""Mesh validation, game-ready normalization (pivot Y=0, scale, island cleanup), and demo GLB builder."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh


def inspect_glb(path: Path, *, for_bake: bool = False, source_only: bool = False) -> Dict[str, Any]:
    """Validate binary glTF 2.0 header and return triangle, mesh, skin, and animation metadata."""
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(20)
        if len(header) < 20:
            raise ValueError("GLB file too short.")
        magic, version, length, json_len, chunk_type = struct.unpack("<4sIII4s", header)
        if magic != b"glTF" or version != 2 or length != path.stat().st_size or chunk_type != b"JSON":
            raise ValueError("Corrupt or unsupported GLB header.")
        data = json.loads(f.read(json_len).decode("utf-8"))

    triangles = 0
    has_weights = False
    for mesh in data.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "WEIGHTS_0" in attrs and "JOINTS_0" in attrs:
                has_weights = True
            if "indices" in prim:
                triangles += data["accessors"][prim["indices"]]["count"] // 3
            elif "POSITION" in attrs:
                triangles += data["accessors"][attrs["POSITION"]]["count"] // 3

    skins = data.get("skins", [])
    joints = len(skins[0].get("joints", [])) if skins else 0
    animations = [a.get("name", f"anim_{i}") for i, a in enumerate(data.get("animations", []))]

    if for_bake:
        for item in data.get("buffers", []) + data.get("images", []):
            if "uri" in item and not item["uri"].startswith("data:"):
                raise ValueError("Harici dosya bağlantısı içeren GLB desteklenmiyor.")
        if source_only:
            if not animations:
                raise ValueError("Animasyon klibi bulunamadı.")
            for clip in data["animations"]:
                if not clip.get("channels") or not clip.get("samplers"):
                    raise ValueError("Boş animasyon klibi.")
                for channel in clip["channels"]:
                    sampler = clip["samplers"][channel["sampler"]]
                    for key in ("input", "output"):
                        if data["accessors"][sampler[key]]["count"] < 1:
                            raise ValueError("Boş animasyon verisi.")
    if triangles <= 0 and not source_only:
        raise ValueError("GLB contains no triangles.")

    return {
        "triangles": int(triangles),
        "meshes": len(data.get("meshes", [])),
        "rigged": bool(skins and has_weights and joints > 0),
        "joints": int(joints),
        "animations": animations,
        "size_bytes": path.stat().st_size,
    }


def load_trimesh(path: Path) -> trimesh.Trimesh:
    """Load a GLB/OBJ/PLY as a single merged Trimesh."""
    loaded = trimesh.load(str(path), force="scene")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError("No mesh geometry found in scene.")
        if callable(getattr(loaded, "to_geometry", None)) and len(geoms) == len(loaded.geometry):
            return loaded.to_geometry()
        return trimesh.util.concatenate([g for g in loaded.dump() if isinstance(g, trimesh.Trimesh)])
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    raise ValueError(f"Unsupported mesh type: {type(loaded)}")


def _island_indices(faces, n_verts, min_island_ratio):
    """Return retained triangle indices, preserving original vertex/skin/UV indexing."""
    if not len(faces) or n_verts == 0:
        return None, 0

    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b, c in faces.tolist():
        union(a, b)
        union(b, c)

    comp_faces: Dict[int, List[int]] = {}
    for fi, a in enumerate(faces[:, 0].tolist()):
        comp_faces.setdefault(find(a), []).append(fi)

    if len(comp_faces) <= 1:
        return None, 0

    threshold = max(4, int(len(faces) * min_island_ratio))
    kept_face_indices: List[int] = []
    removed = 0
    for flist in comp_faces.values():
        if len(flist) >= threshold:
            kept_face_indices.extend(flist)
        else:
            removed += 1

    if not kept_face_indices or removed == 0:
        return None, 0

    return sorted(kept_face_indices), removed


def normalize_mesh_for_game(
    mesh: trimesh.Trimesh,
    target_height: float = 1.80,
    remove_floating_islands: bool = True,
    min_island_ratio: float = 0.005,
    flip_y_180: bool = False,
) -> Tuple[trimesh.Trimesh, Dict[str, Any]]:
    """Normalize mesh: remove tiny floating artifacts, scale to target_height, put pivot at bottom-center (Y=0)."""
    stats: Dict[str, Any] = {"removed_islands": 0}

    if remove_floating_islands:
        keep, removed = _island_indices(mesh.faces, len(mesh.vertices), min_island_ratio)
        if removed:
            mesh = mesh.submesh([keep], append=True)
        stats["removed_islands"] = removed

    bounds = mesh.bounds
    if bounds is None or not np.isfinite(bounds).all():
        raise ValueError("Invalid mesh bounds.")

    size = bounds[1] - bounds[0]
    height = float(size[1])
    if height <= 1e-6:
        raise ValueError("Mesh has zero height.")

    scale = target_height / height
    mesh.apply_scale(scale)

    if flip_y_180:
        mesh.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))

    # Recompute bounds after scale/flip and place bottom-center at (0, 0, 0)
    b = mesh.bounds
    cx = float((b[0][0] + b[1][0]) * 0.5)
    cz = float((b[0][2] + b[1][2]) * 0.5)
    min_y = float(b[0][1])
    mesh.apply_translation([-cx, -min_y, -cz])

    final_b = mesh.bounds
    stats["scale_applied"] = round(scale, 5)
    stats["final_dimensions"] = [round(float(x), 4) for x in (final_b[1] - final_b[0])]
    stats["pivot"] = [0.0, 0.0, 0.0]
    stats["triangles"] = int(len(mesh.faces))
    return mesh, stats


def _read_binary(source):
    with source.open("rb") as stream:
        _, _, _, length, _ = struct.unpack("<4sIII4s", stream.read(20))
        doc = json.loads(stream.read(length))
        size, kind = struct.unpack("<I4s", stream.read(8))
        binary = bytearray(stream.read(size))
    if kind != b"BIN\0" or len(binary) != size or len(doc["buffers"]) != 1:
        raise ValueError("Tek bir gömülü GLB tamponu gerekiyor.")
    return doc, binary


def _write_binary(target, doc, binary):
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    with target.open("wb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)


def optimize_glb(source: Path, target: Path) -> dict:
    """Edit GLB in place in memory so skins, animation channels and textures survive."""
    doc, binary = _read_binary(source)

    def accessor(index, width):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]])
        if "sparse" in acc or acc["type"] != ("SCALAR" if width == 1 else "VEC3"):
            raise ValueError("Desteklenmeyen GLB veri biçimi.")
        offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", width * dtype.itemsize)
        if stride < width * dtype.itemsize or acc["count"] <= 0:
            raise ValueError("Geçersiz GLB veri uzunluğu.")
        return np.ndarray((acc["count"], width), dtype, binary, offset, (stride, dtype.itemsize)).copy()

    def append_array(array, target_type, **metadata):
        data = array.tobytes()
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data), target=target_type))
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]) - 1, count=len(array), **metadata))
        binary.extend(data)
        doc["buffers"][0]["byteLength"] = len(binary)
        return len(doc["accessors"]) - 1

    materials = doc.setdefault("materials", [])
    removed = 0
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            if "material" not in prim:
                prim["material"] = len(materials)
                materials.append({})
            if prim.get("mode", 4) != 4:
                continue
            positions = accessor(prim["attributes"]["POSITION"], 3)
            indices = (accessor(prim["indices"], 1) if "indices" in prim else np.arange(len(positions)))
            faces = indices.reshape(-1, 3)
            # UV seams often duplicate vertices. Weld only for the connectivity test.
            _, welded = np.unique(positions, axis=0, return_inverse=True)
            keep, count = _island_indices(welded.reshape(-1)[faces], len(positions), 0.005)
            if count:
                removed += count
                indices = faces[keep].astype("<u4").ravel()
                prim["indices"] = append_array(indices, 34963, componentType=5125, type="SCALAR")
                # Three.js frames all POSITION values, including unreferenced vertices.
                # Keep skin, morph and UV indices stable without modifying shared accessors.
                unused = np.ones(len(positions), dtype=bool)
                unused[indices] = False
                positions[unused] = positions[indices[0]]
                prim["attributes"]["POSITION"] = append_array(
                    positions.astype("<f4"), 34962, componentType=5126, type="VEC3",
                    min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist())
    for material in materials:
        pbr = material.setdefault("pbrMetallicRoughness", {})
        pbr.update(metallicFactor=0.0, roughnessFactor=1.0)
        pbr.pop("metallicRoughnessTexture", None)
        for key in ("KHR_materials_clearcoat", "KHR_materials_specular", "KHR_materials_pbrSpecularGlossiness"):
            material.get("extensions", {}).pop(key, None)

    # Compute bounds from retained triangles in world space, before wrapping scene roots.
    if removed:
        _write_binary(target, doc, binary)
    geometry = load_trimesh(target if removed else source)
    low, high = geometry.bounds
    if not np.isfinite(geometry.bounds).all() or high[1] - low[1] <= 1e-6:
        raise ValueError("Geçersiz model yüksekliği.")
    scale = float(1.80 / (high[1] - low[1]))
    center = (low + high) / 2
    scene = doc["scenes"][doc.get("scene", 0)]
    doc["nodes"].append(dict(children=scene["nodes"], rotation=[0, 1, 0, 0], scale=[scale] * 3,
                             translation=[center[0] * scale, -low[1] * scale, center[2] * scale]))
    scene["nodes"] = [len(doc["nodes"]) - 1]
    _write_binary(target, doc, binary)
    return dict(removed_islands=removed, flip_y_180=True, matte=True, target_height=1.8, pivot=[0, 0, 0])


def build_demo_humanoid_glb(output_path: Path, rigged: bool = False) -> Dict[str, Any]:
    """Create a clean low-poly A-pose humanoid GLB (optionally with Mixamo-named skeleton) for local demo & tests."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build a stylized A-pose character out of primitives
    parts: List[Tuple[trimesh.Trimesh, Tuple[int, int, int, int], int]] = []

    def add_box(extents, pos, rot_z=0.0, color=(120, 95, 75, 255), bone_idx=0):
        m = trimesh.creation.box(extents=extents)
        if rot_z != 0.0:
            m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(rot_z), [0, 0, 1]))
        m.apply_translation(pos)
        parts.append((m, color, bone_idx))

    # Bone indices (Mixamo-compatible hierarchy):
    # 0: Hips, 1: Spine, 2: Head, 3: LeftArm, 4: LeftForeArm, 5: RightArm, 6: RightForeArm,
    # 7: LeftUpLeg, 8: LeftLeg, 9: RightUpLeg, 10: RightLeg
    add_box([0.34, 0.18, 0.22], [0.0, 0.92, 0.0], color=(88, 66, 52, 255), bone_idx=0)  # Hips / belt
    add_box([0.42, 0.44, 0.24], [0.0, 1.22, 0.0], color=(108, 78, 58, 255), bone_idx=1)  # Torso / coat
    add_box([0.24, 0.24, 0.24], [0.0, 1.58, 0.0], color=(38, 34, 46, 255), bone_idx=2)  # Head
    add_box([0.46, 0.05, 0.46], [0.0, 1.71, 0.0], color=(92, 68, 52, 255), bone_idx=2)  # Hat brim
    add_box([0.26, 0.13, 0.26], [0.0, 1.79, 0.0], color=(84, 62, 48, 255), bone_idx=2)  # Hat crown

    # A-pose arms (~32 deg downward)
    add_box([0.13, 0.30, 0.13], [-0.30, 1.28, 0.0], rot_z=-32, color=(100, 72, 54, 255), bone_idx=3)
    add_box([0.12, 0.28, 0.12], [-0.46, 1.04, 0.0], rot_z=-26, color=(130, 92, 68, 255), bone_idx=4)
    add_box([0.13, 0.30, 0.13], [0.30, 1.28, 0.0], rot_z=32, color=(100, 72, 54, 255), bone_idx=5)
    add_box([0.12, 0.28, 0.12], [0.46, 1.04, 0.0], rot_z=26, color=(130, 92, 68, 255), bone_idx=6)

    # Legs & boots
    add_box([0.15, 0.42, 0.16], [-0.12, 0.62, 0.0], color=(76, 56, 44, 255), bone_idx=7)
    add_box([0.15, 0.42, 0.18], [-0.12, 0.21, 0.01], color=(62, 46, 38, 255), bone_idx=8)
    add_box([0.15, 0.42, 0.16], [0.12, 0.62, 0.0], color=(76, 56, 44, 255), bone_idx=9)
    add_box([0.15, 0.42, 0.18], [0.12, 0.21, 0.01], color=(62, 46, 38, 255), bone_idx=10)

    if not rigged:
        colored = []
        for m, col, _ in parts:
            m.visual.vertex_colors = np.tile(np.array(col, dtype=np.uint8), (len(m.vertices), 1))
            colored.append(m)
        combined = trimesh.util.concatenate(colored)
        combined, norm_stats = normalize_mesh_for_game(combined, target_height=1.80, remove_floating_islands=False)
        combined.export(str(output_path))
        info = inspect_glb(output_path)
        info["normalization"] = norm_stats
        return info

    # Build a true glTF 2.0 rigged GLB with skin, JOINTS_0, WEIGHTS_0, and Mixamo bone names
    all_pos, all_norm, all_col, all_idx, all_joints, all_weights = [], [], [], [], [], []
    v_offset = 0
    for m, col, b_idx in parts:
        verts = np.asarray(m.vertices, dtype=np.float32)
        norms = np.asarray(m.vertex_normals, dtype=np.float32)
        faces = np.asarray(m.faces, dtype=np.uint32) + v_offset
        colors = np.tile(np.array(col, dtype=np.float32) / 255.0, (len(verts), 1))
        joints = np.zeros((len(verts), 4), dtype=np.uint16)
        joints[:, 0] = b_idx
        weights = np.zeros((len(verts), 4), dtype=np.float32)
        weights[:, 0] = 1.0

        all_pos.append(verts)
        all_norm.append(norms)
        all_col.append(colors)
        all_idx.append(faces.reshape(-1))
        all_joints.append(joints)
        all_weights.append(weights)
        v_offset += len(verts)

    pos_arr = np.vstack(all_pos)
    norm_arr = np.vstack(all_norm)
    col_arr = np.vstack(all_col)
    idx_arr = np.concatenate(all_idx)
    jnt_arr = np.vstack(all_joints)
    wgt_arr = np.vstack(all_weights)

    # Joint definitions: (name, world_pos, parent_idx)
    joint_defs = [
        ("mixamorigHips", [0.0, 0.92, 0.0], None),
        ("mixamorigSpine", [0.0, 1.15, 0.0], 0),
        ("mixamorigHead", [0.0, 1.52, 0.0], 1),
        ("mixamorigLeftArm", [-0.22, 1.38, 0.0], 1),
        ("mixamorigLeftForeArm", [-0.39, 1.16, 0.0], 3),
        ("mixamorigRightArm", [0.22, 1.38, 0.0], 1),
        ("mixamorigRightForeArm", [0.39, 1.16, 0.0], 5),
        ("mixamorigLeftUpLeg", [-0.12, 0.84, 0.0], 0),
        ("mixamorigLeftLeg", [-0.12, 0.42, 0.0], 7),
        ("mixamorigRightUpLeg", [0.12, 0.84, 0.0], 0),
        ("mixamorigRightLeg", [0.12, 0.42, 0.0], 9),
    ]

    # Inverse bind matrices (column-major 4x4 float32)
    ibm_list = []
    for _, wp, _ in joint_defs:
        mat = np.eye(4, dtype=np.float32)
        mat[0, 3] = -wp[0]
        mat[1, 3] = -wp[1]
        mat[2, 3] = -wp[2]
        ibm_list.append(mat.T.reshape(-1))  # glTF uses column-major
    ibm_arr = np.vstack(ibm_list).astype(np.float32)

    # Pack binary buffer with 4-byte alignment
    buf = bytearray()
    views = []
    accessors = []

    def add_chunk(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None = None, minmax: bool = False) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        raw = arr.tobytes()
        buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(views)
        views.append(bv)
        acc: Dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_chunk(pos_arr, 5126, "VEC3", 34962, minmax=True)
    norm_acc = add_chunk(norm_arr, 5126, "VEC3", 34962)
    col_acc = add_chunk(col_arr, 5126, "VEC4", 34962)
    jnt_acc = add_chunk(jnt_arr, 5123, "VEC4", 34962)
    wgt_acc = add_chunk(wgt_arr, 5126, "VEC4", 34962)
    idx_acc = add_chunk(idx_arr, 5125, "SCALAR", 34963)
    ibm_acc = add_chunk(ibm_arr, 5126, "MAT4")

    # Nodes: node 0 is skinned mesh, nodes 1..N are joints
    nodes: List[Dict[str, Any]] = [{"name": "DemoCharacter", "mesh": 0, "skin": 0}]
    joint_node_indices = list(range(1, 1 + len(joint_defs)))
    children_map: Dict[int, List[int]] = {i: [] for i in range(len(joint_defs))}
    for idx_j, (_, _, parent) in enumerate(joint_defs):
        if parent is not None:
            children_map[parent].append(1 + idx_j)

    for idx_j, (jname, wp, parent) in enumerate(joint_defs):
        if parent is None:
            rel = wp
        else:
            pwp = joint_defs[parent][1]
            rel = [wp[0] - pwp[0], wp[1] - pwp[1], wp[2] - pwp[2]]
        node: Dict[str, Any] = {"name": jname, "translation": [round(float(x), 4) for x in rel]}
        if children_map[idx_j]:
            node["children"] = children_map[idx_j]
        nodes.append(node)

    gltf = {
        "asset": {"version": "2.0", "generator": "Colab3DStudio"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0, 1]}],
        "nodes": nodes,
        "materials": [
            {
                "name": "StylizedMatte",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.85,
                },
            }
        ],
        "meshes": [
            {
                "name": "CharacterMesh",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": norm_acc,
                            "COLOR_0": col_acc,
                            "JOINTS_0": jnt_acc,
                            "WEIGHTS_0": wgt_acc,
                        },
                        "indices": idx_acc,
                        "material": 0,
                    }
                ],
            }
        ],
        "skins": [
            {
                "name": "MixamoRig",
                "inverseBindMatrices": ibm_acc,
                "skeleton": 1,
                "joints": joint_node_indices,
            }
        ],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(buf)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    while len(buf) % 4 != 0:
        buf.append(0)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    with output_path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(buf), b"BIN\x00"))
        f.write(buf)

    return inspect_glb(output_path)


def bake_demo_glb(source: Path, target: Path):
    """Append authored keyframes to the selected skin, preserving mesh and textures."""
    from studio3d.humanoid_map import map_humanoid

    doc, binary = _read_binary(source)
    nodes = doc["nodes"]
    joints = doc["skins"][0]["joints"]
    names = {i: nodes[i].get("name", f"bone_{i}") for i in joints}
    parent = {c: i for i in joints for c in nodes[i].get("children", [])}
    positions = {}
    for i in joints:
        pos = np.zeros(3)
        j = i
        for _ in joints:
            pos += nodes[j].get("translation", [0, 0, 0])
            if j not in parent:
                break
            j = parent[j]
        positions[names[i]] = pos[[0, 2, 1]] * [1, -1, 1]
    roles = map_humanoid({name: names.get(parent.get(i)) for i, name in names.items()}, positions)
    indices = {name: i for i, name in names.items()}
    hip = indices.get(roles.get("Hips"), joints[0])
    if "matrix" in nodes[hip]:
        raise ValueError("Demo için TRS biçiminde bir kalça eklemi gerekiyor.")

    def append(values, kind):
        arr = np.asarray(values, dtype="<f4")
        views = doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=arr.nbytes))
        binary.extend(arr.tobytes())
        acc = dict(bufferView=len(views) - 1, componentType=5126, count=len(arr), type=kind)
        if kind == "SCALAR":
            acc.update(min=[float(arr[0])], max=[float(arr[-1])])
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    doc["animations"] = []
    for name, duration, heights, swing in (
        ("Idle", 2, [0, .008, .018, .008, 0], 0),
        ("Walk", 1, [0, .03, 0, .03, 0], .43),
        ("Run", .6, [0, .075, 0, .075, 0], .76),
        ("Jump", 1, [0, -.08, .38, -.06, 0], 0),
    ):
        times = append(np.linspace(0, duration, 5), "SCALAR")
        samplers, channels = [], []

        def track(index, path, values):
            output = append(values, "VEC3" if path == "translation" else "VEC4")
            channels.append(dict(sampler=len(samplers), target=dict(node=index, path=path)))
            samplers.append(dict(input=times, output=output, interpolation="LINEAR"))

        origin = np.array(nodes[hip].get("translation", [0, 0, 0]))
        track(hip, "translation", [origin + [0, h, 0] for h in heights])
        for side, sign in (("Left", 1), ("Right", -1)):
            stride = np.array([1, 0, -1, 0, 1]) * swing * sign
            angles = {"UpLeg": stride, "Arm": -stride, "Leg": np.maximum(0, np.roll(stride, 1))}
            if name == "Jump":
                angles = {"UpLeg": [0, -.42, -.65, -.32, 0], "Leg": [0, .8, .92, .62, 0],
                          "Arm": [0, .36, -1.4, -.15, 0]}
            if name == "Idle":
                angles = {"Arm": [0, .03, 0, -.03, 0]}
            for part, keys in angles.items():
                idx = indices.get(roles.get(side + part))
                if idx is None or "matrix" in nodes[idx]:
                    continue
                x, y, z, w = nodes[idx].get("rotation", [0, 0, 0, 1])
                half = np.asarray(keys) / 2
                c, s = np.cos(half), np.sin(half)
                track(idx, "rotation", np.column_stack((x*c+w*s, y*c+z*s, z*c-y*s, w*c-x*s)))
        doc["animations"].append(dict(name=name, channels=channels, samplers=samplers))
    doc["buffers"][0]["byteLength"] = len(binary)
    _write_binary(target, doc, binary)
