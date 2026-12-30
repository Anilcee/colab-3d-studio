"""Bake GLB actions in the already installed rig interpreter."""
import json
import math
from pathlib import Path
import struct
import sys

import importlib.util

import numpy as np

if __name__ == "__main__":
    _hm_path = Path(__file__).resolve().parents[1] / "humanoid_map.py"
    _spec = importlib.util.spec_from_file_location("_studio3d_humanoid_map", _hm_path)
    _mod = importlib.util.module_from_spec(_spec)
    assert _spec and _spec.loader
    _spec.loader.exec_module(_mod)
    map_humanoid = _mod.map_humanoid
else:
    from studio3d.humanoid_map import map_humanoid


def load(path):
    import bpy

    before = set(bpy.data.objects)
    if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=path):
        raise ValueError(f"GLB açılamadı: {path}")
    objects = set(bpy.data.objects) - before
    rig = max((o for o in objects if o.type == 'ARMATURE'), key=lambda o: len(o.data.bones))
    return rig, objects


def skeleton(rig):
    bones = rig.data.bones
    heads = {b.name: rig.matrix_world @ b.head_local for b in bones}
    mapping = map_humanoid({b.name: b.parent.name if b.parent else None for b in bones}, heads)
    rest = {k: rig.matrix_world @ bones[n].matrix_local for k, n in mapping.items()}
    required = {"Hips", "LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"}
    if not required <= mapping.keys():
        raise ValueError(f"Eşleşmeyen kemikler: {required - mapping.keys()}")
    lengths = []
    for side in ("Left", "Right"):
        knee = rest[side + "Leg"].translation
        ankle = rest.get(side + "Foot")
        end = ankle.translation if ankle else rig.matrix_world @ bones[mapping[side + "Leg"]].tail_local
        lengths.append((rest[side + "UpLeg"].translation - knee).length + (knee - end).length)
    return mapping, rest, sum(lengths) / 2


SHOULDERS = ("LeftShoulder", "RightShoulder")
LEAKS = (*SHOULDERS, "LeftArm", "RightArm")
# Universal anti-shear damping:
# - Move jaw (Neck) and skull (Head) together as ONE rigid unit (rotate at Neck, lock Head=0 when Neck exists)
#   so AI-rigged faces/mouths never shear between chin and forehead on ANY character.
# - Gently damp clavicles so shoulders never tear into cheeks/jaw while arms swing 100% freely.
UNIVERSAL_DAMPING = {
    "LeftShoulder": 0.15,
    "RightShoulder": 0.15,
    "Spine2": 0.70,
    "Neck": 0.45,
    "Head": 0.0,
}


def clean_head_weights(weights, head, leaks):
    """Only modify head/neck-dominant vertices with an actual shoulder/arm leak."""
    head_ids = head if isinstance(head, (set, frozenset, tuple, list)) else ({head} if head is not None else set())
    w = sum(weights.get(h, 0) for h in head_ids)
    if w < .35 or w < max(weights.values(), default=0) or not any(weights.get(k, 0) for k in leaks):
        return weights
    kept = {k: v for k, v in weights.items() if k not in leaks}
    total = sum(kept.values())
    if total <= 1e-8:
        return weights
    return {k: v / total for k, v in kept.items()}


def rigid_armor_weights(weights, rigid):
    """Sharpen high-confidence surfaces, leaving blended joints untouched."""
    if not weights:
        return weights
    dominant = max(weights, key=weights.get)
    total = sum(weights.values())
    if dominant not in rigid or not .8 * total <= weights[dominant] < total:
        return weights
    return {k: .8 * (k == dominant) + .2 * v / total for k, v in weights.items()}


def prepare_weights(objects, rig, mapping):
    deform = {b.name for b in rig.data.bones if b.use_deform}
    for obj in objects:
        if obj.type != 'MESH' or obj.find_armature() != rig:
            continue
        groups = obj.vertex_groups
        indices = {g.name: g.index for g in groups if g.name in deform}
        head_group = {indices[mapping[k]] for k in ("Head", "Neck") if mapping.get(k) in indices}
        leaks = {indices[mapping[k]] for k in LEAKS if mapping.get(k) in indices}
        rigid = {indices[mapping[k]] for k in ("Head", "Neck", *SHOULDERS) if mapping.get(k) in indices}
        valid = set(indices.values())
        for vertex in obj.data.vertices:
            weights = {g.group: g.weight for g in vertex.groups if g.group in valid}
            updated = clean_head_weights(weights, head_group, leaks)
            updated = rigid_armor_weights(updated, rigid)
            if updated is weights:
                continue
            for index in weights:
                if index in updated:
                    groups[index].add([vertex.index], updated[index], 'REPLACE')
                else:
                    groups[index].remove([vertex.index])


def body_frame(points):
    """Columns are anatomical left, back and up in Blender world space."""
    left = points["LeftUpLeg"] - points["RightUpLeg"]
    left[2] = 0
    if np.linalg.norm(left) < 1e-8:
        raise ValueError("Cannot determine hip axis")
    left = left / np.linalg.norm(left)
    up = np.array([0., 0., 1.])
    return np.column_stack((left, np.cross(up, left), up))


def align_vector(a, b):
    """Shortest proper rotation a -> b, independent of imported bone roll."""
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-8:
        return np.eye(3)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = np.clip(a @ b, -1., 1.)
    if c < -1 + 1e-8:
        axis = np.cross(a, np.eye(3)[np.argmin(abs(a))])
        return 2 * np.outer(axis, axis) / (axis @ axis) - np.eye(3)
    x, y, z = np.cross(a, b)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + skew + skew @ skew / (1 + c)


def bind_alignment(source, target):
    facing = body_frame(target) @ body_frame(source).T
    common = source.keys() & target.keys()
    corrections = {k: np.eye(3) for k in common}
    for side in ("Left", "Right"):
        for chain in (("Arm", "ForeArm", "Hand"), ("UpLeg", "Leg", "Foot")):
            for part, child in zip(chain, chain[1:]):
                k, end = side + part, side + child
                if k in common and end in common:
                    corrections[k] = align_vector(target[end] - target[k],
                                                  facing @ (source[end] - source[k]))
        # A wrist without a reliable finger axis follows its forearm. Feet
        # retain their own bind pitch so the soles stay level at rest.
        wrist, elbow = side + "Hand", side + "ForeArm"
        if wrist in common and elbow in common:
            corrections[wrist] = corrections[elbow]
        elif elbow in common and side + "Arm" in common:
            corrections[elbow] = corrections[side + "Arm"]
    return facing, corrections


def local_rotations(motion, facing, corrections, ancestors, axes):
    # C maps the target link onto the facing-aligned source bind link.
    # Therefore D C v_target follows the animated source link at target length.
    # Remove the *corrected* parent before changing to local bone axes.
    world = {k: facing @ d @ facing.T @ corrections[k] for k, d in motion.items()}
    local = {}
    for k, rotation in world.items():
        parent = ancestors[k]
        if parent:
            rotation = world[parent].T @ rotation
        local[k] = axes[k].T @ rotation @ axes[k]
    return local


AIRBORNE_KEYWORDS = ("jump", "fall", "fly", "hop", "leap", "air")


def is_airborne_clip(name):
    lower = (name or "").lower()
    return any(keyword in lower for keyword in AIRBORNE_KEYWORDS)


def ground_hip_z_shift(low, rest_low, airborne=False):
    """Return world-Z hip shift to keep feet planted at rest_low (or above it for jumps)."""
    delta = rest_low - low
    return max(0.0, delta) if airborne else delta


def bake(src, dst, scene):
    import bpy
    from mathutils import Matrix, Quaternion, Vector

    sm, sr, sl = skeleton(src)
    dm, dr, dl = skeleton(dst)
    ratio = dl / max(sl, 1e-6)
    inverse = dst.matrix_world.inverted()
    source = {k: np.array(m.translation) for k, m in sr.items()}
    target = {k: np.array(m.translation) for k, m in dr.items()}
    facing, corrections = bind_alignment(source, target)
    facing_rotation = Matrix(facing.tolist()).to_quaternion()
    matched = sr.keys() & dr.keys()
    roles = {dm[k]: k for k in matched}
    print("Retarget: " + ", ".join(
        f"{k}: {sm[k]} -> {dm[k]}" for k in sorted(matched)), flush=True)
    # Compare motion at the nearest shared ancestor, including any skipped links.
    # Express the resulting world-axis delta in the target's rest axes.
    ancestors = {}
    axes = {}
    for key in matched:
        source_parents = {b.name for b in src.pose.bones[sm[key]].parent_recursive}
        ancestors[key] = next((roles[b.name] for b in dst.pose.bones[dm[key]].parent_recursive
                               if b.name in roles and sm[roles[b.name]] in source_parents), None)
        axes[key] = np.array(dr[key].to_quaternion().to_matrix())
    rest_inverse = {k: sr[k].to_quaternion().inverted() for k in matched}

    bones = sorted(dst.pose.bones, key=lambda b: len(b.parent_recursive))
    feet = [dst.pose.bones[dm[s + part]] for s in ("Left", "Right")
            for part in ("Foot", "ToeBase") if s + part in dm]
    rest_low = min(((dst.matrix_world @ b.bone.matrix_local @ Vector((0, y, 0))).z
                    for b in feet for y in (0, b.bone.length)), default=0.0)
    hips = dst.pose.bones[dm["Hips"]]
    data = src.animation_data
    if not data:
        raise ValueError("Kaynakta iskelet animasyonu yok.")
    clips = [(track.name, strip.action, getattr(strip, "action_slot", None))
             for track in data.nla_tracks for strip in track.strips if strip.action]
    if not clips and data.action:
        clips.append((data.action.name, data.action, getattr(data, "action_slot", None)))
    data.use_nla = False
    out = dst.animation_data_create()
    out.use_nla = False
    for name, action, slot in clips:
        data.action = action
        if slot:
            data.action_slot = slot
        action.name = "source_" + name
        result = bpy.data.actions.new(name)
        out.action = result
        previous = {}
        start, end = action.frame_range
        count = math.ceil(end - start)
        print(f"{result.name}: {count + 1} frames @30 fps")
        for frame in range(count + 1):
            t = min(start + frame, end)
            scene.frame_set(math.floor(t), subframe=t % 1)
            # Solve parent first; convert_local_to_pose handles unmapped intermediate bones.
            samples = {k: src.matrix_world @ src.pose.bones[sm[k]].matrix for k in matched}
            motion = {k: np.array((samples[k].to_quaternion() @ rest_inverse[k]).to_matrix())
                      for k in matched}
            rotations = local_rotations(motion, facing, corrections, ancestors, axes)
            poses = {}
            for bone in bones:
                args = {}
                if bone.parent:
                    args = dict(parent_matrix=poses[bone.parent.name],
                                parent_matrix_local=bone.parent.bone.matrix_local)
                local = bone.bone.matrix_local
                key = roles.get(bone.name)
                q = Quaternion()
                location = Vector((0, 0, 0))
                if key:
                    q = Matrix(rotations[key].tolist()).to_quaternion().normalized()
                    # Prevent face/jaw shear: when Neck exists, rotate the unified head at Neck and keep Head rigid.
                    damp = UNIVERSAL_DAMPING.get(key)
                    if key == "Head" and "Neck" not in matched:
                        damp = 0.45
                    if damp is not None:
                        q = Quaternion().slerp(q, damp).normalized()
                    if key in previous and previous[key].dot(q) < 0:
                        q.negate()
                    previous[key] = q
                    if bone == hips:
                        pos = dr[key].translation + ratio * (
                            facing_rotation @ (samples[key].translation - sr[key].translation))
                        pose = bone.bone.convert_local_to_pose(Matrix.Identity(4), local, **args)
                        pose.translation = inverse @ pos
                        location = bone.bone.convert_local_to_pose(
                            pose, local, invert=True, **args).translation

                bone.location = location
                bone.scale = (1, 1, 1)
                bone.rotation_mode = 'QUATERNION'
                bone.rotation_quaternion = q
                if key:
                    bone.keyframe_insert("rotation_quaternion", frame=frame)
                strict_basis = Matrix.LocRotScale(location, q, bone.scale)
                poses[bone.name] = bone.bone.convert_local_to_pose(strict_basis, local, **args)

            if feet:
                low = min((dst.matrix_world @ poses[b.name] @ Vector((0, y, 0))).z
                          for b in feet for y in (0, b.bone.length))
                z_shift = ground_hip_z_shift(low, rest_low, airborne=is_airborne_clip(name))
            else:
                z_shift = 0.0
            hip_pose = poses[hips.name].copy()
            hip_pose.translation += inverse.to_3x3() @ Vector((0, 0, z_shift))
            args = {}
            if hips.parent:
                args = dict(parent_matrix=poses[hips.parent.name],
                            parent_matrix_local=hips.parent.bone.matrix_local)
            hips.location = hips.bone.convert_local_to_pose(
                hip_pose, hips.bone.matrix_local, invert=True, **args).translation
            hips.keyframe_insert("location", frame=frame)
        out.action = None
        track = out.nla_tracks.new()
        track.name = result.name
        track.strips.new(result.name, 0, result)
        track.mute = True
    return len(clips)


def main(target, sources, output):
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1
    dst, objects = load(target)
    for obj in objects:
        obj.animation_data_clear()
    for action in list(bpy.data.actions):
        bpy.data.actions.remove(action)
    for bone in dst.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    mapping, _, _ = skeleton(dst)
    prepare_weights(objects, dst, mapping)
    baked = 0
    for path in sources:
        before = set(bpy.data.actions)
        src, imported = load(path)
        originals = set(bpy.data.actions) - before
        count = bake(src, dst, scene)
        baked += count
        if not count:
            raise ValueError("Kaynakta klip bulunamadı.")
        for obj in imported:
            bpy.data.objects.remove(obj, do_unlink=True)
        for action in originals:
            bpy.data.actions.remove(action)
    dst.animation_data.use_nla = True
    for bone in dst.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.objects.active = dst
    bpy.context.view_layer.update()
    status = bpy.ops.export_scene.gltf(filepath=output, export_format='GLB', export_animations=True,
                                       export_animation_mode='ACTIONS', export_force_sampling=True,
                                       export_frame_range=False)
    if 'FINISHED' not in status:
        raise RuntimeError("Animasyonlu GLB dışa aktarılamadı.")
    with open(output, "rb") as stream:
        length = struct.unpack_from("<I", stream.read(20), 12)[0]
        exported = json.loads(stream.read(length)).get("animations", [])
    if len(exported) != baked:
        raise RuntimeError(f"Blender {baked} klipten {len(exported)} tanesini dışa aktardı.")


if __name__ == "__main__":
    main(**json.loads(sys.argv[1]))
