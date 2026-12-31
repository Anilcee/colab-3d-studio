"""Bake GLB actions in the already installed rig interpreter."""
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys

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


REFERENCE_CLIPS = frozenset({
    "tpose", "atpose", "apose", "bindpose", "restpose", "referencepose",
})
XBOT_OVERLAYS = frozenset({
    "agree", "headshake", "sadpose", "sneakpose",
})
CURATED_QUATERNIUS_CLIPS = {
    "idleloop": "Idle",
    "walkloop": "Walk",
    "jogfwdloop": "Jog",
    "sprintloop": "Sprint",
    "jumpstart": "Jump_Start",
    "jumploop": "Jump_Loop",
    "jumpland": "Jump_Land",
    "roll": "Roll",
    "crouchidleloop": "Crouch_Idle",
    "crouchfwdloop": "Crouch_Walk",
    "swordidle": "Sword_Idle",
    "swordattack": "Sword_Attack",
    "punchjab": "Punch_Jab",
    "punchcross": "Punch_Cross",
    "spellsimpleidleloop": "Spell_Idle",
    "spellsimpleshoot": "Spell_Shoot",
    "hitchest": "Hit_Chest",
    "death01": "Death",
    "interact": "Interact",
    "danceloop": "Dance",
}
DISPLAY_NAMES = {
    "idle": "Idle",
    "walk": "Walk",
    "run": "Run",
    "sprint": "Sprint",
    "jump": "Jump",
}
BOB_STRENGTH = {
    "idle": 0.80,
    "walk": 0.50,
    "run": 0.70,
    "crouch": 0.60,
}


def normalize_clip_name(name):
    text = (name or "").strip().rsplit("|", 1)[-1]
    text = re.sub(r"\.\d{3}$", "", text)
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def classify_clip(name):
    key = normalize_clip_name(name)
    if any(token in key for token in ("death", "die", "knockdown")):
        return "death"
    if any(token in key for token in ("jump", "fall", "fly", "leap")):
        return "airborne"
    if "crouch" in key:
        return "crouch"
    if any(token in key for token in ("walk", "sneak", "strafe")):
        return "walk"
    if any(token in key for token in ("run", "jog", "sprint")):
        return "run"
    if "idle" in key:
        return "idle"
    return "action"


def sample_times(start, end):
    duration = float(end - start)
    if not math.isfinite(duration) or duration <= 1e-5:
        return None
    count = max(1, int(round(duration)))
    return np.linspace(float(start), float(end), count + 1, dtype=np.float64)


def smooth_cyclic(values):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 4:
        return arr.copy()
    unique = arr[:-1]
    kernel = np.array([1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], dtype=np.float64) / 64.0
    smoothed = sum(w * np.roll(unique, offset) for offset, w in zip(range(-3, 4), kernel))
    return np.concatenate([smoothed, smoothed[:1]])


def rotation_excursion(quaternions):
    q = np.asarray(quaternions, dtype=np.float64)
    if len(q) < 2:
        return 0.0
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    dots = np.abs(q @ q[0])
    angles = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    return float(np.max(angles))


def stabilize_hips(hip_positions, left_ankle_z, right_ankle_z, rest_left_z, rest_right_z, clip_kind):
    """Two-pass hip stabilization: smooth source hip Z + single constant clip ground offset."""
    pos = np.asarray(hip_positions, dtype=np.float64).copy()
    if len(pos) == 0:
        return pos
    orig_z = pos[:, 2].copy()
    if clip_kind in BOB_STRENGTH:
        if len(pos) >= 2:
            u = np.linspace(0.0, 1.0, len(pos), dtype=np.float64)
            drift = pos[-1, :2] - pos[0, :2]
            pos[:, :2] -= u[:, None] * drift
        smooth_z = smooth_cyclic(orig_z)
        center = float(np.mean(smooth_z))
        pos[:, 2] = center + BOB_STRENGTH[clip_kind] * (smooth_z - center)

    adj_z = pos[:, 2] - orig_z
    deltas = []
    if left_ankle_z is not None and rest_left_z is not None:
        deltas.append(np.asarray(left_ankle_z, dtype=np.float64) + adj_z - float(rest_left_z))
    if right_ankle_z is not None and rest_right_z is not None:
        deltas.append(np.asarray(right_ankle_z, dtype=np.float64) + adj_z - float(rest_right_z))
    if deltas:
        support = deltas[0] if len(deltas) == 1 else np.minimum(deltas[0], deltas[1])
        if clip_kind == "death":
            ground_offset = -float(support[0])
        else:
            ground_offset = -float(np.quantile(support, 0.05))
        pos[:, 2] += ground_offset
    return pos


def soma_track(path):
    """Convert Kimodo SOMA global transforms from Y-up to Blender Z-up."""
    with np.load(path, allow_pickle=False) as f:
        names = f["names"].tolist()
        rest, xyz, rot = f["rest"], f["posed_joints"], f["global_rot_mats"]
    if (len(set(names)) != 77 or rest.shape != (77, 3) or not 2 <= len(xyz) <= 300
            or xyz.shape != (len(xyz), 77, 3) or rot.shape != (len(xyz), 77, 3, 3)
            or not all(np.isfinite(v).all() for v in (rest, xyz, rot))):
        raise ValueError("Geçersiz SOMA hareketi")
    roles = dict(Hips="Hips", Spine="Spine1", Spine1="Spine2", Spine2="Chest",
                 Neck="Neck1", Head="Head")
    for side in ("Left", "Right"):
        for part in ("Shoulder", "Arm", "ForeArm", "Hand", "Foot", "ToeBase"):
            roles[side + part] = side + part
        roles[side + "UpLeg"] = side + "Leg"
        roles[side + "Leg"] = side + "Shin"
    zup = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
    ix = [names.index(n) for n in roles.values()]
    return roles, rest[ix] @ zup.T, xyz[:, ix] @ zup.T, zup @ rot[:, ix] @ zup.T


def bake(src, dst, scene, *, accepted_names=None, source_name="", curated=False):
    import bpy
    from mathutils import Matrix, Quaternion, Vector

    if accepted_names is None:
        accepted_names = set()
    soma = src is None
    if soma:
        sm, rest, xyz, orientations = soma_track(source_name)
        sr = {key: Matrix.Translation(Vector(pos)) for key, pos in zip(sm, rest)}
        sl = sum((sr[side + a].translation - sr[side + b].translation).length
                 for side in ("Left", "Right") for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"))) / 2
    else:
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
    ancestors = {}
    axes = {}
    for key in matched:
        source_parents = set(sm.values()) if soma else {b.name for b in src.pose.bones[sm[key]].parent_recursive}
        ancestors[key] = next((roles[b.name] for b in dst.pose.bones[dm[key]].parent_recursive
                               if b.name in roles and sm[roles[b.name]] in source_parents), None)
        axes[key] = np.array(dr[key].to_quaternion().to_matrix())
    rest_inverse = {k: sr[k].to_quaternion().inverted() for k in matched}

    bones = sorted(dst.pose.bones, key=lambda b: len(b.parent_recursive))
    left_foot = dst.pose.bones[dm["LeftFoot"]] if "LeftFoot" in dm else None
    right_foot = dst.pose.bones[dm["RightFoot"]] if "RightFoot" in dm else None
    rest_left_z = float((dst.matrix_world @ left_foot.bone.matrix_local).translation.z) if left_foot else None
    rest_right_z = float((dst.matrix_world @ right_foot.bone.matrix_local).translation.z) if right_foot else None
    hips = dst.pose.bones[dm["Hips"]]
    if soma:
        clips = [(Path(source_name).stem, None, None)]
    else:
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
    source_lower = source_name.lower()
    is_quaternius = "animationlibrary_godot_standard" in source_lower or "ual1" in source_lower
    is_xbot = "xbot" in source_lower
    accepted_count = 0

    for name, action, slot in clips:
        raw_key = normalize_clip_name(name)
        if raw_key in REFERENCE_CLIPS:
            print(f"Atlandı (referans poz): {name}", flush=True)
            continue
        if is_xbot and raw_key in XBOT_OVERLAYS:
            print(f"Atlandı (additive overlay): {name}", flush=True)
            continue
        if curated and is_quaternius:
            if raw_key not in CURATED_QUATERNIUS_CLIPS:
                continue
            display_name = CURATED_QUATERNIUS_CLIPS[raw_key]
        else:
            display_name = DISPLAY_NAMES.get(raw_key, name)
        canon_key = normalize_clip_name(display_name)
        if canon_key in accepted_names:
            print(f"Atlandı (tekrar): {name}", flush=True)
            continue

        if soma:
            start, end = 0, len(xyz) - 1
        else:
            data.action = action
            if slot:
                data.action_slot = slot
            action.name = "source_" + name
            start, end = action.frame_range
        times = sample_times(start, end)
        if times is None:
            print(f"Atlandı (geçersiz süre): {name}", flush=True)
            continue

        # Pass A: sample entire clip into memory (rotations, world hip pos, ankle heads)
        previous = {}
        frame_quats = []
        hip_world = []
        left_ankle_z = [] if left_foot else None
        right_ankle_z = [] if right_foot else None
        rot_tracks = {k: [] for k in matched}
        for t in times:
            if soma:
                frame = int(round(t))
                motion = {k: r for k, r in zip(sm, orientations[frame]) if k in matched}
                # SOMA neutral joints are pelvis-relative, posed joints are world-space.
                hip_delta = Vector(xyz[frame, 0] - xyz[0, 0])
            else:
                scene.frame_set(math.floor(t), subframe=float(t - math.floor(t)))
                samples = {k: src.matrix_world @ src.pose.bones[sm[k]].matrix for k in matched}
                motion = {k: np.array((samples[k].to_quaternion() @ rest_inverse[k]).to_matrix())
                          for k in matched}
                hip_delta = samples["Hips"].translation - sr["Hips"].translation
            rotations = local_rotations(motion, facing, corrections, ancestors, axes)
            poses = {}
            q_map = {}
            cur_hip = dr["Hips"].translation.copy()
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
                    damp = UNIVERSAL_DAMPING.get(key)
                    if key == "Head" and "Neck" not in matched:
                        damp = 0.45
                    if damp is not None:
                        q = Quaternion().slerp(q, damp).normalized()
                    if key in previous and previous[key].dot(q) < 0:
                        q.negate()
                    previous[key] = q
                    q_map[key] = q
                    rot_tracks[key].append((q.w, q.x, q.y, q.z))
                    if bone == hips:
                        cur_hip = dr[key].translation + ratio * (
                            facing_rotation @ hip_delta)
                        pose = bone.bone.convert_local_to_pose(Matrix.Identity(4), local, **args)
                        pose.translation = inverse @ cur_hip
                        location = bone.bone.convert_local_to_pose(
                            pose, local, invert=True, **args).translation
                strict_basis = Matrix.LocRotScale(location, q, (1, 1, 1))
                poses[bone.name] = bone.bone.convert_local_to_pose(strict_basis, local, **args)
            frame_quats.append(q_map)
            hip_world.append((cur_hip.x, cur_hip.y, cur_hip.z))
            if left_foot:
                left_ankle_z.append(float((dst.matrix_world @ poses[left_foot.name]).translation.z))
            if right_foot:
                right_ankle_z.append(float((dst.matrix_world @ poses[right_foot.name]).translation.z))

        # Pass B: stabilize hips + validate post-damping motion before committing action
        clip_kind = classify_clip(display_name)
        stable_hips = stabilize_hips(
            hip_world, left_ankle_z, right_ankle_z, rest_left_z, rest_right_z, clip_kind
        )
        max_angle = max((rotation_excursion(track) for track in rot_tracks.values() if track), default=0.0)
        hip_motion = float(np.max(np.linalg.norm(stable_hips - stable_hips[0], axis=1))) / max(dl, 1e-6)
        if max_angle < math.radians(0.75) and hip_motion < 0.0025:
            print(f"Atlandı (hareket yok): {name}", flush=True)
            continue

        result = bpy.data.actions.new(display_name)
        out.action = result
        print(f"{result.name}: {len(times)} frames @30 fps ({clip_kind})", flush=True)
        for frame, (q_map, target_hip) in enumerate(zip(frame_quats, stable_hips)):
            poses = {}
            for bone in bones:
                args = {}
                if bone.parent:
                    args = dict(parent_matrix=poses[bone.parent.name],
                                parent_matrix_local=bone.parent.bone.matrix_local)
                local = bone.bone.matrix_local
                key = roles.get(bone.name)
                q = q_map[key] if key else Quaternion()
                location = Vector((0, 0, 0))
                if bone == hips:
                    pose = bone.bone.convert_local_to_pose(Matrix.Identity(4), local, **args)
                    pose.translation = inverse @ Vector(target_hip.tolist())
                    location = bone.bone.convert_local_to_pose(
                        pose, local, invert=True, **args).translation
                bone.location = location
                bone.scale = (1, 1, 1)
                bone.rotation_mode = 'QUATERNION'
                bone.rotation_quaternion = q
                if key:
                    bone.keyframe_insert("rotation_quaternion", frame=frame)
                if bone == hips:
                    bone.keyframe_insert("location", frame=frame)
                strict_basis = Matrix.LocRotScale(location, q, bone.scale)
                poses[bone.name] = bone.bone.convert_local_to_pose(strict_basis, local, **args)

        out.action = None
        track = out.nla_tracks.new()
        track.name = result.name
        track.strips.new(result.name, 0, result)
        track.mute = True
        accepted_names.add(canon_key)
        accepted_count += 1
    return accepted_count


def main(target, sources, output, curated=False):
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
    accepted_names = set()
    for path in sources:
        before = set(bpy.data.actions)
        src, imported = (None, []) if path.endswith(".npz") else load(path)
        originals = set(bpy.data.actions) - before
        count = bake(
            src, dst, scene,
            accepted_names=accepted_names,
            source_name=path if src is None else Path(path).name,
            curated=curated,
        )
        baked += count
        for obj in imported:
            bpy.data.objects.remove(obj, do_unlink=True)
        for action in originals:
            bpy.data.actions.remove(action)
    if baked == 0:
        raise ValueError("Oynatılabilir animasyon bulunamadı.")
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
