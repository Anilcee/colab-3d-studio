"""Bake GLB actions in the already installed rig interpreter."""
import json
import math
from pathlib import Path
import struct
import sys

import importlib.util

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


PROFILES = {
    "standard": {},
    "heavy": {"LeftShoulder": 0.0, "RightShoulder": 0.0, "Neck": 0.0,
              "Head": .25, "Spine": .75, "Spine1": .55, "Spine2": .40},
}
SHOULDERS = ("LeftShoulder", "RightShoulder")
LEAKS = (*SHOULDERS, "LeftArm", "RightArm")


def clean_head_weights(weights, head, leaks):
    """Only modify head-dominant vertices with an actual leak."""
    w = weights.get(head, 0)
    if w < .35 or w < max(weights.values()) or not any(weights.get(k, 0) for k in leaks):
        return weights
    kept = {k: v for k, v in weights.items() if k not in leaks}
    total = sum(kept.values())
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


def prepare_weights(objects, rig, mapping, anim_profile):
    deform = {b.name for b in rig.data.bones if b.use_deform}
    for obj in objects:
        if obj.type != 'MESH' or obj.find_armature() != rig:
            continue
        groups = obj.vertex_groups
        indices = {g.name: g.index for g in groups if g.name in deform}
        head = indices.get(mapping.get("Head"))
        leaks = {indices[mapping[k]] for k in LEAKS if mapping.get(k) in indices}
        rigid = {indices[mapping[k]] for k in ("Head", *SHOULDERS) if mapping.get(k) in indices}
        valid = set(indices.values())
        for vertex in obj.data.vertices:
            weights = {g.group: g.weight for g in vertex.groups if g.group in valid}
            updated = clean_head_weights(weights, head, leaks)
            if anim_profile == "heavy":
                updated = rigid_armor_weights(updated, rigid)
            if updated is weights:
                continue
            for index in weights:
                if index in updated:
                    groups[index].add([vertex.index], updated[index], 'REPLACE')
                else:
                    groups[index].remove([vertex.index])


def bake(src, dst, scene, anim_profile="standard"):
    import bpy
    from mathutils import Matrix, Quaternion, Vector

    damping = PROFILES[anim_profile]
    sm, sr, sl = skeleton(src)
    dm, dr, dl = skeleton(dst)
    ratio = dl / max(sl, 1e-6)
    inverse = dst.matrix_world.inverted()
    # Align facing when the rigs disagree on which side of X is anatomical left.
    def lateral(rest):
        return rest["LeftUpLeg"].translation.x - rest["RightUpLeg"].translation.x

    facing = Quaternion((0, 0, 1), math.pi if lateral(sr) * lateral(dr) < 0 else 0)
    matched = sr.keys() & dr.keys()
    roles = {dm[k]: k for k in matched}
    print(f"Profil {anim_profile}: " + ", ".join(
        f"{k}: {sm[k]} -> {dm[k]}" for k in sorted(matched)), flush=True)
    # Compare motion at the nearest shared ancestor, including any skipped links.
    # Express the resulting world-axis delta in the target's rest axes.
    ancestors = {}
    axes = {}
    for key in matched:
        source_parents = {b.name for b in src.pose.bones[sm[key]].parent_recursive}
        ancestors[key] = next((roles[b.name] for b in dst.pose.bones[dm[key]].parent_recursive
                               if b.name in roles and sm[roles[b.name]] in source_parents), None)
        axes[key] = facing.inverted() @ dr[key].to_quaternion()
    rest_inverse = {k: sr[k].to_quaternion().inverted() for k in matched}

    bones = sorted(dst.pose.bones, key=lambda b: len(b.parent_recursive))
    feet = [dst.pose.bones[dm[s + part]] for s in ("Left", "Right")
            for part in ("Foot", "ToeBase") if s + part in dm]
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
            deltas = {k: samples[k].to_quaternion() @ rest_inverse[k] for k in matched}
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
                    delta = deltas[key]
                    parent = ancestors[key]
                    if parent:
                        delta = deltas[parent].inverted() @ delta
                    q = (axes[key].inverted() @ delta @ axes[key]).normalized()
                    if key in damping:
                        q = Quaternion().slerp(q, damping[key])
                    if key in previous and previous[key].dot(q) < 0:
                        q.negate()
                    previous[key] = q
                    if bone == hips:
                        pos = dr[key].translation + ratio * (
                            facing @ (samples[key].translation - sr[key].translation))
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

            low = min(((dst.matrix_world @ poses[b.name] @ Vector((0, y, 0))).z
                       for b in feet for y in (0, b.bone.length)), default=0)
            hip_pose = poses[hips.name].copy()
            hip_pose.translation += inverse.to_3x3() @ Vector((0, 0, max(0, -low)))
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


def main(target, sources, output, anim_profile="standard"):
    import bpy
    from mathutils import Matrix

    if anim_profile not in PROFILES:
        raise ValueError(f"Invalid animation profile: {anim_profile}")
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
    prepare_weights(objects, dst, mapping, anim_profile)
    baked = 0
    for path in sources:
        before = set(bpy.data.actions)
        src, imported = load(path)
        originals = set(bpy.data.actions) - before
        count = bake(src, dst, scene, anim_profile)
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
