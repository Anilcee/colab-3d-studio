"""Bake GLB actions in the already installed rig interpreter."""
import json
import math
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from studio3d.humanoid_map import map_humanoid


def load(path):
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


NEXT = {side + a: side + b for side in ("Left", "Right")
        for a, b in (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"),
                     ("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase"))}


def bake(src, dst, scene):
    sm, sr, sl = skeleton(src)
    dm, dr, dl = skeleton(dst)
    ratio = dl / max(sl, 1e-6)
    inverse = dst.matrix_world.inverted()
    # Align facing when the rigs disagree on which side of X is anatomical left.
    def lateral(rest):
        return rest["LeftUpLeg"].translation.x - rest["RightUpLeg"].translation.x

    facing = Quaternion((0, 0, 1), math.pi if lateral(sr) * lateral(dr) < 0 else 0)
    offsets = {}
    for key in sr.keys() & dr.keys():
        child = NEXT.get(key)
        correction = Quaternion()
        if child in sr and child in dr:
            a = dr[child].translation - dr[key].translation
            b = facing @ (sr[child].translation - sr[key].translation)
            if min(a.length, b.length) > 1e-6:
                correction = a.rotation_difference(b)
        offsets[dm[key]] = (key, sr[key].to_quaternion().inverted() @ facing.inverted()
                            @ correction @ dr[key].to_quaternion())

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
            poses = {}
            for bone in bones:
                args = {}
                if bone.parent:
                    args = dict(parent_matrix=poses[bone.parent.name],
                                parent_matrix_local=bone.parent.bone.matrix_local)
                local = bone.bone.matrix_local
                pose = bone.bone.convert_local_to_pose(Matrix.Identity(4), local, **args)
                if bone.name in offsets:
                    key, offset = offsets[bone.name]
                    sample = src.matrix_world @ src.pose.bones[sm[key]].matrix
                    rotation = facing @ sample.to_quaternion() @ offset
                    pos = (dst.matrix_world @ pose).translation
                    if bone == hips:
                        pos = dr[key].translation + ratio * (facing @ (sample.translation - sr[key].translation))
                    pose = inverse @ Matrix.LocRotScale(pos, rotation, dst.matrix_world.to_scale())
                    basis = bone.bone.convert_local_to_pose(pose, local, invert=True, **args)
                    q = basis.to_quaternion()
                    if bone.name in previous and previous[bone.name].dot(q) < 0:
                        q.negate()
                    previous[bone.name] = q
                    bone.rotation_mode = 'QUATERNION'
                    bone.rotation_quaternion = q
                    bone.keyframe_insert("rotation_quaternion", frame=frame)
                poses[bone.name] = pose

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


def main(target, sources, output):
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
