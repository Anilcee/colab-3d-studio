"""Canonical role -> bone name. Positions are world-space Z-up joint heads."""
from itertools import combinations
import re

import numpy as np


def role(name):
    key = re.sub(r"[^a-z0-9]", "", name.split(":")[-1].lower())
    key = re.sub(r"^(?:mixamorig\d*|def)", "", key)
    center = {"hips": "Hips", "pelvis": "Hips", "spine": "Spine", "spine1": "Spine1",
              "spine2": "Spine2", "spine01": "Spine", "spine02": "Spine1",
              "spine03": "Spine2", "spine001": "Spine", "spine002": "Spine1",
              "spine003": "Spine2", "chest": "Spine1", "upperchest": "Spine2",
              "neck": "Neck", "neck01": "Neck", "head": "Head"}
    if key in center:
        return center[key]
    limbs = {"shoulder": "Shoulder", "clavicle": "Shoulder", "arm": "Arm",
             "upperarm": "Arm", "forearm": "ForeArm", "lowerarm": "ForeArm",
             "hand": "Hand", "wrist": "Hand", "upleg": "UpLeg", "thigh": "UpLeg",
             "upperleg": "UpLeg", "leg": "Leg", "lowerleg": "Leg", "calf": "Leg",
             "shin": "Leg", "foot": "Foot", "ankle": "Foot", "ball": "ToeBase",
             "toe": "ToeBase", "toebase": "ToeBase"}
    for side in ("Left", "Right"):
        for tag in (side.lower(), side[0].lower()):
            for base in (key.removeprefix(tag), key.removesuffix(tag)):
                if base != key and base in limbs:
                    return side + limbs[base]


def map_humanoid(parents, positions, *, left_sign=None):
    """Use named roles first. Infer anonymous sides from feet, falling back to negative X."""
    infer_side = left_sign is None
    if infer_side:
        left_sign = -1
    result = {r: n for n in parents if (r := role(n))}
    used = set(result.values())

    def assign(key, name):
        if key not in result and name not in used:
            result[key] = name
            used.add(name)

    if all(s + k in result for s in ("Left", "Right") for k in ("Arm", "UpLeg")):
        return result

    if not parents:
        return result
    p = {n: np.array(positions[n], dtype=float) for n in parents}
    children = {n: [] for n in parents}
    for n, parent in parents.items():
        if parent in children:
            children[parent].append(n)

    def branches(root, limit):
        for child in children[root]:
            yield [child]
            if limit > 1:
                for tail in branches(child, limit - 1):
                    yield [child, *tail]

    floor = min(v[2] for v in p.values())

    def best_pair(root, legs):
        # Compare sibling chains in a common coordinate system, including depth.
        best, score = None, 0
        paths = [b for b in branches(root, 4) if len(b) >= 3]
        for a, b in combinations(paths, 2):
            if a[0] == b[0] or len(a) != len(b):
                continue
            u, v = (np.array([p[n] - p[root] for n in path]) for path in (a, b))
            if u[2, 0] * v[2, 0] >= 0:
                continue
            mismatch = np.linalg.norm(u * [-1, 1, 1] - v, axis=1).mean()
            if legs:
                drop = -u[2, 2] - v[2, 2]
                if min(u[0, 2] - u[1, 2], v[0, 2] - v[1, 2]) <= 0:
                    continue
                # A stocky character can have longer arms than legs. Prefer
                # ankles near the ground even when the elbows drop farther.
                clearance = p[a[2]][2] + p[b[2]][2] - 2 * floor
                value = drop * (1.15 if len(a) == 4 else 1) - clearance
            else:
                reach = abs(u[-1, 0]) + abs(v[-1, 0])
                # Two long links end at the wrist. Avoid following fingers.
                links = np.linalg.norm(np.diff(u, axis=0), axis=1)
                value = reach + 2 * min(links[-2:])
            value -= 2 * mismatch
            if value > score:
                best, score = ((a, b) if u[2, 0] * left_sign > 0 else (b, a)), value
        return score, best

    forks = [n for n in parents if len(children[n]) >= 2]
    pelvis = [n for n in forks if any(p[c][2] > p[n][2] for c in children[n])]
    if not forks:
        return result
    hips = result.get("Hips") or max(pelvis or forks, key=lambda n: best_pair(n, True)[0])
    _, legs = best_pair(hips, True)
    if not legs:
        return result
    # In right-handed Z-up space, anatomical left is up x forward.
    # Only trust two agreeing toes. Never relabel a named limb.
    if infer_side and not any(k.startswith(("Left", "Right")) for k in result):
        if all(len(path) == 4 for path in legs):
            toes = [p[path[3]] - p[path[2]] for path in legs]
            if all(t[1] < -abs(t[0]) for t in toes):
                left_sign = 1
                legs = legs[::-1]
    assign("Hips", hips)
    for side, path in zip(("Left", "Right"), legs):
        for part, n in zip(("UpLeg", "Leg", "Foot", "ToeBase"), path):
            assign(side + part, n)

    torso = [b for b in branches(hips, 12) if b[0] not in (legs[0][0], legs[1][0])]
    if not torso:
        return result

    def central_height(n):
        return p[n][2] - abs(p[n][0] - p[hips][0])

    spine = max(torso, key=lambda b: central_height(b[-1]))
    chest = max(spine, key=lambda n: best_pair(n, False)[0])
    _, arms = best_pair(chest, False)
    split = spine.index(chest) + 1 if arms else max(1, len(spine) - 2)
    for part, n in zip(("Spine", "Spine1", "Spine2"), spine[:split]):
        assign(part, n)
    for part, n in zip(("Neck", "Head") if len(spine) > split + 1 else ("Head",), spine[split:]):
        assign(part, n)
    for side, path in zip(("Left", "Right"), arms or ()):
        parts = ("Shoulder", "Arm", "ForeArm", "Hand")
        for part, n in zip(parts[-len(path):], path):
            assign(side + part, n)
    return result
