"""Retarget weighted humanoid meshes to the same bind frames used by MAVIS."""

import re

import numpy as np
from scipy.spatial.transform import Rotation

from anatomy_glb import Glb
from male_surface import bind_pose


DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
PHALANGES = ("Proximal", "Intermediate", "Distal")


def humanoid(glb):
    ext = glb.doc.get("extensions", {})
    if "VRMC_vrm" in ext:
        table = ext["VRMC_vrm"]["humanoid"]["humanBones"]
        return {k: v["node"] for k, v in table.items()}
    if "VRM" in ext:
        result = {v["bone"]: v["node"] for v in ext["VRM"]["humanoid"]["humanBones"]}
        for side in ("left", "right"):
            key = side + "Thumb"
            if key + "Intermediate" in result:
                result[key + "Metacarpal"] = result.pop(key + "Proximal")
                result[key + "Proximal"] = result.pop(key + "Intermediate")
        return result

    aliases = {k: k for k in ("hips", "spine", "chest", "neck", "head")}
    aliases.update(spine1="chest", spine2="upperChest", upperchest="upperChest")
    for side in ("left", "right"):
        for key, role in (("shoulder", "Shoulder"), ("arm", "UpperArm"), ("forearm", "LowerArm"),
                          ("hand", "Hand"), ("upleg", "UpperLeg"), ("leg", "LowerLeg"),
                          ("foot", "Foot"), ("toebase", "Toes")):
            aliases[side + key] = aliases[side + role.lower()] = side + role
        for digit in DIGITS:
            labels = ("Metacarpal", "Proximal", "Distal") if digit == "Thumb" else PHALANGES
            for i, label in enumerate(labels, 1):
                key = side + digit + label
                aliases[key.lower()] = key
                aliases[side + "hand" + digit.lower().replace("little", "pinky") + str(i)] = key
    result = {}
    for i, node in enumerate(glb.doc["nodes"]):
        name = node.get("name", "").lower().split(":")[-1]
        name = re.sub("^mixamorig[0-9]*", "", re.sub("[^a-z0-9]", "", name))
        if name in aliases:
            role = aliases[name]
            if role in result:
                raise ValueError(f"Ambiguous joint {role}. Export one avatar per file.")
            result[role] = i
    return result


def basis(primary, secondary):
    length = np.linalg.norm(primary)
    normal = np.cross(primary, secondary)
    if length < 1e-8 or np.linalg.norm(normal) < 1e-10:
        raise ValueError("Degenerate rig axes. Export in a neutral A or T pose.")
    axis = primary / length
    normal /= np.linalg.norm(normal)
    return np.column_stack((axis, np.cross(normal, axis), normal))


def registration(glb, rest):
    roles = humanoid(glb)
    chains = {}
    required = ["hips", "spine", "head"]
    for side in ("left", "right"):
        required.extend(side + name for name in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"))
        for i, digit in enumerate(DIGITS, 1):
            labels = ("Metacarpal", "Proximal", "Distal") if i == 1 else PHALANGES
            chain = [side + digit + label for label in labels]
            chains[side, i] = chain
            required.extend(chain)
    missing = [key for key in required if key not in roles]
    if missing:
        raise ValueError("Missing humanoid joints: " + ", ".join(missing[:6]) +
                         ("…" if len(missing) > 6 else ""))
    if len(set(roles[k] for k in required)) != len(required):
        raise ValueError("Each humanoid bone needs its own node.")
    source = {k: glb.world[v][:3, 3] for k, v in roles.items()}
    hip = (source["leftUpperLeg"] + source["rightUpperLeg"]) / 2
    across = source["leftUpperArm"] - source["rightUpperArm"]
    up = (source["leftUpperArm"] + source["rightUpperArm"]) / 2 - hip
    # Anatomical left is +X, posterior +Y, up +Z. Infer yaw and scale
    # from the bind skeleton, including any armature parent transforms.
    frame = basis(across, up)[:, [0, 2, 1]].T * np.array([[1], [-1], [1]])
    target = lambda name: rest.body(name).xpos
    base = (target("femur_r") + target("femur_l")) / 2
    scale = (target("humerus_r")[2] - base[2]) / np.linalg.norm(up)
    src = {k: (p - hip) @ frame.T * scale + base for k, p in source.items()}
    mapping = {}

    def bind(role, body, anchor=None, matrix=None, region=1):
        if role in roles:
            matrix = np.eye(3) if matrix is None else matrix
            anchor = src[role] if anchor is None else anchor
            mapping[roles[role]] = (body, matrix, anchor - matrix @ src[role], region)

    def segment(role, end, body, a, b, region, widths=None):
        v, u = src[end] - src[role], b - a
        lv, lu = np.linalg.norm(v), np.linalg.norm(u)
        if min(lv, lu) < 1e-5 or not .15 < lu / lv < 6:
            raise ValueError(f"Check the rest-pose length of {role}.")
        if widths is None:
            turn = Rotation.align_vectors([u / lu], [v / lv])[0].as_matrix()
        else:
            turn = basis(u, widths[1]) @ basis(v, widths[0]).T
        # Scale along the segment, retaining cross-sectional proportions.
        matrix = turn + np.outer(u / lu, v / lv) * (lu / lv - 1)
        bind(role, body, a, matrix, region)
        return turn

    for role, body in (("hips", "sacrum"), ("spine", "lumbar1"), ("chest", "torso"),
                       ("upperChest", "torso"), ("neck", "neck"), ("head", "head")):
        bind(role, body, region=0 if role in ("neck", "head") else 1)

    for side, tag in (("left", "_l"), ("right", "_r")):
        def xyz(name):
            return target(name + tag)

        bind(side + "Shoulder", "clavicle" + tag, region=2)
        for first, second, body, start, end, region in (
            ("UpperLeg", "LowerLeg", "femur", "femur", "tibia", 3),
            ("LowerLeg", "Foot", "tibia", "tibia", "talus", 3),
            ("UpperArm", "LowerArm", "humerus", "humerus", "ulna", 2),
            ("LowerArm", "Hand", "ulna", "ulna", "lunate", 2),
        ):
            segment(side + first, side + second, body + tag, xyz(start), xyz(end), region)
        bind(side + "Foot", "calcn" + tag, xyz("talus"), region=3)
        bind(side + "Toes", "calcn" + tag, xyz("talus") + src.get(side + "Toes", 0) - src[side + "Foot"], region=3)
        widths = (src[chains[side, 2][0]] - src[chains[side, 5][0]], xyz("2proxph") - xyz("5proxph"))
        palm = segment(side + "Hand", chains[side, 3][0], "lunate" + tag,
                       xyz("lunate"), xyz("3proxph"), 2, widths)
        for digit in range(1, 6):
            chain = chains[side, digit]
            bodies = (("firstmc", "proximal_thumb", "distal_thumb") if digit == 1 else
                      (f"{digit}proxph", f"midph{digit}", f"distph{digit}"))
            for j in range(2):
                turn = segment(chain[j], chain[j+1], bodies[j] + tag, xyz(bodies[j]), xyz(bodies[j+1]),
                               2, widths if digit != 1 else None)
            bind(chain[2], bodies[2] + tag, xyz(bodies[2]), turn, 2)
    return mapping, frame * scale, base - frame @ hip * scale


def import_avatar(data, model, pack):
    """Fit a surface from the original file for the current MyoSim rig."""
    glb = Glb(data)
    rest = bind_pose(model)
    mapping, rotation, translation = registration(glb, rest)
    names = sorted({row[0] for row in mapping.values()})
    transforms = np.zeros((len(glb.world), 3, 4))
    tracks = np.full(len(transforms), -1)
    regions = np.zeros(len(transforms))
    for node in glb.world:
        parent = node
        while parent not in mapping and parent in glb.parents:
            parent = glb.parents[parent]
        if parent not in mapping:
            continue
        name, matrix, offset, regions[node] = mapping[parent]
        tracks[node] = names.index(name)
        transforms[node, :, :3], transforms[node, :, 3] = matrix, offset
    blocks = []
    offset = 0
    for points, faces, joints, weights, uv in glb.primitives():
        points = points @ rotation.T + translation
        fitted = np.zeros_like(points)
        bone = tracks[joints]
        if np.any((bone < 0) & (weights > 0)):
            raise ValueError("A weighted bone is outside the humanoid hierarchy.")
        bone[bone < 0] = 0
        for k in range(4):
            matrices = transforms[joints[:, k]]
            fitted += weights[:, k, None] * (np.einsum("nij,nj->ni", matrices[:, :, :3], points)
                                            + matrices[:, :, 3])
        if not np.isfinite(fitted).all() or np.abs(fitted).max() > 10:
            raise ValueError("Check the avatar units and inverse bind matrices.")
        region = regions[joints[np.arange(len(points)), weights.argmax(1)]]
        blocks.append((fitted, faces + offset, bone, weights, region, uv))
        offset += len(points)
    if not blocks:
        raise ValueError("No skinned mesh found. Export the humanoid and its armature together.")
    points, faces, bone, weights, region, uv = map(np.concatenate, zip(*blocks))
    used = set(bone[weights > 0])
    missing = [name for i, name in enumerate(names) if i not in used and
               name not in ("neck", "lumbar1", "torso", "sacrum", "clavicle_r", "clavicle_l")]
    if missing:
        raise ValueError("No skin weights for " + ", ".join(missing[:5]))
    ids = [model.body(name).id for name in names]
    inv = np.repeat(np.eye(4)[None], len(ids), axis=0)
    inv[:, :3, :3] = rest.xmat[ids].reshape(-1, 3, 3).transpose(0, 2, 1)
    inv[:, :3, 3] = -np.einsum("bij,bj->bi", inv[:, :3, :3], rest.xpos[ids]) * 1000
    return dict(profile="imported-humanoid", tracks=["skin/" + name for name in names],
                faces=pack(faces), restPoints=pack(points * 1000), bone=pack(bone), weight=pack(weights),
                inverseFrames=pack(inv.transpose(0, 2, 1)), regions=pack(region), material=pack(uv),
                materials=glb.materials, images=glb.images)
