"""Bind the MakeHuman adult male surface to MyoSim 0.2.5."""

import json

import mujoco as mj
import numpy as np

from anatomy_skin import blend_forearm_twist, smooth_surface
from anatomy_registration import align_surface
from anatomy_viewer import apply_joint_couplings


def triangles(lines):
    quads = np.array([[int(x.split("/")[0]) - 1 for x in line.split()[1:]]
                      for line in lines if line.startswith("f ")])
    return quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def male_mesh(root):
    obj = (root / "base.obj").read_text(encoding="utf8")
    vertices = np.array([line.split()[1:] for line in obj.splitlines() if line.startswith("v ")], float)
    faces = triangles(obj.split("g body\n", 1)[1].split("\ng ", 1)[0].splitlines())
    for name in ("african", "asian", "caucasian", "universal"):
        suffix = "-maxmuscle-averageweight" if name == "universal" else ""
        delta = np.loadtxt(root / f"{name}-male-young{suffix}.target", encoding="utf8")
        vertices[delta[:, 0].astype(int)] += delta[:, 1:] * (.35 if suffix else 1 / 3)
    # MakeHuman decimetres, Y up, +Z anterior -> MyoSim metres, Z up, -Y anterior.
    vertices = vertices[:, [0, 2, 1]] * [.1, -.1, .1]
    rig = json.loads((root / "default.mhskel").read_text(encoding="utf8"))
    weights = json.loads((root / "default_weights.mhw").read_text(encoding="utf8"))["weights"]
    origins = {name: vertices[rig["joints"][bone["head"]]].mean(0)
               for name, bone in rig["bones"].items()}
    eyes = (root / "low-poly.mhclo").read_text(encoding="utf8").split("verts 0")[1]
    eye_faces = triangles((root / "low-poly.obj").read_text(encoding="utf8").splitlines())
    return vertices, faces, weights, origins, np.array(eyes.split(), int)[eye_faces]


def bind_pose(model):
    data = mj.MjData(model)
    # Symmetric A pose in radians, fitted to the pinned mesh's shoulder-elbow,
    # elbow-wrist, wrist-middle MCP and index-little MCP unit directions.
    angles = dict(elv_angle=-.103405, shoulder_elv=.763469, shoulder_rot=.105190,
                  elbow_flexion=.750771, pro_sup=.187301, deviation=.121750, flexion=-.014941)
    for side in ("r", "l"):
        for joint, angle in angles.items():
            data.joint(f"{joint}_{side}").qpos[0] = angle
    apply_joint_couplings(model, data.qpos)
    mj.mj_forward(model, data)
    return data


def register(model, rest, vertices, faces, weights, origins, eyes):
    # One continuous mapping from waist to crown. Neck body origins in MyoSim
    # are not anatomical surface landmarks. Never stretch the neck to those origins.
    torso = vertices * [.96, .96, .90] + [0, .131, .98]
    torso[:, 1] += .026 * np.clip((vertices[:, 2] - .56) / .14, 0, 1)
    torso += rest.body("sacrum").xpos - [0, 0, 1]
    full = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis") >= 0
    mapped = {}
    for side in ("r", "l"):
        tag = "." + side.upper()

        def segment(keys, body, start, end=None, next_body=None):
            source = origins[start + tag]
            dest = rest.body(body + "_" + side).xpos
            points = (vertices - source) * .94 + dest
            if end:
                axis = origins[end + tag] - source
                offset = rest.body(next_body + "_" + side).xpos - dest - .94 * axis
                points += np.outer((vertices - source) @ axis / (axis @ axis), offset)
            for key in keys:
                mapped[key + tag] = (body + "_" + side, points)

        segment(["upperarm01", "upperarm02"], "humerus", "upperarm01", "lowerarm01", "ulna")
        segment(["lowerarm01", "lowerarm02"], "ulna", "lowerarm01", "wrist", "lunate")
        segment(["wrist"] + [f"metacarpal{i}" for i in range(1, 5)],
                "lunate", "wrist", "finger3-1", "3proxph")
        for finger in range(1, 6):
            bones = (["firstmc", "proximal_thumb", "distal_thumb"] if finger == 1 else
                     [f"{finger}proxph", f"midph{finger}", f"distph{finger}"])
            for i, bone in enumerate(bones, 1):
                name = f"finger{finger}-{i}"
                if i < 3:
                    segment([name], bone, name, f"finger{finger}-{i+1}", bones[i])
                else:
                    segment([name], bone, name)
        for key in ("clavicle", "shoulder01"):
            mapped[key + tag] = ("clavicle_" + side, torso)
        if full:
            segment(["upperleg01", "upperleg02"], "femur", "upperleg01", "lowerleg01", "tibia")
            segment(["lowerleg01", "lowerleg02"], "tibia", "lowerleg01", "foot", "talus")
            segment(["foot"] + [k[:-2] for k in weights if k.startswith("toe") and k.endswith(tag)],
                    "calcn", "foot")

    names = sorted({"torso", "head", "neck", "sacrum", "lumbar1"} | {b for b, _ in mapped.values()})
    ids = [model.body(name).id for name in names]
    fitted = np.zeros_like(vertices)
    influence = np.zeros((len(vertices), len(ids)))
    for key, pairs in weights.items():
        if not pairs:
            continue
        index, share = np.asarray(pairs).T
        index = index.astype(int)
        body = "head"
        if key.startswith("neck"):
            body = "neck"
        elif key.startswith(("spine", "breast")):
            body = "lumbar1" if key in ("spine03", "spine04", "spine05") else "torso"
        elif key.startswith(("pelvis", "root", "upperleg")):
            body = "sacrum"
        body, points = mapped.get(key, (body, torso))
        fitted[index] += points[index] * share[:, None]
        influence[index, names.index(body)] += share

    eye_ids = np.unique(eyes)
    fitted[eye_ids] = torso[eye_ids]
    influence[eye_ids] = 0
    influence[eye_ids, names.index("head")] = 1
    # Keep hands below waist height by cutting only the central trunk in A pose.
    trunk = np.abs(vertices[:, 0]) < .35
    if not full:
        faces = faces[(~trunk | (vertices[:, 2] >= .13))[faces].all(1)]
    used, indices = np.unique(np.vstack((faces, eyes)), return_inverse=True)
    total = influence[used].sum(1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Unbound MakeHuman vertices")
    fitted = fitted[used] / total
    influence = influence[used] / total
    if not full:
        fitted[trunk[used], 2] = np.maximum(fitted[trunk[used], 2], 1.155)
    fitted, faces, influence = smooth_surface(fitted, indices.reshape(-1, 3), influence)
    # Loop subdivision emits four child triangles per input face, in order.
    eye_vertices = np.unique(faces[-4 * len(eyes):])
    influence = blend_forearm_twist(fitted, influence, model, rest, ids)
    return fitted, faces, influence, ids, eye_vertices


def fit_male(model, root, pack):
    rest = bind_pose(model)
    points, faces, influence, ids, eye_vertices = register(model, rest, *male_mesh(root))
    bone = np.argsort(-influence, axis=1, kind="stable")[:, :4]
    weight = np.take_along_axis(influence, bone, axis=1)
    weight /= weight.sum(1, keepdims=True)
    frames = rest.xmat[ids].reshape(-1, 3, 3).transpose(0, 2, 1)
    inverse = np.repeat(np.eye(4)[None], len(ids), axis=0)
    inverse[:, :3, :3] = frames
    inverse[:, :3, 3] = -np.einsum("bij,bj->bi", frames, rest.xpos[ids]) * 1000
    bindings = {f"skin/{model.body(i).name}": i for i in ids}
    # Material coordinates stay in the bind frame even as the garment moves.
    reference = points - rest.body("sacrum").xpos + [0, 0, 1]
    region = np.where(reference[:, 2] > 1.57, 0, np.where(abs(reference[:, 0]) > .16, 2,
                      np.where(reference[:, 2] < 1.125, 3, 1)))
    # Classify the wrist and fingers separately from the shorts at hip height.
    region[(reference[:, 2] < 1.125) & (abs(reference[:, 0]) < .35)] = 3
    reference[eye_vertices, 1] += 10  # Separate material tile for eyes.
    # Keep garment UVs, eye locations and region cuts in the source surface frame.
    points = align_surface(model, rest, points, influence, ids, faces)
    skin = dict(profile="makehuman-male-v1", tracks=list(bindings), faces=pack(faces),
                material=pack(reference * 1000), regions=pack(region),
                restPoints=pack(points * 1000), weight=pack(weight), bone=pack(bone),
                inverseFrames=pack(inverse.transpose(0, 2, 1)))
    return skin, bindings
