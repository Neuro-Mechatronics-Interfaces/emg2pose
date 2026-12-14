"""Fit the local MyoVerse avatar's continuous surface to MyoSim body frames."""

import json
from pathlib import Path
import struct

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_AVATAR = (Path(__file__).resolve().parents[2]
                  / "myoverse_app/app/assets/web/avatar.glb")
TO_MODEL = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def read_avatar(path):
    """Read the known single-mesh glTF rig and its vertex weights."""
    glb = path.read_bytes()
    magic, version, total, json_size, json_kind = struct.unpack_from("<4sIII4s", glb)
    binary_size, binary_kind = struct.unpack_from("<I4s", glb, 20 + json_size)
    if ((magic, version, total, json_kind, binary_kind) != (b"glTF", 2, len(glb), b"JSON", b"BIN\0")
            or 28 + json_size + binary_size != total):
        raise ValueError("Expected a local glTF 2.0 binary avatar")
    document = json.loads(glb[20:20 + json_size])
    blob = memoryview(glb)[28 + json_size:]
    primitive, = document["meshes"][0]["primitives"]
    skin, = document["skins"]

    def values(accessor):
        access = document["accessors"][accessor]
        view = document["bufferViews"][access["bufferView"]]
        dtype = {5121: "u1", 5123: "<u2", 5126: "<f4"}[access["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[access["type"]]
        if view.get("byteStride") or access.get("sparse") or view["buffer"] != 0:
            raise ValueError("The avatar needs packed, embedded skin data")
        start = view.get("byteOffset", 0) + access.get("byteOffset", 0)
        return np.frombuffer(blob, dtype=dtype, count=width * access["count"], offset=start).reshape(-1, width)

    attributes = primitive["attributes"]
    bind = np.linalg.inv(values(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1))
    names = [document["nodes"][node]["name"] for node in skin["joints"]]
    positions = values(attributes["POSITION"]) @ TO_MODEL.T
    origins = bind[:, :3, 3] @ TO_MODEL.T
    indices = values(primitive["indices"]).reshape(-1, 3)
    joints, weights = (values(attributes[key]) for key in ("JOINTS_0", "WEIGHTS_0"))
    if (not np.isfinite(positions).all() or not np.isfinite(origins).all()
            or not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(axis=1) <= 0).any()
            or joints.max() >= len(names) or indices.max() >= len(positions)):
        raise ValueError("Invalid avatar vertices or skin weights")
    return positions, indices, joints, weights / weights.sum(axis=1, keepdims=True), dict(zip(names, origins))


def basis(direction, across):
    axis = direction / np.linalg.norm(direction)
    cross = across - axis * (axis @ across)
    cross /= np.linalg.norm(cross)
    return np.column_stack((axis, cross, np.cross(axis, cross)))


def smooth_surface(vertices, faces, weights):
    """Weld export seams and apply one Loop subdivision to the bound surface."""
    _, first, seam = np.unique(np.round(vertices, 7), axis=0, return_index=True, return_inverse=True)
    faces = seam[faces]
    nondegenerate = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    faces = faces[nondegenerate]
    payload = np.column_stack((vertices[first], np.zeros((len(first), weights.shape[1]))))
    np.add.at(payload[:, 3:], seam, weights)
    payload[:, 3:] /= np.bincount(seam)[:, None]

    # Each edge stores its endpoints and the opposite corner(s) of the incident faces.
    edge_faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [1, 2, 0]], faces[:, [2, 0, 1]]])
    edges, edge_id, edge_count = np.unique(
        np.sort(edge_faces[:, :2], axis=1), axis=0, return_inverse=True, return_counts=True)
    a, b = edges.T
    neighbors = np.zeros_like(payload)
    np.add.at(neighbors, a, payload[b])
    np.add.at(neighbors, b, payload[a])
    degree = np.bincount(edges.ravel(), minlength=len(payload))
    angle = 2 * np.pi / np.maximum(degree, 1)
    beta = (5 / 8 - (3 / 8 + np.cos(angle) / 4) ** 2) / np.maximum(degree, 1)
    inner = (1 - beta * degree)[:, None] * payload + beta[:, None] * neighbors
    boundary_edges = edges[edge_count == 1]
    left, right = boundary_edges.T
    border_sum = np.zeros_like(payload)
    np.add.at(border_sum, left, payload[right])
    np.add.at(border_sum, right, payload[left])
    border = np.bincount(boundary_edges.ravel(), minlength=len(payload)) == 2
    inner[border] = .75 * payload[border] + .125 * border_sum[border]

    opposite = np.zeros((len(edges), payload.shape[1]))
    np.add.at(opposite, edge_id, payload[edge_faces[:, 2]])
    split = .5 * (payload[a] + payload[b])
    manifold = edge_count == 2
    split[manifold] = .75 * split[manifold] + .125 * opposite[manifold]
    ab, bc, ca = edge_id.reshape(3, -1) + len(payload)
    va, vb, vc = faces.T
    refined = np.column_stack((
        va, ab, ca, vb, bc, ab, vc, ca, bc, ab, bc, ca,
    )).reshape(-1, 3)
    result = np.concatenate((inner, split))
    return result[:, :3], refined, result[:, 3:]


def fit_arm_contour(vertices, weights, model, rest, body_index):
    """Set minimum soft-tissue clearance around the upper arm and forearm."""
    adjustment = np.zeros_like(vertices)
    total = np.zeros(len(vertices))
    for side in ("r", "l"):
        humerus, ulna, hand = (
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"{name}_{side}")
            for name in ("humerus", "ulna", "lunate")
        )
        if humerus not in body_index or ulna not in body_index:
            continue
        for start, end, profile in (
            (humerus, ulna, [.047, .053, .048, .041, .035]),
            (ulna, hand, [.037, .043, .038, .029, .021]),
        ):
            segment = rest.xpos[end] - rest.xpos[start]
            length = np.linalg.norm(segment)
            axis = segment / length
            delta = vertices - rest.xpos[start]
            axial = delta @ axis
            radial = delta - np.clip(axial, -.02, length + .005)[:, None] * axis
            radius = np.linalg.norm(radial, axis=1)
            target = np.interp(axial / length, np.linspace(0., 1., len(profile)), profile)
            clearance = np.maximum(target - radius, 0)
            share = np.clip((weights[:, body_index[start]] - .14) / .60, 0., 1.)
            share = share * share * (3 - 2 * share)
            adjustment += np.divide(clearance * share, radius, out=np.zeros_like(radius), where=radius > 1e-6
                                    )[:, None] * radial
            total += share
    return vertices + adjustment / np.maximum(1., total)[:, None]


def blend_forearm_twist(vertices, weights, model, rest, bind_bodies):
    """Share forearm skin rotation between the ulna and the rotating radius."""
    for side in ("r", "l"):
        ulna, radius, wrist = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"{name}_{side}")
                              for name in ("ulna", "radius", "lunate")]
        if ulna not in bind_bodies or min(radius, wrist) < 0:
            continue
        axis = rest.xpos[wrist] - rest.xpos[ulna]
        station = np.clip((vertices - rest.xpos[ulna]) @ axis / (axis @ axis), 0., 1.)
        spin = (.10 + .82 * station) * weights[:, bind_bodies.index(ulna)]
        weights[:, bind_bodies.index(ulna)] -= spin
        bind_bodies.append(radius)
        weights = np.column_stack((weights, spin))
    return weights


def avatar_surface(vertices, weights, model, bind_bodies, profile):
    """Adjust the outer silhouette while retaining the registered joint anchors."""
    groups = {model.body(id).name: weights[:, i] for i, id in enumerate(bind_bodies)}
    torso = sum(groups.get(name, 0.) for name in ("torso", "clavicle_r", "clavicle_l", "lumbar1"))
    neck = groups.get("neck", 0.)
    head = groups.get("head", 0.)
    x, y, z = vertices.T.copy()
    shoulder = np.exp(-((z - 1.475) / .075) ** 2)
    chest = np.exp(-((z - 1.365) / .072) ** 2)
    anterior = np.maximum(.075 - y, 0.)
    jaw = np.exp(-((z - 1.626) / .04) ** 2)
    if profile == "male":
        vertices[:, 0] = x * (1. + torso * (.085 * shoulder + .03 * chest) + .09 * neck + .12 * head * jaw)
        vertices[:, 1] = y + .19 * torso * chest * anterior - .035 * neck * anterior
    else:
        waist = np.exp(-((z - 1.20) / .085) ** 2)
        vertices[:, 0] = x * (1. + torso * (.035 * shoulder - .065 * waist) - .04 * neck - .04 * head * jaw)
        vertices[:, 1] = y - .05 * torso * chest * anterior
    return vertices


def bone_cloud(model, rest, names):
    vertices = []
    for i in range(model.ngeom):
        if model.geom(i).name not in names or model.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[i]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[start:start + count]
        vertices.append(local @ rest.geom_xmat[i].reshape(3, 3).T + rest.geom_xpos[i])
    return np.concatenate(vertices) if vertices else None


def fit_head_to_skull(vertices, weights, model, rest, body_index):
    """Use mesh bounds from the actual skull and mandible in the skin frame."""
    head = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "head")
    if head not in body_index:
        return vertices
    skull = bone_cloud(model, rest, ("hat_skull", "hat_jaw"))
    if skull is None:
        return vertices
    influence = weights[:, body_index[head]]
    full = influence >= .90
    current = np.quantile(vertices[full], [.025, .975], axis=0)
    bounds = np.quantile(skull, [.005, .995], axis=0)
    # Scalp, ears, and nose are wider and more anterior than the bone surface.
    bounds[0] -= [.012, .014, .005]
    bounds[1] += [.012, .007, .009]
    scale = np.clip((bounds[1] - bounds[0]) / (current[1] - current[0]), .68, 1.30)
    adjusted = bounds.mean(0) + (vertices - current.mean(0)) * scale
    return vertices + influence[:, None] ** 2 * (adjusted - vertices)


def fit_torso_to_bones(vertices, weights, model, rest, body_index):
    """Bring the neck and lower torso skin around their actual bone meshes."""
    for body, meshes, clearance in (
        ("sacrum", ("sacrum_geom_1",), .012),
        ("neck", ("hat_cervical",), .009),
    ):
        id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
        if id not in body_index:
            continue
        share = weights[:, body_index[id]]
        own = share > .65
        if not own.any():
            continue
        cloud = bone_cloud(model, rest, meshes)
        if cloud is None:
            continue
        current = np.quantile(vertices[own], [.025, .975], axis=0)
        bone_bounds = np.array([cloud.min(axis=0), cloud.max(axis=0)])
        target = current.copy()
        if body == "sacrum":
            target[0, 2] = min(current[0, 2], bone_bounds[0, 2] - clearance)
        else:
            target[1, 1] = max(current[1, 1], bone_bounds[1, 1] + clearance)
        scale = (target[1] - target[0]) / (current[1] - current[0])
        moved = target[1] + (vertices - current[1]) * scale
        vertices += share[:, None] ** 1.4 * (moved - vertices)
    return vertices


def fit_finger_tips(vertices, weights, model, rest, body_index):
    """Place each skin fingertip just over its native phalanx tip site."""
    for side in ("r", "l"):
        distal = ("distal_thumb", "distph2", "distph3", "distph4", "distph5")
        for part, site in zip(distal, ("THtip", "IFtip", "MFtip", "RFtip", "LFtip"), strict=True):
            id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"{part}_{side}")
            tip_site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, f"{site}_{side}")
            if id not in body_index or tip_site < 0:
                continue
            influence = weights[:, body_index[id]]
            strong = influence > .65
            if not strong.any():
                continue
            ray = rest.site_xpos[tip_site] - rest.xpos[id]
            length = np.linalg.norm(ray)
            if length < 1e-4:
                continue
            direction = ray / length
            station = (vertices - rest.xpos[id]) @ direction
            skin_end = np.percentile(station[strong], 97)
            shift = np.clip(length + .0025 - skin_end, -.012, .016)
            tip_share = np.clip(station / max(skin_end, .003), 0., 1.) ** 1.5
            vertices += (influence * tip_share * shift)[:, None] * direction
    return vertices


def fit_skin(model, path, pack, *, arms_only=False, sleeve=None, profile="male", variants=False):
    """Bind a generic skin to the head, torso, arms, and fingers in millimetres."""
    positions, faces, joints, weights, origins = read_avatar(path)
    rest = mj.MjData(model)
    mj.mj_forward(model, rest)
    mapped = {}

    def bind(name, body, target=None, direction=None, source_end=None,
             across=None, source_across=None, scale=.245):
        id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
        if id < 0:
            return
        target = rest.xpos[id] if target is None else np.asarray(target)
        transform = np.eye(3) * scale
        if direction is not None:
            source = origins[source_end] - origins[name]
            if across is None:
                rotation, _ = Rotation.align_vectors([direction / np.linalg.norm(direction)],
                                                     [source / np.linalg.norm(source)])
                source_basis = basis(source, np.eye(3)[np.argmin(np.abs(source))])
                destination_basis = rotation.as_matrix() @ source_basis
            else:
                source_basis = basis(source, source_across)
                destination_basis = basis(direction, across)
            transform = destination_basis @ np.diag(
                [np.linalg.norm(direction) / np.linalg.norm(source), scale, scale]) @ source_basis.T
        mapped[name] = (id, target, transform)

    if not arms_only:
        bind("hips", "sacrum", (0, .070, 1.018), (0, 0, .20), "spine", scale=.275)
        bind("spine", "lumbar1", (0, .070, 1.218), (0, .01, .121), "chest", scale=.27)
        bind("chest", "torso", (0, .080, 1.339), (0, .02, .195), "neck", scale=.28)
        bind("neck", "neck", (0, .100, 1.534), (0, .005, .081), "head", scale=.255)
        bind("head", "head", (0, .105, 1.615), scale=.256)

    for side in ("r", "l"):
        def body(name):
            return f"{name}_{side}"

        def node(name):
            return f"{name}.{side.upper()}"

        def xyz(name):
            return rest.xpos[model.body(body(name)).id]

        if mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body("humerus")) < 0:
            continue
        if not arms_only:
            bind(node("shoulder"), body("clavicle"), xyz("clavicle"),
                 xyz("humerus") - xyz("clavicle"), node("upper_arm"))
        fingers = ("index", "middle", "ring", "pinky")
        anchors = ("humerus", "ulna", "lunate", "3proxph")
        nodes = ("upper_arm", "forearm", "hand", "f_middle.01")
        source_width = origins[node("f_index.01")] - origins[node("f_pinky.01")]
        target_width = xyz("2proxph") - xyz("5proxph")
        for i, name in enumerate(nodes[:-1]):
            bind(node(name), body(anchors[i]), direction=xyz(anchors[i + 1]) - xyz(anchors[i]),
                 source_end=node(nodes[i + 1]), across=target_width if i == 2 else None,
                 source_across=source_width if i == 2 else None, scale=(.23, .27, .242)[i])
        for digit, label in enumerate(fingers, 2):
            bones = (f"{digit}proxph", f"midph{digit}", f"distph{digit}")
            names = tuple(node(f"f_{label}.{i:02d}") for i in range(1, 4))
            bind(node(f"palm.{digit - 1:02d}"), body("lunate"),
                 target=xyz("lunate") + .53 * (xyz(bones[0]) - xyz("lunate")),
                 direction=.47 * (xyz(bones[0]) - xyz("lunate")), source_end=names[0],
                 across=target_width, source_across=source_width, scale=.21)
            for i, name in enumerate(names):
                if i < 2:
                    bind(name, body(bones[i]), direction=xyz(bones[i + 1]) - xyz(bones[i]),
                         source_end=names[i + 1], across=target_width, source_across=source_width, scale=.215)
                else:
                    _, _, transform = mapped[names[i - 1]]
                    mapped[name] = (model.body(body(bones[i])).id, xyz(bones[i]), .94 * transform)
        thumb = ("firstmc", "proximal_thumb", "distal_thumb")
        names = tuple(node(f"thumb.{i:02d}") for i in range(1, 4))
        for i in range(2):
            bind(names[i], body(thumb[i]), direction=xyz(thumb[i + 1]) - xyz(thumb[i]),
                 source_end=names[i + 1], scale=.22)
        mapped[names[2]] = (model.body(body(thumb[2])).id, xyz(thumb[2]), .86 * mapped[names[1]][2])

    names = list(origins)
    # The proximal edge of an untracked arm follows the torso in a one-arm scene.
    # Keep just the shoulder junction so the skin has a clean cutaway boundary.
    if not arms_only:
        for side in ("L", "R"):
            if f"upper_arm.{side}" not in mapped:
                id, _, transform = mapped["chest"]
                shoulder = f"shoulder.{side}"
                target = mapped["chest"][1] + (origins[shoulder] - origins["chest"]) @ transform.T
                mapped[shoulder] = (id, target, transform)
    usable = np.array([name in mapped for name in names])
    support = np.sum(weights * usable[joints], axis=1)
    faces = faces[(support[faces] >= .62).all(axis=1)]
    used, remapped = np.unique(faces, return_inverse=True)
    positions, joints, weights = positions[used], joints[used], weights[used]
    weights = weights * usable[joints]
    weights /= weights.sum(axis=1, keepdims=True)
    bind_bodies = sorted({mapped[names[i]][0] for i in np.unique(joints[weights > 0])})
    body_index = {i: j for j, i in enumerate(bind_bodies)}
    fitted = np.zeros_like(positions)
    skin_weights = np.zeros((len(positions), len(bind_bodies)))
    for index in np.unique(joints[weights > 0]):
        row, column = np.where((joints == index) & (weights > 0))
        name = names[index]
        id, target, transform = mapped[name]
        vertex = (positions[row] - origins[name]) @ transform.T + target
        np.add.at(fitted, row, vertex * weights[row, column, None])
        np.add.at(skin_weights[:, body_index[id]], row, weights[row, column])
    fitted, faces, skin_weights = smooth_surface(fitted, remapped.reshape(-1, 3), skin_weights)
    fitted = fit_arm_contour(fitted, skin_weights, model, rest, body_index)
    fitted = fit_finger_tips(fitted, skin_weights, model, rest, body_index)
    if not arms_only:
        fitted = fit_head_to_skull(fitted, skin_weights, model, rest, body_index)
        fitted = fit_torso_to_bones(fitted, skin_weights, model, rest, body_index)
    skin_weights = blend_forearm_twist(fitted, skin_weights, model, rest, bind_bodies)
    bone = np.argsort(-skin_weights, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(skin_weights, bone, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    ids = np.asarray(bind_bodies)[bone]
    body_tracks = {f"skin/{model.body(id).name}": id for id in bind_bodies}
    rest_frames = rest.xmat[ids].reshape(*ids.shape, 3, 3)

    inverse_frames = np.repeat(np.eye(4)[None], len(bind_bodies), axis=0)
    inverse_rotation = rest.xmat[bind_bodies].reshape(-1, 3, 3).transpose(0, 2, 1)
    inverse_frames[:, :3, :3] = inverse_rotation
    inverse_frames[:, :3, 3] = -np.einsum("bij,bj->bi", inverse_rotation, rest.xpos[bind_bodies]) * 1000

    def bind_surface(form):
        vertices = fitted
        if not arms_only:
            vertices = avatar_surface(fitted.copy(), skin_weights, model, bind_bodies, form)
        local = np.einsum("vbi,vbij->vbj", vertices[:, None] - rest.xpos[ids], rest_frames) * 1000
        return dict(local=pack(local), restPoints=pack(vertices * 1000))

    skin = dict(tracks=list(body_tracks), faces=pack(faces.ravel()), **bind_surface(profile),
                inverseFrames=pack(inverse_frames.transpose(0, 2, 1)), bone=pack(bone), weight=pack(weights))
    if not arms_only and variants:
        other = "female" if profile == "male" else "male"
        skin["alternate"] = dict(profile=other, **bind_surface(other))
    if sleeve is not None:
        from anatomy_sleeve import cast_sleeve

        forearm = [bind_bodies.index(model.body(f"{name}_r").id) for name in ("ulna", "radius")]
        skin["sleeve"] = cast_sleeve(model, fitted * 1000, faces, skin_weights[:, forearm].sum(1), sleeve, pack)
    return skin, body_tracks
