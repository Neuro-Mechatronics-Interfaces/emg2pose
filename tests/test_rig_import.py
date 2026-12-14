"""Synthetic rig and mesh. No exported models or participant data are required."""

import json
from pathlib import Path
import struct

import numpy as np
import pytest


def humanoid_file(vrm=False, omit=None):
    # Centimetres under a scaled parent, Y up. Every bone has an independent
    # weighted test surface so left/right and finger mapping can be inspected.
    bones = []

    def add(name, a, b, radius, role=None):
        if name != omit:
            bones.append((name, np.array(a, float), np.array(b, float), radius, role or name))

    add("Hips", [0, 92, 0], [0, 106, 0], 13, "hips")
    add("Spine", [0, 106, 0], [0, 125, 0], 12, "spine")
    add("Spine1", [0, 125, 0], [0, 148, 0], 15, "chest")
    add("Neck", [0, 148, 0], [0, 158, 0], 5, "neck")
    add("Head", [0, 158, 0], [0, 177, 0], 9, "head")
    for side, sign in (("Left", 1), ("Right", -1)):
        def segment(label, role, a, b, r):
            add(side + label, np.array(a) * [sign, 1, 1], np.array(b) * [sign, 1, 1], r,
                side.lower() + role)

        segment("UpLeg", "UpperLeg", [8, 92, 0], [8, 51, 0], 7)
        segment("Leg", "LowerLeg", [8, 51, 0], [8, 11, 0], 5)
        segment("Foot", "Foot", [8, 11, 0], [8, 7, 17], 5)
        segment("Shoulder", "Shoulder", [3, 148, 0], [17, 148, 0], 4)
        segment("Arm", "UpperArm", [17, 148, 0], [47, 148, 0], 5)
        segment("ForeArm", "LowerArm", [47, 148, 0], [73, 148, 0], 4)
        segment("Hand", "Hand", [73, 148, 0], [82, 148, 0], 3.5)
        for i, digit in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
            labels = ("Metacarpal", "Proximal", "Distal") if not i else ("Proximal", "Intermediate", "Distal")
            for j, label in enumerate(labels):
                x = (75 if not i else 82) + 3*j
                z = 5 - 2*i
                segment("Hand" + digit + str(j+1), digit.replace("Pinky", "Little") + label,
                        [x, 148, z], [x+3, 148, z], .85)

    nodes, vertices, indices, joint_ids, matrices = [], [], [], [], []
    for i, (name, a, b, radius, role) in enumerate(bones):
        nodes.append(dict(name="node" + str(i) if vrm else "mixamorig:" + name, translation=a.tolist()))
        inv = np.eye(4)
        inv[:3, 3] = -a
        matrices.append(inv.T)
        axis = (b-a) / np.linalg.norm(b-a)
        u = np.cross(axis, [0, 0, 1])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        start = len(vertices)
        for h in range(5):
            for k in range(12):
                angle = k * np.pi / 6
                ring = (.05, .94, 1., .94, .05)[h] * radius
                vertices.append(a + (b-a) * h/4 + ring * (u*np.cos(angle) + v*np.sin(angle)))
                joint_ids.append([i, 0, 0, 0])
                if h:
                    p, q = start + 12*h + k, start + 12*h + (k+1) % 12
                    indices.extend([p-12, q-12, p, q-12, q, p])
    ids = list(range(len(nodes)))
    nodes.extend([dict(children=ids, scale=[.01]*3), dict(mesh=0, skin=0, scale=[.01]*3)])
    accessors, views, blob = [], [], bytearray()

    def put(array, kind, code=5126):
        data = np.asarray(array, {5126:"<f4", 5123:"<u2", 5121:"u1"}[code]).tobytes()
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        accessors.append(dict(type=kind, count=len(array), componentType=code, bufferView=len(views)-1))
        return len(views)-1

    attrs = dict(POSITION=put(vertices, "VEC3"), JOINTS_0=put(joint_ids, "VEC4", 5121),
                 WEIGHTS_0=put([[1, 0, 0, 0]]*len(vertices), "VEC4"))
    primitive = dict(attributes=attrs, indices=put(indices, "SCALAR", 5123), material=0)
    skin = dict(joints=ids, inverseBindMatrices=put(matrices, "MAT4"))
    doc = dict(asset=dict(version="2.0"), nodes=nodes, skins=[skin], scenes=[dict(nodes=[len(ids), len(ids)+1])],
               scene=0, meshes=[dict(primitives=[primitive])], accessors=accessors, bufferViews=views,
               buffers=[dict(byteLength=len(blob))], materials=[dict(pbrMetallicRoughness=dict(
                   baseColorFactor=[.09, .52, .78, 1]))])
    if vrm:
        table = {row[-1]: dict(node=i) for i, row in enumerate(bones)}
        doc["extensions"] = dict(VRMC_vrm=dict(humanoid=dict(humanBones=table)))
    meta = json.dumps(doc).encode()
    meta += b" " * (-len(meta) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(meta)+len(blob), len(meta), b"JSON") +
            meta + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def test_rig_import(monkeypatch):
    myo_sim = pytest.importorskip("myo_sim")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_rig import import_avatar
    from male_surface import bind_pose

    model, _ = myo_sim.load("myofullbody")
    rest = bind_pose(model)
    skin = import_avatar(humanoid_file(), model, np.asarray)
    vrm = import_avatar(humanoid_file(True), model, np.asarray)
    np.testing.assert_allclose(skin["restPoints"], vrm["restPoints"])
    assert skin["tracks"] == vrm["tracks"]
    assert set(skin["regions"]) == {0, 1, 2, 3}
    assert "skin/head" in skin["tracks"]
    for side in ("l", "r"):
        for name in ("humerus", "ulna", "lunate", "distal_thumb", "distph2", "distph3",
                     "distph4", "distph5", "femur", "tibia", "calcn"):
            track = name + "_" + side
            index = skin["tracks"].index("skin/" + track)
            points = skin["restPoints"][skin["bone"][:, 0] == index]
            anchor = rest.body(("talus_" + side) if name == "calcn" else track).xpos
            np.testing.assert_allclose(points[:12].mean(0), anchor * 1000, atol=1e-3)
    with pytest.raises(ValueError, match="leftIndexDistal"):
        import_avatar(humanoid_file(omit="LeftHandIndex3"), model, np.asarray)
    with pytest.raises(ValueError):
        import_avatar(humanoid_file()[:-5], model, np.asarray)
