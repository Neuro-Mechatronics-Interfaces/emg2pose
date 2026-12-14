"""Read embedded glTF 2 skins in memory. No external paths, scripts or codecs."""

import base64
import hashlib
import json
import struct

import numpy as np
from scipy.spatial.transform import Rotation


def item(items, i):
    if type(i) is not int or not 0 <= i < len(items):
        raise ValueError("Invalid glTF reference.")
    return items[i]


class Glb:
    def __init__(self, data):
        if hashlib.sha256(data).hexdigest() == "43d31b3e14d6914112158f794c8ed3e63739108a497c43bf7111ab65914deb9c":
            raise ValueError("This retired avatar has a defective neck binding.")
        if len(data) < 28 or data[:4] != b"glTF":
            raise ValueError("Choose a binary glTF 2.0 (.glb or .vrm) avatar.")
        version, total, size, kind = struct.unpack_from("<III4s", data, 4)
        if version != 2 or total != len(data) or kind != b"JSON" or size > min(total - 28, 8 << 20):
            raise ValueError("Invalid or oversized GLB header.")
        length, kind = struct.unpack_from("<I4s", data, 20 + size)
        if kind != b"BIN\0" or length != total - size - 28:
            raise ValueError("Expected a single embedded binary chunk.")
        self.doc = json.loads(data[20:20 + size])
        self.blob = memoryview(data)[28 + size:]
        buffers = self.doc["buffers"]
        if len(buffers) != 1 or "uri" in buffers[0] or self.doc["asset"]["version"] != "2.0":
            raise ValueError("Export glTF 2 with embedded buffers.")
        if any(k in self.doc.get("extensionsRequired", []) for k in
               ("KHR_draco_mesh_compression", "EXT_meshopt_compression")):
            raise ValueError("Export without Draco or meshopt compression.")
        nodes = self.doc["nodes"]
        if not 1 <= len(nodes) <= 4096:
            raise ValueError("Expected 1–4096 rig nodes.")
        self.parents = {}
        for i, node in enumerate(nodes):
            for child in node.get("children", []):
                item(nodes, child)
                if child in self.parents:
                    raise ValueError("A node cannot have multiple parents.")
                self.parents[child] = i
        self.world = {}
        for i in range(len(nodes)):
            self.transform(i)
        self.materials = []
        self.material_ids = {}
        self.images = {}

    def transform(self, i, depth=0):
        if depth > 128:
            raise ValueError("Cyclic or excessively deep rig hierarchy.")
        if i in self.world:
            return self.world[i]
        node = item(self.doc["nodes"], i)
        if "matrix" in node:
            matrix = np.asarray(node["matrix"], float).reshape(4, 4).T
        else:
            matrix = np.eye(4)
            rotation = Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix()
            matrix[:3, :3] = rotation * np.asarray(node.get("scale", [1, 1, 1]), float).reshape(3)
            matrix[:3, 3] = np.asarray(node.get("translation", [0, 0, 0]), float).reshape(3)
        if i in self.parents:
            matrix = self.transform(self.parents[i], depth + 1) @ matrix
        if not np.isfinite(matrix).all():
            raise ValueError("Invalid node transform.")
        self.world[i] = matrix
        return matrix

    def view(self, index):
        view = item(self.doc["bufferViews"], index)
        start, length = view.get("byteOffset", 0), view["byteLength"]
        if view["buffer"] != 0 or start < 0 or length < 1 or start + length > len(self.blob):
            raise ValueError("Invalid buffer view.")
        return self.blob[start:start + length], view.get("byteStride")

    def array(self, index, kind, types, count=None):
        spec = item(self.doc["accessors"], index)
        n = spec["count"]
        if (spec["type"] != kind or spec["componentType"] not in types or "sparse" in spec or
                type(n) is not int or not 0 < n <= 1200000 or (count is not None and n != count)):
            raise ValueError(f"Invalid or unsupported {kind} accessor.")
        data, stride = self.view(spec["bufferView"])
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[spec["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[kind]
        stride = stride or width * dtype.itemsize
        offset = spec.get("byteOffset", 0)
        if stride < width * dtype.itemsize or offset < 0:
            raise ValueError("Invalid accessor layout.")
        values = np.ndarray((n, width), dtype, data, offset, (stride, dtype.itemsize))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite rig data.")
        if spec.get("normalized"):
            if dtype.kind != "u" or kind == "SCALAR":
                raise ValueError("Invalid normalization.")
            return values / np.iinfo(dtype).max
        return values

    def material(self, index):
        if index in self.material_ids:
            return self.material_ids[index]
        if len(self.materials) >= 64:
            raise ValueError("Maximum 64 avatar materials.")
        pbr = {} if index is None else item(self.doc["materials"], index).get("pbrMetallicRoughness", {})
        color = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]), float).reshape(4)
        if not (np.isfinite(color).all() and (0 <= color).all() and (color <= 1).all()):
            raise ValueError("Invalid base color.")
        texture = pbr.get("baseColorTexture")
        source = None
        if texture:
            source = item(self.doc["textures"], texture["index"])["source"]
            image = item(self.doc["images"], source)
            if image.get("mimeType") not in ("image/png", "image/jpeg") or "bufferView" not in image:
                raise ValueError("Use embedded PNG or JPEG base colors.")
            if source not in self.images:
                data, _ = self.view(image["bufferView"])
                self.images[source] = base64.b64encode(data).decode("ascii")
        slot = len(self.materials)
        self.material_ids[index] = slot
        self.materials.append(dict(color=color.tolist(), image=source))
        return slot

    def primitives(self):
        vertices = indices = 0
        for node in self.doc["nodes"]:
            if "skin" not in node or "mesh" not in node:
                continue
            skin = item(self.doc["skins"], node["skin"])
            ids = skin["joints"]
            if not 1 <= len(ids) <= 512:
                raise ValueError("Expected 1–512 joints per skin.")
            for i in ids:
                item(self.doc["nodes"], i)
            world = np.array([self.world[i] for i in ids])
            if "inverseBindMatrices" in skin:
                inverse = self.array(skin["inverseBindMatrices"], "MAT4", (5126,), len(ids))
                world = world @ inverse.reshape(-1, 4, 4).transpose(0, 2, 1)
            for part in item(self.doc["meshes"], node["mesh"])["primitives"]:
                attrs = part["attributes"]
                if part.get("mode", 4) != 4 or "JOINTS_1" in attrs:
                    raise ValueError("Export triangles and at most four influences per vertex.")
                pos = self.array(attrs["POSITION"], "VEC3", (5126,))
                n = len(pos)
                vertices += n
                faces = (self.array(part["indices"], "SCALAR", (5121, 5123, 5125)).ravel()
                         if "indices" in part else np.arange(n))
                indices += faces.size
                if vertices > 250000 or indices > 1200000 or faces.max() >= n:
                    raise ValueError("Invalid indices or mesh over 250k vertices / 400k triangles.")
                joint = self.array(attrs["JOINTS_0"], "VEC4", (5121, 5123), n)
                w = self.array(attrs["WEIGHTS_0"], "VEC4", (5121, 5123, 5126), n).astype(float)
                if joint.dtype.kind != "u" or joint.max() >= len(ids) or w.min() < 0 or w.sum(1).min() <= 0:
                    raise ValueError("Invalid joint or skin weights.")
                w /= w.sum(1, keepdims=True)
                # glTF uses column vectors. Mesh coordinates become scene-space
                # bind vertices via the weighted global joint * inverse bind.
                points = np.zeros((n, 3))
                for k in range(4):
                    frames = world[joint[:, k]]
                    points += w[:, k, None] * (np.einsum("nij,nj->ni", frames[:, :3, :3], pos) + frames[:, :3, 3])
                slot = self.material(part.get("material"))
                uv = np.zeros((n, 3))
                uv[:, 2] = slot
                if self.materials[slot]["image"] is not None:
                    uv[:, :2] = self.array(attrs["TEXCOORD_0"], "VEC2", (5121, 5123, 5126), n)
                yield points, faces.astype(int).reshape(-1, 3), np.asarray(ids)[joint], w, uv
