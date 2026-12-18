"""Retarget the local ArtiSynth Badin facial fiber atlas to tracked skin."""

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import CubicSpline

from .face_grids import SurfaceChart
from .face_replay import FacePart


FIBER_MUSCLES = (
    "Depressor anguli oris", "Buccinator", "Depressor labii inferioris", "Mentalis",
    "Masseter", "Orbicularis oris marginalis", "Orbicularis oris peripheralis",
    "Levator labii superioris alaeque nasi", "Levator anguli oris", "Risorius",
    "Zygomaticus major", "Levator labii superioris",
)


def badin_fibers(folder):
    """Read the named Flynn fiber trajectories, in Badin model meters."""
    folder = Path(folder)
    nodes = {}
    for line in (folder / "face_muscles_CH_with_LLS.node").read_text().splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[0].isdigit():
            nodes[int(fields[0])] = [float(value) for value in fields[1:]]
    fibers = defaultdict(dict)
    topology = (folder / "face_muscles_topology_flynn.mac").read_text(encoding="latin-1")
    for muscle, fiber, point, node in re.findall(r"^\s*FIBER\((\d+),(\d+),(\d+)\)\s*=\s*(\d+)", topology, re.M):
        if muscle == "5":
            continue  # BadinFaceDemo marks the masseter bundle unused and omits its nodes.
        fibers[int(muscle), int(fiber)][int(point)] = nodes[int(node)]
    return [(FIBER_MUSCLES[muscle-1], np.array([path[i] for i in sorted(path)]))
            for (muscle, _), path in fibers.items() if len(path) >= 2]


def badin_obj(path):
    points, faces = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            points.append([float(value) for value in fields[1:4]])
        elif fields[:1] == ["f"]:
            ids = [int(token.split("/")[0])-1 for token in fields[1:]]
            faces.extend((ids[0], a, b) for a, b in zip(ids[1:], ids[2:]))
    if not points or not faces:
        raise ValueError(f"No anatomy mesh in {path.name}")
    return np.asarray(points), np.asarray(faces)


def fiber_tube(trajectory, width):
    """Give anatomical trajectories a tapered surface for interactive display."""
    intervals, sides = min(12, len(trajectory)+3), 6
    progress = np.linspace(0, 1, intervals)
    spline = CubicSpline(np.linspace(0, 1, len(trajectory)), trajectory, axis=0)
    center, tangent = spline(progress), spline(progress, 1)
    across = np.cross(tangent, [0, 0, 1.])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-8)
    depth = np.cross(tangent, across)
    depth /= np.maximum(np.linalg.norm(depth, axis=1, keepdims=True), 1e-8)
    angle = np.linspace(0, 2*np.pi, sides, endpoint=False)
    taper = (.18 + .82*np.sin(np.pi*progress))[:, None, None] * width
    points = center[:, None, :] + taper * (np.cos(angle)[None,:,None]*across[:,None,:] +
                                          .55*np.sin(angle)[None,:,None]*depth[:,None,:])
    a = np.arange((intervals-1)*sides)
    b = np.where(a%sides == sides-1, a-sides+1, a+1)
    triangles = np.stack([a, b, a+sides, b, b+sides, a+sides], axis=1).reshape(-1, 3)
    return points.reshape(-1, 3), triangles


class BadinFaceAtlas:
    """Published fiber paths and bone meshes, retargeted with shared surface landmarks."""

    def __init__(self, folder, reference, faces):
        self.folder = Path(folder)
        self.attribution = "ArtiSynth Badin / Flynn face anatomy · Stavness et al. (2014)"
        self.layers = []
        self.names = set()
        chart = SurfaceChart(reference, faces)
        origin_x = float(np.mean(reference[[33, 263], 0]))
        chin, eye, lip = reference[152, 1], float(np.mean(reference[[33,263], 1])), reference[13, 1]
        span_x = abs(reference[263, 0] - reference[33, 0])
        z_scale = (eye - chin)/.101
        # Atlas orientation: X posterior, Y lateral, Z superior. Vertical
        # anchors span chin, closed mouth, and the orbital line in atlas space.
        def transform(mesh, side=1):
            x, y, z = mesh.T
            height = np.interp(z, [.056, .103, .157], [chin, lip, eye])
            height += np.maximum(z-.157, 0)*z_scale + np.minimum(z-.056, 0)*z_scale
            return np.column_stack((origin_x+y*side*(span_x/.093), height,
                                    reference[1, 2] - (x-.024)*span_x/.093))

        for name, path in badin_fibers(self.folder):
            self.names.add(name.lower())
            sides = (1, -1) if np.all(path[:, 1] >= -.002) or np.all(path[:, 1] <= .002) else (1,)
            key = name.lower()
            for side in sides:
                centerline = transform(path, side)
                label = f"{name} · {'left' if centerline[:,0].mean() > origin_x else 'right'}"
                width = .035 * span_x if key in ("masseter", "buccinator") else .017 * span_x
                vertices, indices = fiber_tube(centerline, width)
                anchor = chart.bind(vertices[:, :2], nearest=True)
                xyz = anchor.move(reference)
                # Retain anatomical depth while avoiding fibers protruding
                # through the participant's reconstructed skin at the reference.
                shallow = np.clip(xyz[:, 2]-vertices[:, 2], .017*span_x, .29*span_x)
                vertices[:, 2] = xyz[:, 2]-shallow
                self.layers.append((label, "muscle", vertices, indices, anchor, xyz, key))
        for label, file in (("Cranium", "badincranium.obj"), ("Maxilla", "badinmaxilla.obj"), ("Mandible", "badinjaw.obj")):
            vertices, indices = badin_obj(self.folder / file)
            model = transform(vertices)
            landmark_ids = [152, 172, 397, 199] if label == "Mandible" else [33,263,168,1]
            self.layers.append((label, "bone", model, indices, np.asarray(landmark_ids), reference[landmark_ids], None))

    def covers(self, name):
        base = name.lower().split(" · ")[0]
        return base in self.names or base == "orbicularis oris"

    def pose(self, points, replay, values):
        for name, layer, neutral, faces, anchor, base, _ in self.layers:
            if layer == "bone":
                target = points[anchor]
                source_center, target_center = base.mean(0), target.mean(0)
                u, _, vt = np.linalg.svd((base-source_center).T@(target-target_center))
                rotation = u @ vt
                if np.linalg.det(rotation) < 0:
                    u[:, -1] *= -1
                    rotation = u @ vt
                vertices = (neutral-source_center)@rotation + target_center
                rms = np.nan
            else:
                vertices = neutral + (anchor.move(points)-base)
                rms = replay.regional_rms(values, replay.coverage.get(name.lower(), ()))
            yield FacePart(name, layer, vertices, faces, rms)
