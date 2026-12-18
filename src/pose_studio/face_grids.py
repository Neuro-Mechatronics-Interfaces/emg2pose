"""Metric facial electrode layouts and skin attachment, independent of acquisition."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceGrid:
    name: str
    rows: int
    columns: int
    row_pitch_mm: float
    column_pitch_mm: float

    def __post_init__(self):
        if self.rows < 1 or self.columns < 1:
            raise ValueError("A grid must have at least one row and one column")
        pitch = np.array([self.row_pitch_mm, self.column_pitch_mm])
        if not np.isfinite(pitch).all() or np.any(pitch <= 0):
            raise ValueError("Enter two positive electrode pitches in millimeters")

    @property
    def centers_mm(self):
        x = (np.arange(self.columns) - (self.columns - 1) / 2) * self.column_pitch_mm
        y = (np.arange(self.rows) - (self.rows - 1) / 2) * self.row_pitch_mm
        return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)

    @property
    def span_mm(self):
        return (self.columns - 1) * self.column_pitch_mm, (self.rows - 1) * self.row_pitch_mm


# Vendor 8-8-L Table 5, in amplifier order; each half has its own connector.
TMSI_LARGE_ORDER = tuple("""
R1C8 R2C8 R3C8 R4C8 R1C7 R2C7 R3C7 R4C7 R1C6 R2C6 R3C6 R4C6 R1C5 R1C4 R1C3 R1C2
R1C1 R2C5 R2C4 R2C3 R2C2 R2C1 R3C5 R3C4 R3C3 R3C2 R3C1 R4C5 R4C4 R4C3 R4C2 R4C1
R5C1 R5C2 R5C3 R5C4 R5C5 R6C1 R6C2 R6C3 R6C4 R6C5 R7C1 R7C2 R7C3 R7C4 R7C5 R8C1
R8C2 R8C3 R8C4 R8C5 R5C6 R5C7 R5C8 R6C6 R6C7 R6C8 R7C6 R7C7 R7C8 R8C6 R8C7 R8C8
""".split())
TMSI_LARGE_HALF = FaceGrid("TMSi 8-8-L split half", 8, 4, 8.75, 8.75)
TMSI_SMALL_HALF = FaceGrid("TMSi 8-8-S split half", 8, 4, 4., 4.)


def identify_tmsi_large(names):
    """Recognize the 8-8-L routing family; use recording labels for exact order."""
    pads = tuple(name for name in names if name in TMSI_LARGE_ORDER)
    return pads[:32] == TMSI_LARGE_ORDER[:32] and sorted(pads[32:]) == sorted(TMSI_LARGE_ORDER[32:])


def project_marker_grid(spec, pixels, marker_mm, backing_mm):
    """Project true pad centers from a calibrated square marker pose."""
    corners = np.asarray(pixels, dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("A marker needs four measured camera corners")
    if not np.isfinite([marker_mm, backing_mm]).all() or marker_mm <= 0 or backing_mm < marker_mm:
        raise ValueError("Marker and backing sizes must be positive")
    if max(spec.span_mm) > backing_mm:
        raise ValueError("The selected grid footprint is larger than the marker's backing")
    metric = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * marker_mm
    matrix = []
    for (x, y), (u, v) in zip(metric, corners, strict=True):
        matrix.extend(([x,y,1,0,0,0,-x*u,-y*u], [0,0,0,x,y,1,-x*v,-y*v]))
    try:
        homography = np.r_[np.linalg.solve(matrix, corners.ravel()), 1].reshape(3,3)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The camera marker pose is degenerate") from exc
    homogeneous = np.c_[spec.centers_mm, np.ones(len(spec.centers_mm))] @ homography.T
    if not np.isfinite(homogeneous).all() or np.any(homogeneous[:, 2] <= 0):
        raise ValueError("The marker projection is outside the camera view")
    return homogeneous[:, :2]/homogeneous[:, 2, None]


def nearby_activity(polyline, locations, values, radius):
    """Distance-weighted RMS near a displayed anatomical region."""
    points = np.asarray(polyline)
    if len(points) == 0 or len(locations) == 0 or radius <= 0:
        return np.nan
    distance = np.linalg.norm(np.asarray(locations)[:, None, :] - points[None, :, :], axis=-1).min(1)
    valid = (distance < radius) & np.isfinite(values)
    if not np.any(valid):
        return np.nan
    weights = np.exp(-.5*(distance[valid]/(.45*radius))**2)
    return float(np.average(np.asarray(values)[valid], weights=weights))


@dataclass(frozen=True)
class SurfaceBinding:
    indices: np.ndarray
    weights: np.ndarray

    def move(self, vertices):
        return np.einsum("...i,...ij->...j", self.weights, vertices[self.indices])


class SurfaceChart:
    """Project along the sightline onto the nearest front surface triangle."""

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(faces, dtype=np.intp)
        self.triangles = self.vertices[self.faces]
        tri = self.triangles[..., :2]
        self.origin = tri[:, 0]
        self.ab, self.ac = tri[:, 1] - self.origin, tri[:, 2] - self.origin
        det = self.ab[:, 0] * self.ac[:, 1] - self.ab[:, 1] * self.ac[:, 0]
        self.valid = np.abs(det) > 1e-9
        self.det = np.where(self.valid, det, 1.)

    def bind(self, targets, *, nearest=False):
        targets = np.atleast_2d(np.asarray(targets, dtype=float))
        if targets.shape[1] != 2 or not np.isfinite(targets).all():
            raise ValueError("The surface anchors must have finite x/y coordinates")
        relative = targets[:, None, :] - self.origin
        u = (relative[..., 0] * self.ac[:, 1] - relative[..., 1] * self.ac[:, 0]) / self.det
        v = (self.ab[:, 0] * relative[..., 1] - self.ab[:, 1] * relative[..., 0]) / self.det
        weights = np.stack([1-u-v, u, v], axis=-1)
        inside = self.valid & np.all(weights >= -1e-7, axis=-1)
        depth = np.sum(weights * self.triangles[..., 2], axis=-1)
        best = np.argmax(np.where(inside, depth, -np.inf), axis=1)
        selected = weights[np.arange(len(targets)), best]
        missing = np.flatnonzero(~inside.any(axis=1))
        if len(missing) and not nearest:
            raise ValueError("Electrode footprint extends beyond the tracked skin")
        for index in missing:
            distances = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                start = self.triangles[:, a, :2]
                delta = self.triangles[:, b, :2] - start
                q = np.clip(((targets[index] - start) * delta).sum(1) /
                            np.maximum((delta * delta).sum(1), 1e-12), 0, 1)
                error = np.linalg.norm(start + q[:, None] * delta - targets[index], axis=1)
                face = int(np.argmin(error))
                distances.append((error[face], face, a, b, q[face]))
            _, face, a, b, amount = min(distances)
            best[index] = face
            selected[index] = 0
            selected[index, [a, b]] = 1-amount, amount
        selected = np.maximum(selected, 0)
        return SurfaceBinding(self.faces[best], selected / selected.sum(axis=-1, keepdims=True))

    def walk(self, start, axis, distances):
        """Sample a skin curve by 3D arc length along a fixed projected direction."""
        distances = np.asarray(distances, dtype=float)
        edge = float(np.max(np.abs(distances)))
        if edge < 1e-8:
            return np.broadcast_to(start, (len(distances), 2)).copy()
        out = np.empty((len(distances), 2))
        for direction in (-1, 1):
            at = distances < 0 if direction < 0 else distances >= 0
            if not at.any():
                continue
            extent = np.max(np.abs(distances[at]))
            gaps = np.linspace(0, extent, 90)
            xy = start + gaps[:, None] * direction * axis
            binding = self.bind(xy, nearest=True)
            trail = binding.move(self.vertices)
            inside = np.linalg.norm(trail[:, :2]-xy, axis=1) < 1e-5
            stop = np.flatnonzero(~inside)
            if len(stop):
                gaps, trail = gaps[:stop[0]], trail[:stop[0]]
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(trail, axis=0), axis=1))]
            if not len(gaps) or arc[-1] < extent - 1e-6:
                raise ValueError("Grid cannot fit the tracked skin at this size and pose")
            along = np.interp(np.abs(distances[at]), arc, gaps)
            out[at] = start + along[:, None] * direction * axis
        return out


def drape_grid(vertices_mm, faces, spec, corners):
    """Fit the chosen physical lattice from a camera-derived center and orientation."""
    chart = SurfaceChart(vertices_mm, faces)
    corners = np.asarray(corners, dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Supply four ordered placement corners")
    center = corners.mean(axis=0)
    axis_row = corners[2:].mean(0) - corners[:2].mean(0)
    axis_col = corners[[1, 2]].mean(0) - corners[[0, 3]].mean(0)
    if np.linalg.norm(axis_row) < 1e-6 or np.linalg.norm(axis_col) < 1e-6:
        raise ValueError("Grid placement axes must span the skin")
    axis_row /= np.linalg.norm(axis_row)
    axis_col -= np.dot(axis_col, axis_row) * axis_row
    if np.linalg.norm(axis_col) < 1e-6:
        raise ValueError("Grid placement axes must not be parallel")
    axis_col /= np.linalg.norm(axis_col)
    coords = spec.centers_mm.reshape(spec.rows, spec.columns, 2)
    centers = chart.walk(center, axis_row, coords[:, 0, 1])
    xy = np.vstack([chart.walk(row, axis_col, coords[0, :, 0]) for row in centers])
    attached = chart.bind(xy)
    return attached, grid_pitch_error(attached.move(vertices_mm), spec)


def grid_pitch_error(points_mm, spec):
    """Maximum deviation from nominal adjacent spacing in the displayed mesh."""
    projected = np.asarray(points_mm).reshape(spec.rows, spec.columns, 3)
    differences = [np.abs(np.linalg.norm(np.diff(projected, axis=axis), axis=-1) - pitch)
                   for axis, pitch in enumerate((spec.row_pitch_mm, spec.column_pitch_mm))]
    return max((float(error.max()) for error in differences if error.size), default=0.)


def rigid_fit(source, target):
    """Move a physical template without stretching it, using least-squares pose."""
    a, b = np.mean(source, axis=0), np.mean(target, axis=0)
    left, _, right = np.linalg.svd((source-a).T @ (target-b))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return (source-a) @ left @ right + b
