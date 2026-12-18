"""Offline face anatomy, electrode registration, and clock alignment for GUI clients."""

import base64
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

import numpy as np

from .face_grids import (FaceGrid, SurfaceBinding, TMSI_LARGE_HALF, drape_grid, grid_pitch_error,
                         identify_tmsi_large, rigid_fit)
from .face_signal import poly5_header


def face_binding(marks):
    return SurfaceBinding(np.asarray([item["indices"] for item in marks], dtype=np.intp),
                          np.asarray([item["weights"] for item in marks]))


def packed(data, dtype):
    return np.frombuffer(base64.b64decode(data, validate=True), dtype=dtype)


@dataclass(frozen=True)
class FacePart:
    name: str
    layer: str
    points: np.ndarray
    faces: np.ndarray
    rms_uv: float = np.nan


@dataclass(frozen=True)
class FaceContact:
    label: str
    position: np.ndarray
    camera_xy: np.ndarray
    rms_uv: float


EYES = ((33, 133, 159, 145, 468), (263, 362, 386, 374, 473))


def eye_parts(points, reference, radius):
    """Build eyeballs with tracked iris direction and lid-controlled anterior visibility."""
    for i, (outer, inner, top, bottom, iris) in enumerate(EYES):
        origin = points[[outer, inner]].mean(0)
        # The stable orbital corner positions move the globe with the head.
        front = np.mean(points[[outer, inner, top, bottom], 2])
        origin[2] = front - .82*radius
        direction = points[iris] - origin
        if not np.isfinite(direction).all() or direction[2] <= .2*radius:
            direction = np.array([0, 0, 1.])
        direction /= np.linalg.norm(direction)
        horizontal = np.cross([0, 1, 0], direction)
        horizontal /= max(np.linalg.norm(horizontal), 1e-9)
        vertical = np.cross(direction, horizontal)
        basis = np.array([horizontal, vertical, direction])
        geometry = EYE_MESH @ basis * radius + origin
        gap = points[top, 1] - points[bottom, 1]
        reference_gap = abs(reference[top, 1] - reference[bottom, 1])
        # Main skin still occludes the globe in the actual deformed lid aperture.
        # In the face mesh opening, suppress anterior color at a closed blink.
        closed = gap < max(.13 * reference_gap, .10 * radius)
        for layer, triangles in EYE_FACES.items():
            if closed and layer in ("iris", "pupil"):
                continue
            yield FacePart(f"Eye {i+1}", layer, geometry, triangles)


def make_eye_mesh():
    slices = 24
    theta = np.r_[0, .23, .50, .65, np.linspace(.77, np.pi, 13)]
    phi = np.linspace(0, 2*np.pi, slices, endpoint=False)
    vertices = np.stack([np.sin(theta)[:, None] * np.cos(phi),
                         np.sin(theta)[:, None] * np.sin(phi),
                         np.broadcast_to(np.cos(theta)[:, None], (len(theta), slices))], axis=-1)
    faces = {"pupil": [], "iris": [], "sclera": []}
    for ring in range(len(theta)-1):
        surface = "pupil" if ring == 0 else "iris" if ring < 3 else "sclera"
        for column in range(slices):
            a, b = ring*slices + column, ring*slices + (column+1) % slices
            faces[surface].extend(((a, a+slices, b), (b, a+slices, b+slices)))
    return vertices.reshape(-1, 3), {name: np.asarray(rows) for name, rows in faces.items()}


EYE_MESH, EYE_FACES = make_eye_mesh()


class FaceReplay:
    """Prepared face recording with per-contact RMS and deforming face geometry."""

    def __init__(self, bundle):
        self.bundle = Path(bundle)
        with gzip.open(self.bundle, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        self.times = np.asarray(data["times"], dtype=float)
        self.frame_rate = float(data["frameRate"])
        if (self.times.ndim != 1 or not len(self.times) or np.any(np.diff(self.times) <= 0)
                or not np.isfinite(self.times).all() or not np.isfinite(self.frame_rate) or self.frame_rate <= 0):
            raise ValueError("Invalid camera timeline")
        self.flags = np.asarray(data["flags"])
        if self.flags.shape != self.times.shape or not np.isin(self.flags, (0, 1, 2)).all():
            raise ValueError("Expected one tracking status per camera frame")
        self.points = packed(data["points"], "<f4").reshape(len(self.times), 478, 3)
        self.faces = packed(data["faces"], "<u2").reshape(-1, 3)
        if not np.isfinite(self.points).all() or np.any(self.faces >= self.points.shape[1]):
            raise ValueError("Invalid face mesh or landmark coordinates")
        self.channels = tuple(data["channels"])
        if not self.channels:
            raise ValueError("The replay needs explicit contact labels")
        self.rms = packed(data["rms"], "<f4").reshape(-1, len(self.channels))
        self.signal_hz = float(data["emgRate"]) if data.get("emgRate") is not None else None
        self.signal_end = float(data.get("emgEnd", np.nan)) if self.signal_hz is not None else None
        self.start_offset = float(data.get("emgOffset", 0.))
        if self.signal_hz is None:
            if len(self.rms) != len(self.times) or self.start_offset != 0:
                raise ValueError("Common-clock RMS must have one row per camera frame")
        elif (not np.isfinite([self.signal_hz, self.signal_end, self.start_offset]).all()
              or self.signal_hz <= 0 or self.signal_end <= 0
              or len(self.rms) != np.ceil(self.signal_end*self.signal_hz - 1e-8)):
            raise ValueError("Independent EMG clock and RMS duration disagree")
        self.offset = self.start_offset
        self.timing = data.get("alignmentLabel", "Recorded common clock")
        self.preview = data.get("geometryPreview")
        self.preview_spec = None
        if self.preview is not None:
            self.preview_spec = FaceGrid("Example grid", **self.preview["grid"])
            self.rms = np.full_like(self.rms, np.nan)
        elif np.isinf(self.rms).any() or (self.rms < 0).any():
            raise ValueError("RMS values must be nonnegative or marked missing with NaN")
        self.color_range_uv = max(1., float(data["rmsScale"]))
        if np.isfinite(self.rms).any():
            self.color_range_uv = max(self.color_range_uv, float(np.nanpercentile(self.rms, 98)))
        self.scale = float(data["scale"])
        self.origin = np.array(data["reference"][:2]) - np.array(data["crop"][:2])
        self.reference_frame = int(data["markerFrames"][0])
        if not 0 <= self.reference_frame < len(self.times) or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid calibration frame or scale")
        self.reference = self.points[self.reference_frame].astype(float)
        self.span_units = np.linalg.norm(self.reference[33] - self.reference[263])
        self.boards = data["boards"]
        assigned = set()
        banks = []
        for board in self.boards:
            count = len(board["contacts"])
            board.setdefault("kind", "grid")
            if "channels" not in board:
                # Early FaceEMG exports identify each bank by its A1/A2 label.
                # A geometry-only bundle has no electrical channel mapping.
                if self.preview is not None:
                    board["columns"] = self.preview_spec.columns
                    board["channels"] = list(range(len(assigned), len(assigned) + count))
                elif board.get("group") in ("A1", "A2") and count == 64:
                    board["columns"] = 8
                    board["channels"] = [self.channels.index(f"{board['group']} · {i:02d}")
                                         for i in range(1, 65)]
                else:
                    raise ValueError("Missing electrode-to-channel mapping")
            channels = board["channels"]
            board.setdefault("contactChannels", board["channels"])
            if (not channels or len(channels) != len(set(channels)) or assigned.intersection(channels)
                    or any(type(i) is not int or not 0 <= i < len(self.channels) for i in channels)
                    or len(board["contactChannels"]) != count or set(board["contactChannels"]) != set(channels)):
                raise ValueError("Invalid or overlapping electrode channel assignments")
            assigned.update(channels)
            if board["kind"] == "grid":
                if (len(channels) != count or not isinstance(board.get("columns"), int)
                        or board["columns"] <= 0 or count % board["columns"]):
                    raise ValueError("Missing or inconsistent electrode grid dimensions")
                if self.preview is None:
                    bank = self.rms[:, channels]
                    if any(np.array_equal(bank, other, equal_nan=True) for other in banks) and np.any(bank > 0):
                        raise ValueError("Duplicate RMS banks. Verify acquisition or use a geometry preview.")
                    banks.append(bank)
            board["binding"] = face_binding(board["contacts"])
        self.muscles = []
        for item in data["muscles"]:
            dim = item["sides"]
            starts = np.arange(item["sections"] * dim)
            ends = np.where(starts % dim == dim-1, starts - (dim-1), starts+1)
            sides = np.stack([starts, ends, starts+dim, ends, ends+dim, starts+dim], axis=1).reshape(-1, 3)
            binding = SurfaceBinding(np.reshape(item["indices"], (-1, 3)), np.reshape(item["weights"], (-1, 3)))
            self.muscles.append((item, sides, binding))
        self.layouts = {}
        self.coverage = {}
        self.pose_constraints = {}
        self.face_span_mm = None
        self.atlas = None
        self.is_tmsi_large = False
        stem = self.bundle.name.removesuffix(".json.gz")
        self.video_path = self.bundle.with_name(f"{stem}.mp4")
        if stem == "face-replay":
            self.video_path = self.bundle.with_name("face-video.mp4")
        raw = self.bundle.parent.parent / f"{stem}.poly5"
        if raw.is_file() and self.signal_hz is not None:
            self.is_tmsi_large = identify_tmsi_large(poly5_header(raw).names)

    def playback_index(self, start, elapsed):
        """Follow actual camera timestamps, including variable-frame-rate clips."""
        target = self.times[start] + elapsed
        return int(np.clip(np.searchsorted(self.times, target, side="right") - 1,
                           0, len(self.times) - 1))

    def align_to(self, offset):
        if self.signal_hz is None or not np.isfinite(offset):
            raise ValueError("This take needs a finite independent-clock offset")
        self.offset = float(offset)

    def rms_at(self, frame):
        if self.signal_hz is None:
            return self.rms[frame]
        timestamp = self.times[frame] - self.offset
        # The end is exclusive, even when subtracting the offset rounds down.
        if timestamp < -1e-8 or timestamp >= self.signal_end - 1e-8:
            return np.full(len(self.channels), np.nan)
        index = np.clip(round(timestamp*self.signal_hz), 0, len(self.rms)-1)
        return self.rms[index]

    @staticmethod
    def regional_rms(values, coverage):
        if not len(coverage):
            return np.nan
        channels, weights = np.array(coverage).T
        signal = values[channels.astype(int)]
        valid = np.isfinite(signal)
        if not valid.any():
            return np.nan
        return float(np.average(signal[valid], weights=weights[valid]))

    def configure_grids(self, face_span_mm, spec=None, turns=None):
        """Register physical layouts. A failed or unknown grid emits no spatial RMS."""
        if not np.isfinite(face_span_mm) or face_span_mm <= 0:
            raise ValueError("A positive outer-eye reference width in millimeters is required")
        self.face_span_mm = float(face_span_mm)
        spec = spec or self.preview_spec or (TMSI_LARGE_HALF if self.is_tmsi_large else None)
        self.layouts = {}
        audit = {}
        for board in self.boards:
            if board["kind"] != "grid":
                continue
            name = board["label"]
            if spec is None:
                audit[name] = "Select the physical grid and its pitch"
                continue
            channels = list(board["channels"])
            if spec.rows * spec.columns != len(channels) or spec.columns != board["columns"]:
                audit[name] = "Physical layout and recording channel counts differ"
                continue
            scale = self.face_span_mm / self.span_units
            model = self.reference * scale
            marks = np.asarray([spot["weights"] @ model[spot["indices"], :2]
                                for spot in board["anchors"]])
            limit = min(spec.row_pitch_mm, spec.column_pitch_mm) * .15
            # Small changes to rotation and center account for the uncertainty
            # in picking a concealed textile's contact footprint in one view.
            interior = np.sign(np.mean(marks[:, 0])-model[1, 0])
            center = marks.mean(0)
            fitted = None
            candidates = [(0,0,0), (2,0,0), (0,2,0), (2,2,0), (4,0,0), (4,2,0),
                          (2,4,0), (4,4,0), (6,0,0), (0,6,0), (-2,0,5), (-2,0,-5)]
            for dx, dy, angle in candidates:
                rad = np.deg2rad(angle)
                rotation = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
                placed = (marks-center) @ rotation.T + center + [-dx*interior,dy]
                try:
                    binding, error = drape_grid(model, self.faces, spec, placed)
                except ValueError:
                    continue
                if error <= limit:
                    fitted = binding, error, float(np.hypot(dx, dy)), angle
                    break
            if fitted is None:
                audit[name] = "Tracked skin cannot fit the selected size within the placement and pitch tolerance"
                continue
            binding, error, shift, angle = fitted
            if turns and turns.get(name):
                channels.reverse()
            self.layouts[name] = (binding, channels, spec)
            audit[name] = (f"{spec.columns} × {spec.rows} · {spec.row_pitch_mm:g} × {spec.column_pitch_mm:g} mm pitch"
                           f" · fit error {error:.1f} mm · shift {shift:.1f} mm"
                           + (f" · rotation {angle:+g}°" if angle else ""))
        pads = [(p, c) for binding, channels, _ in self.layouts.values()
                for p, c in zip(binding.move(self.reference), channels, strict=True)]
        self.coverage = {}
        for item, _, binding in self.muscles:
            region = binding.move(self.reference)
            self.coverage[item["name"].lower()] = self.muscle_coverage(item["name"], region, pads, item["coverage"])
        if self.atlas is not None:
            for label, layer, neutral, _, _, _, _ in self.atlas.layers:
                if layer == "muscle":
                    self.coverage.setdefault(label.lower(), self.muscle_coverage(label, neutral, pads, ()))
        return audit

    def muscle_coverage(self, name, geometry, pads, original):
        collected = [(int(channel), weight) for channel, weight in original
                     if self.channels[int(channel)].startswith("BIP ")]
        if collected or not pads or name.lower().startswith(("frontalis", "corrugator", "orbicularis oculi")):
            return collected
        if name.lower().startswith("buccinator"):
            return []  # Anatomical layer, with no isolated surface measurement.
        locations = np.asarray([p[:2] for p, _ in pads])
        distal = np.linalg.norm(locations[:,None,:] - geometry[None,:,:2], axis=-1).min(1)
        radius = .17*self.span_units
        return [(int(channel), float(np.exp(-.5*(delta/(radius*.4))**2)))
                for (_, channel), delta in zip(pads, distal, strict=True) if delta <= radius]

    def posed_grid(self, name, points):
        binding, channels, spec = self.layouts[name]
        posed = binding.move(points)
        as_mm = self.face_span_mm / self.span_units
        limit = .15 * min(spec.row_pitch_mm, spec.column_pitch_mm)
        error = grid_pitch_error(posed * as_mm, spec)
        if error <= limit:
            return posed, channels, 0.
        # Landmark tracking may stretch the skin model through a large jaw
        # pose. Keep the calibrated geometry and report the surface mismatch.
        fitted = rigid_fit(binding.move(self.reference), posed)
        mismatch = float(np.max(np.linalg.norm(fitted-posed, axis=1))*as_mm)
        return fitted, channels, mismatch

    def frame(self, index):
        points = self.points[index]
        values = self.rms_at(index)
        parts = [FacePart("Skin", "skin", points, self.faces)]
        if self.atlas is not None:
            parts.extend(self.atlas.pose(points, self, values))
        for item, triangles, binding in self.muscles:
            if self.atlas is not None and self.atlas.covers(item["name"]):
                continue
            vertices = binding.move(points)
            # Using the same skin triangle for depth preserves attachment during expression.
            vertices[:, 2] -= item["depths"]
            coverage = self.coverage.get(item["name"].lower(), ())
            parts.append(FacePart(item["name"], "muscle", vertices, triangles, self.regional_rms(values, coverage)))
        parts.extend(eye_parts(points, self.reference, self.span_units * .13))
        contacts = []
        self.pose_constraints = {}
        for board in self.boards:
            if board["kind"] == "bipolar":
                channels = board["contactChannels"]
                meshes = []
                for i, spot in enumerate(board["contacts"]):
                    if board.get("contactTracks"):
                        track = board["contactTracks"][i]
                        n = min(len(track)-1, index / board["contactTrackStep"])
                        step = int(n)
                        samples = [track[step], track[min(step+1, len(track)-1)]]
                        amount = n-step
                    else:
                        samples, amount = [spot, spot], 0.
                    binding = face_binding(samples)
                    q = binding.move(points)
                    physical = (1-amount)*q[0] + amount*q[1]
                    correction = (1-amount)*np.asarray(samples[0].get("cameraOffset", [0,0])) + amount*np.asarray(samples[1].get("cameraOffset", [0,0]))
                    meshes.append((physical, correction))
            elif board["label"] in self.layouts:
                name = board["label"]
                posed, channels, mismatch = self.posed_grid(name, points)
                meshes = [(p, 0) for p in posed]
                if mismatch:
                    self.pose_constraints[name] = mismatch
            else:
                continue
            for channel, (point, adjustment) in zip(channels, meshes, strict=True):
                camera = point[:2]*[self.scale, -self.scale] + self.origin + adjustment
                contacts.append(FaceContact(f'{board["label"]} · {self.channels[channel]}', point, camera, values[channel]))
        return parts, contacts
