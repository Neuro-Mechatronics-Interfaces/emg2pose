"""Register the forearm strip design to the same triangles as the avatar skin."""

import hashlib
import json

import mujoco as mj
import numpy as np


def load_sleeve(path, arm_path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("time_s", "sdk_frame_id", "xy_mm", "strips", "regions",
                                        "electrode_ids", "channels", "rms_uv", "valid", "scale_uv", "binding")}
    with np.load(arm_path, allow_pickle=False) as motion:
        if (not np.array_equal(data["time_s"], motion["time_s"])
                or not np.array_equal(data["sdk_frame_id"], motion["sdk_frame_id"])):
            raise ValueError("Sleeve recording and arm playback must share the same capture frames")
    frames = data["sdk_frame_id"]
    if (frames.shape != data["time_s"].shape or frames.ndim != 1 or not np.issubdtype(frames.dtype, np.integer)
            or np.any(frames[1:] <= frames[:-1])):
        raise ValueError("Expected increasing camera frame IDs")
    channels = data["channels"]
    electrodes = data["electrode_ids"]
    groups = np.arange(len(data["regions"]))
    n = len(channels)
    dims = (len(data["time_s"]), n)
    if (len(groups) != 5 or data["xy_mm"].shape != (n, 2)
            or data["strips"].shape != (n,) or not np.array_equal(np.unique(data["strips"]), groups)
            or len(np.unique(electrodes)) != n or len(np.unique(channels)) != n
            or electrodes.shape != channels.shape or data["rms_uv"].shape != dims or data["valid"].shape != dims
            or data["valid"].dtype != bool or not np.isfinite(data["xy_mm"]).all()
            or not np.isfinite(data["rms_uv"]).all() or (data["rms_uv"] < 0).any()
            or data["scale_uv"].shape != (2,) or not np.isfinite(data["scale_uv"]).all()
            or not 0 <= data["scale_uv"][0] < data["scale_uv"][1]
            or not str(data["binding"].item()).strip()):
        raise ValueError("Invalid sleeve geometry, contact IDs, or RMS values")
    return data


def load_placement(path, arm_path):
    placement = json.loads(path.read_text(encoding="utf-8"))
    if placement["arm_archive_sha256"] != hashlib.sha256(arm_path.read_bytes()).hexdigest():
        raise ValueError("Sleeve placement was fitted to a different arm recording")
    distal, proximal = np.asarray(placement["backing_fractions"], dtype=float)
    roll, twist = float(placement["roll_deg"]), float(placement["twist_deg"])
    if not (0 < distal < proximal < 1 and np.isfinite([roll, twist]).all()
            and abs(roll) <= 180 and abs(twist) <= 120):
        raise ValueError("Invalid camera-fitted sleeve offsets")
    return dict(fractions=(distal, proximal), roll_deg=roll, twist_deg=twist,
                summary=str(placement["summary"]), placement_binding=str(placement["binding"]))


def unit(v):
    return v / np.linalg.norm(v)


def forearm_frame(model):
    """Wrist origin, proximal axis and the BRD/volar axes in neutral model space."""
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    elbow, wrist = [data.xanchor[model.joint(name).id] * 1000
                     for name in ("elbow_flexion_r", "flexion_r")]
    proximal = unit(elbow - wrist)
    midpoint = (elbow + wrist) / 2

    def route(name):
        index = model.tendon(name + "_tendon").id
        start, count = data.ten_wrapadr[index], data.ten_wrapnum[index]
        points = data.wrap_xpos.reshape(-1, 3)[start:start + count] * 1000
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        values = np.linspace(0., distance[-1], 201)
        samples = np.column_stack([np.interp(values, distance, points[:, i]) for i in range(3)])
        offset = samples - midpoint
        axial = offset @ proximal
        hit = np.argmin(np.abs(axial))
        return offset[hit] - axial[hit] * proximal

    radial = unit(route("BRD"))
    around = np.cross(proximal, radial)
    if around @ (route("FCR") + route("FCU") - route("ECU") - route("EDC3")) < 0:
        around = -around
    return wrist, np.column_stack((radial, around, proximal)), float(np.linalg.norm(elbow - wrist))


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class SkinSlice:
    """Intersect a wrist-normal plane with triangles, then cast radial rays."""

    def __init__(self, vertices, faces, station):
        triangles = vertices[faces]
        heights = triangles[:, :, 2] - station
        above = heights > 0
        intersected = above.any(axis=1) & ~above.all(axis=1)
        self.faces = faces[intersected]
        heights = heights[intersected]
        triangles = triangles[intersected]
        edge = above[intersected] != np.roll(above[intersected], -1, axis=1)
        row, a = np.where(edge)
        b = (a + 1) % 3
        weight = heights[row, a] / (heights[row, a] - heights[row, b])
        weights = np.zeros((len(row), 3))
        weights[np.arange(len(row)), a] = 1 - weight
        weights[np.arange(len(row)), b] = weight
        points = np.sum(triangles[row, :, :2] * weights[:, :, None], axis=1).reshape(-1, 2, 2)
        if not len(points):
            raise ValueError(f"Skin has no forearm contour at {station:.1f} mm from the wrist")
        self.weights = weights.reshape(-1, 2, 3)
        self.a, self.b = points[:, 0], points[:, 1]
        self.delta = self.b - self.a
        self.angles = np.linspace(0., 2 * np.pi, 181)
        r, _, _ = self.ray(self.angles)
        contour = np.column_stack((np.cos(self.angles), np.sin(self.angles))) * r[:, None]
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(contour, axis=0), axis=1))]

    def ray(self, angles):
        rays = np.column_stack((np.cos(angles), np.sin(angles)))
        denominator = cross2(rays[:, None], self.delta)
        with np.errstate(divide="ignore", invalid="ignore"):
            radius = cross2(self.a, self.delta) / denominator
            fraction = cross2(self.a, rays[:, None]) / denominator
        good = (radius > 2) & (radius < 95) & (fraction >= -1e-8) & (fraction <= 1 + 1e-8)
        ranges = np.where(good, radius, np.inf)
        picked = np.argmin(ranges, axis=1)
        row = np.arange(len(rays))
        hit = ranges[row, picked]
        if not np.isfinite(hit).all():
            raise ValueError("A sleeve cast missed the forearm surface")
        return hit, picked, np.clip(fraction[row, picked], 0, 1)

    def contact(self, strip_fraction, x_mm, roll):
        perimeter = self.arc[-1]
        origin = np.interp(roll % (2 * np.pi), self.angles, self.arc)
        distance = (origin + perimeter * strip_fraction + x_mm) % perimeter
        angle = np.interp(distance, self.arc, self.angles)
        _, hit, amount = self.ray(np.array([angle]))
        i, t = hit[0], amount[0]
        return self.faces[i], (1 - t) * self.weights[i, 0] + t * self.weights[i, 1]


def cast_sleeve(model, vertices, faces, forearm_weights, sleeve, pack):
    origin, axes, length = forearm_frame(model)
    local = (vertices - origin) @ axes
    forearm = faces[(forearm_weights[faces].mean(axis=1) > .27)]
    xy = sleeve["xy_mm"].copy()
    xy[:, 1] -= xy[:, 1].min()
    design_span = float(np.ptp(xy[:, 1]))
    camera_fit = sleeve.get("fractions")
    offset = sleeve.get("wrist_offset_mm")
    if camera_fit:
        first, last = camera_fit
        span = (last - first) * length
        xy[:, 1] *= span / design_span
        if offset is None:
            offset = first * length
    else:
        span = design_span
    if offset is None:
        offset = (length - span) / 2
    roll = np.deg2rad(sleeve.get("roll_deg", 0.))
    twist = np.deg2rad(sleeve.get("twist_deg", 0.))
    if offset < 7 or offset + span > length - 7:
        raise ValueError("The sleeve spans outside the usable wrist–elbow interval")
    xy[:, 1] += offset
    strips = sleeve["strips"]
    center = int(np.flatnonzero(sleeve["regions"] == "Brachioradialis").item())
    slices = {}
    vertex_indices, weights, contact_ids = [], [], []

    def point(group, lateral, axial, electrode=-1):
        key = round(float(axial), 6)
        if key not in slices:
            slices[key] = SkinSlice(local, forearm, axial)
        angle = roll + twist * np.clip((axial - offset) / span, 0., 1.)
        ids, bary = slices[key].contact((group - center) / len(sleeve["regions"]), lateral, angle)
        vertex_indices.append(ids)
        weights.append(bary)
        contact_ids.append(electrode)

    for group in range(len(sleeve["regions"])):
        selected = np.flatnonzero(strips == group)
        strip = xy[selected]
        x = strip[:, 0] - np.mean(strip[:, 0])
        rows = np.linspace(strip[:, 1].min() - 4., strip[:, 1].max() + 4., 30)
        # Reuse the surface at each ribbon row. A center column follows the
        # transverse skin curvature rather than spanning a flat chord.
        columns = [x.min() - 4., 0., x.max() + 4.]
        for a, b in zip(rows[:-1], rows[1:]):
            for left, right in zip(columns[:-1], columns[1:]):
                for dx, z in ((left, a), (right, a), (right, b), (left, a), (right, b), (left, b)):
                    point(group, dx, z)
        for i, (dx, z) in zip(selected, np.column_stack((x, strip[:, 1])), strict=True):
            circle = np.column_stack((np.cos(np.arange(9) * np.pi / 4), np.sin(np.arange(9) * np.pi / 4)))
            for a, b in zip(circle[:-1], circle[1:]):
                point(group, dx, z, i)
                point(group, dx + 2.9 * a[0], z + 2.9 * a[1], i)
                point(group, dx + 2.9 * b[0], z + 2.9 * b[1], i)

    return dict(indices=pack(vertex_indices), weights=pack(weights), contactIds=pack(contact_ids),
                rms=pack(sleeve["rms_uv"]), valid=pack(sleeve["valid"]), scale=sleeve["scale_uv"].tolist(),
                channels=sleeve["channels"].tolist(), electrodes=sleeve["electrode_ids"].tolist(),
                groups=strips.tolist(), regions=sleeve["regions"].tolist(),
                cadMm=sleeve["xy_mm"].tolist(), binding=str(np.asarray(sleeve["binding"]).item()),
                placementBinding=sleeve.get("placement_binding", ""), bindingVerified=sleeve.get("binding_verified", False),
                rollDeg=float(np.rad2deg(roll)), twistDeg=float(np.rad2deg(twist)),
                offsetMm=round(float(offset), 1),
                spanMm=round(span, 1), designSpanMm=round(design_span, 1), forearmMm=round(length, 1),
                placement=sleeve.get("summary", ""), cameraFit=bool(camera_fit))
