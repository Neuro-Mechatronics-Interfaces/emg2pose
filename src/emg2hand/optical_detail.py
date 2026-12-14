"""Optical head and hand motion in the bilateral MyoSim torso frame."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from emg2hand.live_pose_models import ARM_ALIASES, DIGITS, TIPS, WRIST, palm_frame


def joint(model, key, side):
    name = key[:-1] + side
    i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
    if i < 0 and side == "r":
        i = model.joint(ARM_ALIASES[key]).id
    if i < 0:
        raise ValueError(f"Missing {name}")
    return i


def standing_pose(model):
    """Illustrative relaxed stance in degrees, within the rig's hinge limits."""
    q = model.qpos0.copy()
    angles = dict(shoulder_elv=4, elv_angle=-14, elbow_flexion=9, pro_sup=5,
                  mp_flexion=-10, ip_flexion=-8)
    if mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "hip_flexion_r") >= 0:
        angles.update(hip_adduction=-4, hip_rotation=-6, hip_flexion=2, knee_angle=4, ankle_angle=2)
    for i in range(2, 6):
        angles.update({f"mcp{i}_flexion": 10 + 3 * (i-2), f"pm{i}_flexion": 16 + 4 * (i-2),
                       f"md{i}_flexion": 7 + 2 * (i-2)})
    for side in ("r", "l"):
        for key, value in angles.items():
            i = joint(model, key + "_r", side)
            q[model.jnt_qposadr[i]] = np.clip(np.deg2rad(value), *model.jnt_range[i])
    return q


class Head:
    """Fit a rigid rotation to matching facial points relative to the torso."""

    def __init__(self):
        self.reference = None
        self.rotation = np.eye(3)

    def update(self, body, alignment):
        if alignment is None:
            return False
        # Nose, eye centres, ears and mouth corners from the 33-point pose.
        face = body[[0, 2, 5, 7, 8, 9, 10]] @ alignment.T
        ref = face if self.reference is None else self.reference
        valid = np.isfinite(ref).all(1) & np.isfinite(face).all(1)
        if valid.sum() < 3:
            return False
        a, b = ref[valid], face[valid]
        a, b = a - a.mean(0), b - b.mean(0)
        u, s, vt = np.linalg.svd(b.T @ a)
        if s[1] < .0001:
            return False
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        rotation = u @ vt
        if np.sqrt(np.mean(np.sum((a @ rotation.T - b)**2, axis=1))) > .025:
            return False
        if self.reference is None:
            self.reference = face.copy()
        self.rotation = rotation
        return True

    def render(self, model, data):
        # The skull and cervical meshes have no native hinges. Split rotation
        # across two virtual pivots, matching skin body frames and bone meshes.
        crown = data.body("head").xpos.copy()
        base = crown - [0, 0, .095]
        half = Rotation.from_rotvec(.5 * Rotation.from_matrix(self.rotation).as_rotvec()).as_matrix()
        for name, r in (("neck", half), ("head", self.rotation)):
            i = model.body(name).id
            shift = base + half @ (crown - base) - r @ crown
            data.xpos[i] = r @ data.xpos[i] + shift
            data.xmat[i] = (r @ data.xmat[i].reshape(3, 3)).ravel()
            items = model.geom_bodyid == i
            data.geom_xpos[items] = data.geom_xpos[items] @ r.T + shift
            data.geom_xmat[items] = (r @ data.geom_xmat[items].reshape(-1, 3, 3)).reshape(-1, 9)


class Hand:
    """Fit one anatomical side using model-native anchors and angular axes."""

    def __init__(self, model, side):
        self.model = model
        self.data = mj.MjData(model)
        self.wrist = np.array([joint(model, key, side) for key in WRIST])
        self.digits = np.array([[joint(model, key, side) for key in keys] for keys in DIGITS])
        self.tips = [model.site(key[:-1] + side).id for key in TIPS]
        self.anchors = self.digits[:, [0, 2, 3]]

    def points(self):
        p = np.empty((21, 3))
        p[0] = self.data.xanchor[self.wrist[-1]]
        fingers = p[1:].reshape(5, 4, 3)
        fingers[:, :3] = self.data.xanchor[self.anchors]
        fingers[:, 3] = self.data.site_xpos[self.tips]
        return p

    def forward(self):
        mj.mj_kinematics(self.model, self.data)
        return self.points()

    def step(self, ids, delta):
        index = self.model.jnt_qposadr[ids]
        bounds = self.model.jnt_range[ids]
        self.data.qpos[index] = np.clip(self.data.qpos[index] + np.clip(delta, -.65, .65),
                                        bounds[..., 0], bounds[..., 1])

    def fit_wrist(self, desired):
        for _ in range(6):
            _, basis = palm_frame(self.forward())
            error = Rotation.from_matrix(desired @ basis.T).as_rotvec()
            if np.linalg.norm(error) < .01:
                break
            axes = self.data.xaxis[self.wrist]
            self.step(self.wrist, np.linalg.solve(axes @ axes.T + .005 * np.eye(3), axes @ error))
        _, basis = palm_frame(self.forward())
        return Rotation.from_matrix(desired @ basis.T).magnitude() < .55

    def fit_digits(self, observed, basis):
        # Segment directions remove participant-specific bone lengths. Solve
        # all five four-hinge chains together with damped least squares.
        segments = np.diff(observed[1:].reshape(5, 4, 3), axis=1)
        lengths = np.linalg.norm(segments, axis=2)
        valid = (lengths > .001) & (lengths < .15)
        if not valid.any():
            return np.zeros(5, bool)
        local = np.divide(segments, lengths[..., None], where=valid[..., None],
                          out=np.zeros_like(segments)) @ basis
        _, model_basis = palm_frame(self.forward())
        desired = local @ model_basis.T
        # Only upstream hinge axes can rotate each segment.
        chain = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], bool)
        for _ in range(7):
            actual = np.diff(self.forward()[1:].reshape(5, 4, 3), axis=1)
            actual /= np.linalg.norm(actual, axis=2, keepdims=True)
            residual = (desired - actual) * valid[..., None]
            if np.max(abs(residual)) < .005:
                break
            jac = np.cross(self.data.xaxis[self.digits][:, None], actual[:, :, None])
            jac *= (valid[:, :, None] & chain)[..., None]
            jac = jac.transpose(0, 1, 3, 2).reshape(5, 9, 4)
            jt = jac.transpose(0, 2, 1)
            delta = np.linalg.solve(jt @ jac + .02 * np.eye(4), jt @ residual.reshape(5, 9, 1))
            self.step(self.digits, delta[..., 0])
        actual = np.diff(self.forward()[1:].reshape(5, 4, 3), axis=1)
        actual /= np.linalg.norm(actual, axis=2, keepdims=True)
        error = np.sum((desired - actual)**2, axis=2) * valid
        return (valid.sum(1) >= 2) & (error.sum(1) < .19 * valid.sum(1))

    def update(self, target, points, alignment):
        if points is None:
            return "hand held"
        span = np.linalg.norm(points[5] - points[17])
        length = np.linalg.norm(points[9] - points[0])
        if not (.005 < span < .25 and .005 < length < .25):
            return "palm held"
        try:
            _, basis = palm_frame(points)
        except ValueError:
            return "palm held"
        self.data.qpos[:] = target
        wrist = alignment is not None and self.fit_wrist(alignment @ basis)
        idx = self.model.jnt_qposadr[self.wrist]
        if wrist:
            target[idx] = self.data.qpos[idx]
        else:
            self.data.qpos[idx] = target[idx]
        accepted = self.fit_digits(points, basis)
        idx = self.model.jnt_qposadr[self.digits[accepted]]
        target[idx] = self.data.qpos[idx]
        return f"{'wrist' if wrist else 'wrist held'}, {accepted.sum()}/5 digits"
