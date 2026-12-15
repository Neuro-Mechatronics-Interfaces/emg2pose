"""Offline right-hand trajectories using the optional MyoHand desktop backend.

Directions use the PoseModel palm basis. Angles are signed native hinge radians
in DIGITS order, not unsigned optical bends. No state is shared across gaps.
"""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .live_pose_models import DIGITS
from .muscle_hand import FLEXION_JOINTS

JOINT_NAMES = tuple(name for group in DIGITS for name in group)
FLEX = np.array([JOINT_NAMES.index(name) for name in FLEXION_JOINTS])


def palm_bases(points):
    """Vectorized palm_frame. Missing or degenerate palms remain invalid."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (21, 3):
        raise ValueError("Expected (frames, 21, 3) landmarks in metres")
    forward = p[:, 9] - p[:, 0]
    normal = np.cross(forward, p[:, 5] - p[:, 17])
    for v, eps in ((forward, 1e-6), (normal, 1e-8)):
        size = np.linalg.norm(v, axis=1, keepdims=True)
        v /= np.where(size > eps, size, np.nan)
    return np.stack((forward, np.cross(normal, forward), normal), axis=2)


class MyoDigits:
    """Batched forward and inverse kinematics using the installed model's hinge axes."""

    def __init__(self, pose):
        self.groups = np.stack(pose.groups)
        model = pose.model
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        if not np.allclose(data.xanchor[self.groups[:, 0]], data.xanchor[self.groups[:, 1]]):
            raise ValueError("Expected coincident proximal hinges")
        self.axis = data.xaxis[self.groups] @ pose.digit_basis
        self.neutral = pose.base[self.groups]
        self.lo = pose.lo[self.groups]
        self.hi = pose.hi[self.groups]
        self.rest = np.stack([pose.digit_directions(q, j) for j, q in enumerate(self.neutral)])

    def _chain(self, angles, digits, jacobian=False):
        q = angles - self.neutral[digits]
        axis = self.axis[digits]
        dirs = self.rest[digits]
        local = Rotation.from_rotvec((q[..., None] * axis).reshape(-1, 3)).as_matrix()
        local = local.reshape(-1, 4, 3, 3)
        r = np.broadcast_to(np.eye(3), (len(q), 3, 3))
        output = np.empty_like(dirs)
        axes = np.empty_like(axis)
        for j in range(4):
            axes[:, j] = (r @ axis[:, j, :, None])[:, :, 0]
            r = r @ local[:, j]
            if j:
                output[:, j - 1] = (r @ dirs[:, j - 1, :, None])[:, :, 0]
        if not jacobian:
            return output
        jac = np.cross(axes[:, None, :, :], output[:, :, None, :])
        jac[:, 0, 2:] = 0
        jac[:, 1, 3:] = 0
        return output, jac.transpose(0, 1, 3, 2).reshape(-1, 9, 4)

    def directions(self, radians):
        q = np.asarray(radians, float)
        if q.ndim != 2 or q.shape[1] != 20:
            raise ValueError("Expected 20 native angles per frame")
        digits = np.tile(np.arange(5), len(q))
        x = q.reshape(-1, 4)
        ok = np.isfinite(x).all(1)
        result = np.full((len(x), 3, 3), np.nan)
        if ok.any():
            result[ok] = self._chain(x[ok], digits[ok])
        return result.reshape(-1, 5, 3, 3)

    def inverse(self, points, *, max_error_deg=20.0):
        """Each digit is fit independently from that frame, without temporal smoothing."""
        basis = palm_bases(points)
        bones = np.diff(np.asarray(points)[:, 1:].reshape(-1, 5, 4, 3), axis=2)
        length = np.linalg.norm(bones, axis=-1, keepdims=True)
        desired = (bones @ basis[:, None]) / np.where(length > 0.001, length, np.nan)
        directions = desired.reshape(-1, 3, 3)
        rows = np.flatnonzero(np.isfinite(directions).all((1, 2)))
        result = np.full((len(directions), 4), np.nan)
        error = np.full(len(directions), np.nan)
        for offset in range(0, len(rows), 4096):
            ix = rows[offset : offset + 4096]
            digits = ix % 5
            goal = directions[ix]
            q = self.neutral[digits].copy()
            for _ in range(9):
                pred, jac = self._chain(q, digits, True)
                jt = jac.transpose(0, 2, 1)
                delta = np.linalg.solve(jt @ jac + 0.015 * np.eye(4), jt @ (goal - pred).reshape(-1, 9, 1))
                q = np.clip(q + np.clip(delta[:, :, 0], -0.65, 0.65), self.lo[digits], self.hi[digits])
            pred, jac = self._chain(q, digits, True)
            arc = np.arccos(np.clip((pred * goal).sum(-1), -1, 1))
            error[ix] = np.degrees(np.sqrt(np.mean(arc**2, axis=1)))
            accepted = (error[ix] <= max_error_deg) & (np.linalg.matrix_rank(jac) == 4)
            result[ix[accepted]] = q[accepted]
        return result.reshape(-1, 20), error.reshape(-1, 5)

    def retarget(self, radians, palm, lengths):
        """Place model directions at the supplied finger roots in camera metres."""
        basis = palm_bases(palm)
        dirs = self.directions(radians) @ basis[:, None].transpose(0, 1, 3, 2)
        size = np.broadcast_to(lengths, dirs.shape[:-1])
        if np.any(np.isfinite(size) & (size <= 0)):
            raise ValueError("Segment lengths must be positive")
        result = np.array(palm, dtype=float, copy=True, order="C")
        fingers = result[:, 1:].reshape(-1, 5, 4, 3)
        fingers[:, :, 1:] = fingers[:, :, :1] + np.cumsum(dirs * size[..., None], axis=2)
        return result


def anchor_correct(predicted, residual_left, residual_right, fraction):
    """Carry endpoint registration residuals in camera metres into a bounded gap.

    Each residual is the observed anchor minus its own retargeted pose.
    This is an optical correction, not a change to the muscle simulation.
    """
    x, left, right = (np.asarray(v, dtype=float) for v in (predicted, residual_left, residual_right))
    u = np.asarray(fraction, dtype=float)
    if (
        x.ndim != 3
        or x.shape[1:] != (21, 3)
        or x.shape != left.shape
        or x.shape != right.shape
        or u.shape != (len(x),)
        or not np.isfinite(u).all()
        or np.any((u < 0) | (u > 1))
    ):
        raise ValueError("Expected paired hand trajectories and bounded interpolation weights")
    return x + left + u[:, None, None] * (right - left)


def track_gap(hand, times, target):
    """Simulate an isolated trajectory from a measured pose at index zero.

    Only the 14 supported flexion coordinates are sent to the controller.
    Remaining digit hinges evolve freely. Returns all 20 coordinates, 31
    simulated muscle activations, and the actual integration times.
    """
    t, q = np.asarray(times, float), np.asarray(target, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or q.shape != (len(t), 20)
        or not np.isfinite(t).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Need finite time and all 20 joint targets")
    model, data = hand.model, hand.data
    dt = model.opt.timestep
    if np.any(np.diff(t) < dt) or np.any(np.diff(t) > 0.1):
        raise ValueError("Unsupported sample interval")
    ids = np.concatenate(hand.pose.groups)
    hand.reset()
    data.qpos[ids] = np.clip(q[0], hand.pose.lo[ids], hand.pose.hi[ids])
    hand.reference[:] = np.clip(q[0, FLEX], hand.lower, hand.upper)
    hand.reference_velocity.fill(0)
    hand.set_target(hand.reference)
    mj.mj_forward(model, data)
    steps = np.rint((t - t[0]) / dt).astype(int)
    angles = np.empty_like(q)
    activations = np.empty((len(t), len(hand.muscles)))
    for i, stop in enumerate(steps):
        if i:
            hand.set_target(q[i, FLEX])
            for _ in range(stop - steps[i - 1]):
                hand.step()
        angles[i] = data.qpos[ids]
        activations[i] = data.act[hand.activation_ids]
    return angles, activations, t[0] + steps * dt
