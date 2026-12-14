"""Retarget MediaPipe's calibrated body landmarks to the right MyoArm."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .live_pose_models import ARM

# Columns are anatomical right, up, and posterior in the MyoArm scene.
MODEL_TORSO = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP = (11, 12, 14, 16, 23, 24)


def unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if np.isfinite(length) and length > .001 else None


def torso_alignment(landmarks):
    shoulders = landmarks[[LEFT_SHOULDER, RIGHT_SHOULDER]]
    hips = landmarks[[LEFT_HIP, RIGHT_HIP]]
    hips = hips[np.isfinite(hips).all(axis=1)]
    if not len(hips):
        return None
    return shoulder_alignment(shoulders, shoulders.mean(axis=0) - hips.mean(axis=0))


def shoulder_alignment(shoulders, vertical):
    """World to model rotation from left/right shoulders and a measured up direction."""
    right = unit(shoulders[1] - shoulders[0])
    up = unit(vertical)
    if right is None or up is None:
        return None
    posterior = unit(np.cross(right, up))
    if posterior is None:
        return None
    frame = np.column_stack((right, np.cross(posterior, right), posterior))
    return MODEL_TORSO @ frame.T


class OpticalArm:
    """Fit observed arm directions while retaining unobserved coordinates."""

    def __init__(self, pose_model, side="r"):
        self.pose_model = pose_model
        self.side = side
        joints = np.array([pose_model.indices[name[:-1] + side] for name in ARM])
        self.ids = pose_model.model.jnt_qposadr[joints]
        self.anchors = [joints[0], joints[-1], pose_model.indices["flexion_" + side]]
        self.fit = mj.MjData(pose_model.model)

    def _fit(self, target, indices, directions, seed):
        lo, hi = self.pose_model.lo[indices], self.pose_model.hi[indices]
        self.fit.qpos[:] = target
        previous = target[indices].copy()
        start = np.clip(previous, lo + 1e-5, hi - 1e-5)

        def residual(q):
            self.fit.qpos[indices] = q
            self.pose_model.apply_couplings(self.fit.qpos)
            mj.mj_kinematics(self.pose_model.model, self.fit)
            segments = np.diff(self.fit.xanchor[self.anchors], axis=0)[:len(directions)]
            return (segments / np.linalg.norm(segments, axis=1, keepdims=True) - directions).ravel()

        def objective(q):
            return np.r_[residual(q), .025 * (q - previous)]

        # Near neutral, the elevation plane is unobservable and the lower joint
        # bound can trap a warm start. Seed large moves with the observed direction.
        start_error = np.linalg.norm(residual(start))
        if start_error > .15:
            guess = np.clip(seed, lo + 1e-5, hi - 1e-5)
            if np.linalg.norm(residual(guess)) < start_error:
                start = guess
        fit = least_squares(objective, start, bounds=(lo, hi), max_nfev=12, gtol=1e-4)
        if np.max(np.linalg.norm(residual(fit.x).reshape(-1, 3), axis=1)) > .34:
            return False
        target[indices] = fit.x
        return True

    def update(self, target, landmarks, alignment):
        points = [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST] if self.side == "r" else [11, 13, 15]
        shoulder, elbow, wrist = landmarks[points]
        upper, forearm = unit(elbow - shoulder), unit(wrist - elbow)
        if upper is None:
            return "arm holding"
        flexion = None
        if forearm is not None:
            flexion = np.arctan2(np.linalg.norm(np.cross(upper, forearm)), upper @ forearm)
        shoulder_fit = False
        if alignment is not None:
            model_upper = alignment @ upper
            lateral, posterior, vertical = model_upper
            elevation = np.arccos(np.clip(-vertical, -1., 1.))
            plane = np.arctan2(-posterior, -lateral if self.side == "r" else lateral)
            shoulder_seed = [elevation, plane]
        if alignment is not None and flexion is not None and .2 < flexion < np.pi - .2:
            seed = [*shoulder_seed, target[self.ids[2]], flexion]
            if self._fit(target, self.ids, np.array([model_upper, alignment @ forearm]), seed):
                return "shoulder + elbow"
        # A straight arm supplies no reliable plane for shoulder twist.
        if alignment is not None:
            shoulder_fit = self._fit(target, self.ids[:2], model_upper[None, :], shoulder_seed)
        if flexion is not None:
            hinge = self.ids[-1]
            target[hinge] = np.clip(flexion, self.pose_model.lo[hinge], self.pose_model.hi[hinge])
            return "shoulder + elbow" if shoulder_fit else "elbow only"
        return "shoulder only" if shoulder_fit else "arm holding"
