"""Bounded muscle-only MyoHand feedback, adapted from the sEMG-Hand controller.

MIT License

Copyright (c) 2025 Neuromechatronics Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import mujoco as mj
import numpy as np

from .live_pose_models import DIGITS, WRIST, PoseModel


FLEXION_JOINTS = (*DIGITS[0][2:], *(digit[i] for digit in DIGITS[1:] for i in (0, 2, 3)))
WRIST_MUSCLES = frozenset(f"{name}_r" for name in ("ECRL", "ECRB", "ECU", "FCR", "FCU", "PL", "PT", "PQ"))
MAX_EXCITATION = .20
MAX_SPEED = np.deg2rad(120.)
MAX_ACCELERATION = np.deg2rad(600.)
MAX_TARGET_AGE = .15
TRACKING_TIME_CONSTANT = .04


class MuscleHand:
    """Track 14 named flexion angles in native signed radians via 31 muscles.

    The wrist has neutral equality constraints. Other finger coordinates remain
    free. Excitation is computed from the simulator state and position targets.
    """

    position_gain = .03

    def __init__(self):
        self.pose = PoseModel("myohand", support_wrist=True)
        self.model, self.data = self.pose.model, self.pose.data
        model = self.model
        if (model.nu != 39 or model.nq != 23
                or any(model.equality(f"neutral_support_{joint}").id < 0 for joint in WRIST)):
            raise ValueError("Muscle tracking requires a neutral-supported MyoHand model")
        self.joints = np.array([self.pose.indices[name] for name in FLEXION_JOINTS])
        ranges = model.jnt_range[self.joints]
        # Preserve the legacy flexion-only target interval, including the thumb's negative sign.
        self.lower = np.r_[ranges[:2, 0], np.zeros(12)]
        self.upper = np.r_[np.zeros(2), ranges[2:, 1]]
        self.muscles = np.array([i for i in range(model.nu) if model.actuator(i).name not in WRIST_MUSCLES])
        self.activation_ids = model.actuator_actadr[self.muscles]
        if (len(self.muscles) != 31 or np.any(self.activation_ids < 0)
                or np.any(model.actuator_actnum[self.muscles] != 1)
                or np.any(model.actuator_dyntype[self.muscles] != mj.mjtDyn.mjDYN_MUSCLE)
                or np.any(model.actuator_ctrlrange[self.muscles, 0] > 0)
                or np.any(model.actuator_ctrlrange[self.muscles, 1] < MAX_EXCITATION)):
            raise ValueError("Unexpected MyoHand muscle actuators")
        self.reference = np.clip(self.data.qpos[self.joints], self.lower, self.upper)
        self.reference_velocity = np.zeros(len(self.joints))
        self.request = self.reference.copy()
        self.request_time = None
        self.status = "waiting"
        count = len(self.muscles)
        self._solution = np.zeros(count)
        self._workspace = np.empty((count, count + 7))
        self._lower_excitation = np.zeros(count)
        self._upper_excitation = np.full(count, MAX_EXCITATION)
        self._regularization = 1e-8 * np.eye(count)

    @property
    def muscle_names(self):
        return tuple(self.model.actuator(i).name for i in self.muscles)

    def reset(self):
        """Reset dynamics, feedback and the solver warm start for a new trial."""
        mj.mj_resetData(self.model, self.data)
        self._solution.fill(0.)
        self.reference[:] = np.clip(self.data.qpos[self.joints], self.lower, self.upper)
        self.reference_velocity.fill(0.)
        self.request[:] = self.reference
        self.request_time = None
        self.status = "waiting"

    def set_target(self, angles_rad):
        angles = np.asarray(angles_rad, dtype=float)
        if angles.shape != self.reference.shape:
            raise ValueError("Expected 14 flexion coordinates in native signed radians")
        if not np.isfinite(angles).all():
            self.clear_target()
            return
        self.request = np.clip(angles, self.lower, self.upper)
        self.request_time = self.data.time
        self.status = "tracking"

    def clear_target(self):
        self.request_time = None
        self.status = "invalid"

    def _advance_reference(self):
        dt = self.model.opt.timestep
        if self.request_time is not None and self.data.time - self.request_time > MAX_TARGET_AGE + 1e-9:
            self.status = "stale"
        desired = np.zeros_like(self.reference_velocity)
        if self.status == "tracking":
            tau = TRACKING_TIME_CONSTANT
            acceleration = (self.request - self.reference) / tau**2 - 2 * self.reference_velocity / tau
            desired = self.reference_velocity + dt * acceleration
        dv = MAX_ACCELERATION * dt
        # Reserve braking distance after the next semi-implicit integration step.
        positive = np.sqrt(dv**2 + 2 * MAX_ACCELERATION * (self.upper - self.reference)) - dv
        negative = np.sqrt(dv**2 + 2 * MAX_ACCELERATION * (self.reference - self.lower)) - dv
        low = np.maximum(np.maximum(-MAX_SPEED, self.reference_velocity - dv), -negative)
        high = np.minimum(np.minimum(MAX_SPEED, self.reference_velocity + dv), positive)
        if np.any(low > high + 1e-8):
            raise RuntimeError("Muscle reference lost braking feasibility")
        self.reference_velocity = np.clip(desired, low, high)
        self.reference = np.clip(self.reference + dt * self.reference_velocity, self.lower, self.upper)

    def step(self):
        model, data = self.model, self.data
        self._advance_reference()
        mj.mj_forward(model, data)

        # Convert native muscle gain and sparse tendon moments to joint torque per activation.
        matrix = np.empty((len(self.joints), len(self.muscles)))
        moments = np.zeros(model.nv)
        for column, actuator in enumerate(self.muscles):
            gain = mj.mju_muscleGain(data.actuator_length[actuator], data.actuator_velocity[actuator],
                                     model.actuator_lengthrange[actuator], model.actuator_acc0[actuator],
                                     model.actuator_gainprm[actuator, :9])
            start = data.moment_rowadr[actuator]
            row = slice(start, start + data.moment_rownnz[actuator])
            moments.fill(0.)
            moments[data.moment_colind[row]] = data.actuator_moment[row]
            matrix[:, column] = moments[self.joints] * gain

        joints = self.joints
        passive_actuation = data.qfrc_actuator[joints] - matrix @ data.act[self.activation_ids]
        torque = (self.position_gain * (self.reference - data.qpos[joints]) - .0173 * data.qvel[joints]
                  + data.qfrc_bias[joints] - data.qfrc_passive[joints] - passive_actuation)
        hessian = np.ascontiguousarray(matrix.T @ matrix + self._regularization)
        rank = mj.mju_boxQP(self._solution, self._workspace, None, hessian, -(matrix.T @ torque),
                            self._lower_excitation, self._upper_excitation)
        if rank < 0 or not np.isfinite(self._solution).all():
            raise RuntimeError("Muscle excitation allocation failed")
        data.ctrl[:] = 0.
        data.ctrl[self.muscles] = np.clip(self._solution, 0., MAX_EXCITATION)
        mj.mj_step(model, data)
        if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                or not np.isfinite(data.act).all() or np.any(data.warning.number)):
            raise RuntimeError("MyoHand dynamics reported an invalid state or warning")
