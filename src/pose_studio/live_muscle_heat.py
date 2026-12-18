"""Illustrative tendon heating based on the model's motion-related pull directions."""
import math

import mujoco as mj
import numpy as np


class MotionHeat:
    """Display a dimensionless cue, independent of the position controller."""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.actuators = np.flatnonzero(model.actuator_trntype == mj.mjtTrn.mjTRN_TENDON)
        self.tendons = model.actuator_trnid[self.actuators, 0]
        self.names = [model.actuator(i).name for i in self.actuators]
        self.score = np.zeros(len(self.actuators))
        self.heat = self.score.copy()
        self.velocity = np.zeros(model.nv)
        self.previous_q = None
        self.previous_time = None

    def observe(self, q, timestamp):
        previous_q, previous_time = self.previous_q, self.previous_time
        self.previous_q, self.previous_time = q.copy(), timestamp
        dt = timestamp - previous_time if previous_time is not None else 0
        if not .002 <= dt <= .25:
            self.velocity.fill(0)
            self.score.fill(0)
            return
        blend = -math.expm1(-dt / .09)
        velocity_change = blend * (np.clip((q - previous_q) / dt, -12, 12) - self.velocity)
        self.velocity += velocity_change
        data = self.data
        data.qpos[:] = q
        data.qvel[:] = self.velocity
        data.qacc[:] = np.clip(velocity_change / dt, -40, 40)
        mj.mj_inverse(self.model, data)
        moving = data.qfrc_inverse.copy()
        data.qvel.fill(0)
        data.qacc.fill(0)
        mj.mj_inverse(self.model, data)
        demand = moving - data.qfrc_inverse
        for out, actuator in enumerate(self.actuators):
            start = data.moment_rowadr[actuator]
            stop = start + data.moment_rownnz[actuator]
            # The MuJoCo muscle pulls with negative tensile force on its path.
            pull = -data.actuator_moment[start:stop]
            norm = np.linalg.norm(pull)
            aligned = float(pull @ demand[data.moment_colind[start:stop]]) if norm > 1e-8 else 0.
            positive = max(0., aligned)
            self.score[out] = positive / (positive + .04 * norm) if positive else 0.

    def paint(self, dt, fresh):
        target = self.score if fresh else 0.
        tau = np.where(target > self.heat, 1.0, 2.5)
        self.heat += (target - self.heat) * -np.expm1(-min(dt, .1) / tau)
        cold = np.array([.28, .40, .55, .32])
        warm = np.array([1., .34, .10, 1.])
        tendon_heat = np.zeros(self.model.ntendon)
        np.maximum.at(tendon_heat, self.tendons, self.heat)
        self.model.tendon_rgba[self.tendons] = cold + (warm - cold) * tendon_heat[self.tendons, None]
        if len(self.heat) and np.max(self.heat) > .02:
            peak = int(np.argmax(self.heat))
            return f"{self.names[peak]}  {self.heat[peak]:.2f} / 1"
        return "No sustained motion-related pull"
