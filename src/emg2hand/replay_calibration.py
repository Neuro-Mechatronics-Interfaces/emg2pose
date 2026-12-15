"""Per-recording controller tuning for offline MyoHand experiments only."""

from dataclasses import dataclass, replace

import numpy as np

from .muscle_hand import MuscleHand
from .myohand_trajectory import FLEX, track_gap


@dataclass(frozen=True)
class ReplaySettings:
    """Relative simulator parameters, not identified physiological properties."""

    gain: float = 1.0
    force: float = 1.0
    activation_time: float = 1.0
    preview_s: float = 0.0

    def __post_init__(self):
        if not (
            0.5 <= self.gain <= 8
            and 0.75 <= self.force <= 1.25
            and 0.7 <= self.activation_time <= 1.3
            and 0 <= self.preview_s <= 0.15
        ):
            raise ValueError("Replay settings outside the study range")


class CalibrationReplay:
    """Own a separate simulator so tuning never changes the live or default hand."""

    def __init__(self):
        self.hand = MuscleHand()
        model, ids = self.hand.model, self.hand.muscles
        self.force = model.actuator_gainprm[ids, 2].copy()
        self.tau = model.actuator_dynprm[ids, :2].copy()
        if (self.force <= 0).any() or not np.array_equal(self.force, model.actuator_biasprm[ids, 2]):
            raise ValueError("Expected explicit matching active and passive muscle forces")

    def run(self, settings, times, targets):
        """Preview only predictions within this gap, never subsequent measurements."""
        model, ids = self.hand.model, self.hand.muscles
        self.hand.position_gain = MuscleHand.position_gain * settings.gain
        model.actuator_gainprm[ids, 2] = self.force * settings.force
        model.actuator_biasprm[ids, 2] = self.force * settings.force
        model.actuator_dynprm[ids, :2] = self.tau * settings.activation_time
        command = np.asarray(targets, dtype=float).copy()
        t = np.asarray(times, dtype=float)
        if settings.preview_s:
            for j in FLEX:
                command[1:, j] = np.interp(t[1:] + settings.preview_s, t, command[:, j])
        return track_gap(self.hand, t, command)


def calibration_segments(times, angles, *, count=10, samples=21):
    """Pick non-overlapping, complete clips spread over the training take."""
    if samples < 2 or count < 1 or angles.shape != (len(times), 20):
        raise ValueError("Invalid calibration request")
    valid = np.isfinite(angles).all(1)
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    starts = [i for a, b in runs for i in range(a, b - samples + 1, samples)]
    if len(starts) < count:
        raise ValueError("Not enough complete training clips")
    return [
        slice(starts[i], starts[i] + samples) for i in np.linspace(0, len(starts) - 1, count, dtype=int)
    ]


def tune(replay, times, angles):
    """Two-stage grid search on the source take. Equal weight for each clip."""
    segments = calibration_segments(times, angles)
    evaluations = {}

    def score(settings):
        if settings not in evaluations:
            errors = []
            for s in segments:
                q, _, _ = replay.run(settings, times[s], angles[s])
                errors.append(np.mean(abs(q[1:, FLEX] - angles[s][1:, FLEX])))
            evaluations[settings] = float(np.degrees(np.mean(errors)))
        return evaluations[settings]

    controls = [ReplaySettings(gain=g, preview_s=p) for g in (1.0, 3.0, 6.0) for p in (0.0, 0.06, 0.12)]
    control = min(controls, key=score)
    mechanics = [
        replace(control, force=f, activation_time=t) for f in (0.85, 1.0, 1.15) for t in (0.8, 1.0, 1.2)
    ]
    return min(mechanics, key=score), evaluations
