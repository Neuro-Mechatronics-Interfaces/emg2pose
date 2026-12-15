import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")

import itertools

from emg2hand.muscle_hand import MAX_EXCITATION, MuscleHand
from emg2hand.myohand_trajectory import FLEX, track_gap
from emg2hand.replay_calibration import (
    CalibrationReplay,
    ReplaySettings,
    calibration_segments,
)


def test_replay_isolation_and_limits():
    replay = CalibrationReplay()
    baseline = MuscleHand()
    t = np.arange(12) / 50
    goals = np.zeros((12, 20))
    goals[:, FLEX[2:]] = np.linspace(0, 0.5, 12)[:, None]
    original = track_gap(baseline, t, goals)
    profile = ReplaySettings(6, 1.15, 0.8, 0.12)
    first = replay.run(profile, t, goals)
    np.testing.assert_array_equal(first[0][0], original[0][0])
    assert 0 < first[1].max() <= MAX_EXCITATION + 1e-8
    assert not np.allclose(first[0], original[0])
    assert baseline.position_gain == 0.03
    for default, expected in zip(replay.run(ReplaySettings(), t, goals), original):
        np.testing.assert_allclose(default, expected, atol=1e-11)
    for repeated, expected in zip(replay.run(profile, t, goals), first):
        np.testing.assert_allclose(repeated, expected, atol=1e-11)
    for kwargs in ({"force": 2}, {"gain": 0}, {"preview_s": -0.1}, {"activation_time": np.nan}):
        with pytest.raises(ValueError):
            ReplaySettings(**kwargs)


def test_training_clips_are_contiguous_complete_and_disjoint():
    times = np.arange(350) / 50
    angles = np.zeros((350, 20))
    angles[22:52] = np.nan
    slices = calibration_segments(times, angles)
    assert len(slices) == 10
    assert all(np.isfinite(angles[s]).all() and s.stop - s.start == 21 for s in slices)
    assert all(a.stop <= b.start for a, b in itertools.pairwise(slices))
    with pytest.raises(ValueError):
        calibration_segments(times[:40], angles[:40])
