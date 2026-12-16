import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")

from emg2hand.live_pose_models import palm_frame
from emg2hand.muscle_hand import MAX_EXCITATION, MuscleHand
from emg2hand.myohand_trajectory import (
    FLEX,
    MyoDigits,
    anchor_correct,
    palm_bases,
    track_gap,
)


@pytest.fixture(scope="module")
def example():
    hand = MuscleHand()
    kin = MyoDigits(hand.pose)
    rng = np.random.default_rng(203)
    angles = rng.uniform(kin.lo, kin.hi, (30, 5, 4))
    poses = []
    for row in angles:
        hand.data.qpos[kin.groups] = row
        mj.mj_forward(hand.model, hand.data)
        poses.append(hand.pose.world_points(hand.data))
    return hand, kin, angles.reshape(-1, 20), np.stack(poses)


def test_fk_ik_against_native_mujoco(example):
    hand, kin, expected, points = example
    np.testing.assert_array_equal(kin.groups.ravel()[FLEX], hand.joints)
    expected_basis = np.stack([palm_frame(row)[1] for row in points])
    np.testing.assert_allclose(palm_bases(points), expected_basis, atol=1e-10)
    bones = np.diff(points[:, 1:].reshape(-1, 5, 4, 3), axis=2)
    lengths = np.linalg.norm(bones, axis=3)
    directions = (bones @ expected_basis[:, None]) / lengths[..., None]
    np.testing.assert_allclose(kin.directions(expected), directions, atol=1e-10)
    np.testing.assert_allclose(kin.retarget(expected, points, lengths), points, atol=1e-10)
    fitted, error = kin.inverse(points)
    np.testing.assert_allclose(fitted, expected, atol=1e-5)
    assert error.max() < 1e-3


def test_no_imputation_or_cross_frame_dependence(example):
    _, kin, expected, points = example
    missing = points.copy()
    missing[0, 8] = np.nan
    missing[1, 9] = missing[1, 0]
    missing[2] = np.nan
    fit, _ = kin.inverse(missing)
    assert np.isnan(fit[0, 4:8]).all()
    assert np.isfinite(fit[0, 8:]).all()
    assert np.isnan(fit[1:3]).all()
    np.testing.assert_allclose(fit[3:], expected[3:], atol=1e-5)
    assert np.isnan(kin.directions(fit)[0, 1]).all()
    with pytest.raises(ValueError):
        kin.retarget(expected, points, np.zeros((5, 3)))


def test_bounded_registration_preserves_missing_data():
    x = np.zeros((3, 21, 3))
    x[1, 8] = np.nan
    out = anchor_correct(x, np.ones_like(x), np.full_like(x, 3), [0, 0.5, 1])
    np.testing.assert_allclose(out[:, 0, 0], [1, 2, 3])
    assert np.isnan(out[1, 8]).all()
    with pytest.raises(ValueError):
        anchor_correct(x, x, x, [-1, 0, 1])


def test_no_controller_carryover_or_hidden_pose_injection(example):
    hand, _, angles, _ = example
    time = 37 + np.arange(12) * 0.02001
    q = angles[:12].copy()
    first, activation, stamps = track_gap(hand, time, q)
    assert np.max(np.abs(stamps - time)) <= 0.001
    assert np.isfinite(first).all() and activation.shape == (12, 31)
    assert 0 < activation.max() <= MAX_EXCITATION + 1e-7
    assert not hand.data.qfrc_applied.any()
    track_gap(hand, time, angles[12:24])
    # Non-controlled coordinates after the first frame cannot drive the simulation.
    q[1:, np.setdiff1d(np.arange(20), FLEX)] = 0
    second, repeated, _ = track_gap(hand, time, q)
    np.testing.assert_allclose(first, second, atol=1e-11)
    np.testing.assert_allclose(activation, repeated, atol=1e-11)
    assert not np.allclose(first[1:, FLEX], q[1:, FLEX])
    with pytest.raises(ValueError):
        track_gap(hand, time[::-1], q)
    with pytest.raises(ValueError):
        track_gap(hand, time, q[:, :14])
    q[1, 2] = np.nan
    with pytest.raises(ValueError):
        track_gap(hand, time, q)
