import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")

from emg2hand.muscle_hand import FLEXION_JOINTS, MAX_ACCELERATION, MAX_EXCITATION, MAX_SPEED, MuscleHand
from scripts.live_myohand import Tracking
from scripts.replay_muscle_hand import load_trajectory, replay


def test_muscle_feedback_advances_without_external_force_and_brakes_on_dropout():
    hand = MuscleHand()
    start = hand.data.qpos.copy()
    target = np.deg2rad([-20., -25., *([20., 35., 20.] * 4)])
    velocities = [hand.reference_velocity.copy()]
    for i in range(350):
        if i < 150 and i % 10 == 0:
            hand.set_target(target)
        hand.step()
        velocities.append(hand.reference_velocity.copy())
        assert np.all(hand.reference >= hand.lower) and np.all(hand.reference <= hand.upper)
    assert hand.model.neq == 3 and hand.model.eq_active0.all()
    assert not np.allclose(hand.data.qpos, start)
    assert np.max(np.abs(hand.data.qpos[hand.pose.wrist] - start[hand.pose.wrist])) < .03
    assert not hand.data.qfrc_applied.any()
    assert 0 < hand.data.act.max() <= MAX_EXCITATION + 1e-8
    assert 0 < hand.data.ctrl.max() <= MAX_EXCITATION
    assert np.max(np.abs(velocities)) <= MAX_SPEED + 1e-8
    assert np.max(np.abs(np.diff(velocities, axis=0))) <= MAX_ACCELERATION * hand.model.opt.timestep + 1e-8
    assert hand.status == "stale"
    assert np.allclose(hand.reference_velocity, 0.)
    hand.set_target(target)
    assert hand.status == "tracking"


def test_live_mode_uses_finger_targets_and_clears_on_subject_change():
    tracking = Tracking(None, muscle_driven=True)
    tracking.update({"mcp2_flexion_r": .5}, None, None, subject_id="a")
    tracking.advance()
    assert tracking.data.time == 0.
    assert tracking.data.qpos[tracking.indices["mcp2_flexion_r"]] != .5
    tracking.advance(20)
    assert tracking.muscle_hand.status == "tracking"
    assert tracking.data.act.max() > 0
    tracking.update({"flexion_r": .1}, None, None, subject_id="b")
    assert tracking.muscle_hand.status == "invalid"
    with pytest.raises(ValueError, match="requires MyoHand"):
        Tracking(None, "myoarm", muscle_driven=True)


def test_replay_separates_scoring_masks_from_drive_and_does_not_anticipate():
    time = np.array([0., .051, .17, 1.012, 1.032, 1.052])
    target = np.zeros((len(time), len(FLEXION_JOINTS)))
    target[1:, 2] = .6
    reference = np.zeros_like(target)
    valid = np.zeros_like(reference, dtype=bool)
    valid[:, 2] = True
    traces, summary = replay(time, target, reference, valid)
    passive, _ = replay(time[:2], np.zeros_like(target[:2]))
    np.testing.assert_allclose(traces["pose_rad"][1], passive["pose_rad"][1])
    np.testing.assert_allclose(traces["simulated_time_s"][1], .052)
    assert traces["reference_status"][3] == "stale"
    assert summary["scored_reference_values"] == 2
    assert summary["direct_vs_reference_rmse_deg"] == pytest.approx(np.rad2deg(.6))
    assert 0 < summary["peak_excitation"] <= MAX_EXCITATION


def test_deployment_examples_select_and_sort_one_trial_by_named_coordinates(tmp_path):
    path = tmp_path / "examples.npz"
    metadata = tmp_path / "summary.json"
    metadata.write_text(json.dumps({"joint_names": FLEXION_JOINTS[::-1]}), encoding="utf-8")
    values = np.arange(3 * len(FLEXION_JOINTS)).reshape(3, -1)
    np.savez(path, time=[1.02, 1.04, 1.], trial=["a", "b", "a"], filtered_rad=values,
             target_rad=values * .8, valid=np.ones_like(values, dtype=bool))
    time, target, reference, valid = load_trajectory(path, metadata, "a")
    np.testing.assert_allclose(time, [1., 1.02])
    np.testing.assert_array_equal(target, values[[2, 0], ::-1])
    np.testing.assert_allclose(reference, target * .8)
    assert valid.all()
    with pytest.raises(ValueError, match="absent"):
        load_trajectory(path, metadata, "missing")
