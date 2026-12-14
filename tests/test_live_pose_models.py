import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")

from emg2hand.live_muscle_heat import MotionHeat
from emg2hand.hand_geometry import estimate_segment_lengths
from emg2hand.live_pose_models import WRIST, PoseModel, palm_frame
from emg2hand.optical_arm import MODEL_TORSO
from scipy.spatial.transform import Rotation
from scripts import live_myohand
from scripts.live_myohand import Tracking, incoming_pose, synthetic


@pytest.fixture(scope="module")
def packets():
    source = Tracking(None)
    return [synthetic(source, i, i / 30, True) for i in range(49)]


def test_landmark_fit_restores_initial_iteration_budget_after_dropout(monkeypatch, packets):
    fit = live_myohand.least_squares
    budgets = []

    def observe(*args, **kwargs):
        if "bounds" in kwargs:
            budgets.append(kwargs["max_nfev"])
        return fit(*args, **kwargs)

    monkeypatch.setattr(live_myohand, "least_squares", observe)
    tracking = Tracking(None)
    measurements = incoming_pose(packets[12])[1:]
    tracking.update(*measurements)
    assert budgets == [48] * 5
    assert tracking.landmark_initialized.all()
    budgets.clear()
    tracking.update(*measurements)
    assert budgets == [10] * 5
    tracking.update(None, np.full((21, 3), np.nan), None)
    budgets.clear()
    tracking.update(*measurements)
    assert budgets == [48] * 5


def test_finger_geometry_resizes_chains_and_bone_meshes():
    import mujoco

    native = PoseModel("myohand")
    mujoco.mj_kinematics(native.model, native.data)
    points = native.world_points(native.data)
    calibration = np.repeat(points[None], 40, axis=0)
    lengths = .87 * estimate_segment_lengths(calibration)
    calibrated = PoseModel("myohand", finger_segment_lengths_m=lengths)
    mujoco.mj_kinematics(calibrated.model, calibrated.data)
    fitted = calibrated.world_points(calibrated.data)
    np.testing.assert_allclose(estimate_segment_lengths(np.repeat(fitted[None], 40, axis=0)), lengths)
    np.testing.assert_allclose(fitted[[0, 1, 5, 9, 13, 17]], points[[0, 1, 5, 9, 13, 17]])
    mesh = native.model.mesh("2proxph_r").id
    begin = native.model.mesh_vertadr[mesh]
    end = begin + native.model.mesh_vertnum[mesh]
    assert not np.allclose(calibrated.model.mesh_vert[begin:end], native.model.mesh_vert[begin:end])


def test_viewer_controls_show_shortcuts_and_wrist_feedback_with_heat(monkeypatch):
    import mujoco
    import mujoco.viewer

    now = 0.
    callback = None
    presses = iter(("C", "H", "N", "H", "C"))
    overlays = []
    geometry_counts = []
    viewer = SimpleNamespace(
        cam=mujoco.MjvCamera(), opt=mujoco.MjvOption(), lock=nullcontext,
        is_running=lambda: True, sync=lambda: geometry_counts.append(viewer.user_scn.ngeom),
        set_texts=overlays.append)

    def launch(model, *_, key_callback, **_kwargs):
        nonlocal callback
        callback = key_callback
        viewer.user_scn = mujoco.MjvScene(model, maxgeom=64)
        return nullcontext(viewer)

    def advance(seconds):
        nonlocal now
        now += seconds
        key = next(presses, None)
        if key:
            callback(ord(key))

    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    monkeypatch.setattr(live_myohand, "time", SimpleNamespace(perf_counter=lambda: now, sleep=advance))
    monkeypatch.setattr("sys.argv", ["live_myohand.py", "synthetic", "--landmarks", "--muscle-heat", "--seconds", ".1"])
    live_myohand.main()

    assert overlays[0][0][2].splitlines() == ["Left drag", "Right drag", "Scroll", "N", "C", "H"]
    assert any(texts[0][2:] == ("H", "Show controls") for texts in overlays)
    assert any(text[2] == "Wrist zeroed" for texts in overlays for text in texts)
    assert overlays[-1][0][3].endswith("Hide controls")
    assert all(any(text[2] == "Inverse-dynamics heat index" for text in texts) for texts in overlays)
    assert max(geometry_counts) == 42
    assert geometry_counts[0] == geometry_counts[-1] == 0


def test_comparison_hand_preserves_measured_rotation_at_model_wrist():
    tracker = Tracking(None, palm_orientation=True)
    tracker.advance()
    neutral = tracker.world_points(tracker.data)
    camera = Rotation.from_euler("xyz", [.45, -.2, .8])
    measured = camera.apply(neutral) + [.2, -.1, 1.3]
    assert tracker.comparison_hand(measured) is None
    tracker.update(None, measured, None)
    tracker.target[tracker.wrist] = [.45, .12, -.25]
    tracker.advance()
    simulated = tracker.world_points(tracker.data)

    compared = tracker.comparison_hand(measured + [.3, .1, -.25])
    np.testing.assert_allclose(compared[0], simulated[0])
    np.testing.assert_allclose(compared - compared[0], neutral - neutral[0], atol=1e-10)
    assert np.max(np.linalg.norm(simulated - compared, axis=1)) > .02
    measured[0] = np.nan
    assert tracker.comparison_hand(measured) is None


@pytest.mark.parametrize("model_name", ["myohand", "myoarm"])
def test_shared_landmark_packets(model_name, packets):
    tracked = Tracking(None, model_name)
    for packet in packets:
        _, *pose = incoming_pose(packet)
        status = tracked.update(*pose)
        assert "landmark digits 5/5" in status
    tracked.advance()
    assert np.max(np.abs(tracked.data.qpos[tracked.wrist])) > .2
    assert np.max(np.abs(tracked.data.qpos[tracked.pose_model.groups[1]])) > .5


@pytest.mark.parametrize("model_name", ["myohand", "myoarm"])
def test_digit_jacobian_matches_original_finger_geometry(model_name):
    tracking = Tracking(None, model_name)
    model = tracking.pose_model

    def original_directions(q, digit):
        model.digit(q, digit)
        points = model.world_points(model.fit)
        _, basis = palm_frame(points)
        start = 1 + 4 * digit
        segments = np.diff(points[start:start + 4], axis=0) @ basis
        return (segments / np.linalg.norm(segments, axis=1, keepdims=True)).ravel()

    for digit, indices in enumerate(model.groups):
        q = .6 * model.lo[indices] + .4 * model.hi[indices]
        forward = original_directions(q, digit)
        np.testing.assert_allclose(model.digit_directions(q, digit).ravel(), forward, atol=1e-10)
        jac = model.digit_directions(q, digit, jacobian=True)
        delta = 1e-6 * np.eye(len(q))
        numerical = np.column_stack([
            (original_directions(q + dq, digit) - original_directions(q - dq, digit)) / 2e-6
            for dq in delta
        ])
        np.testing.assert_allclose(jac, numerical, atol=1e-6)


def test_optical_palm_drives_wrist_and_can_rezero():
    source, tracked = Tracking(None), Tracking(None, palm_orientation=True)
    source.advance()
    at_rest = source.world_points(source.data)
    tracked.update(None, at_rest, None)
    source.target[source.wrist] = [.18, .07, -.19]
    source.advance()
    rotated = source.world_points(source.data)
    status = tracked.update(None, rotated, None)
    assert "landmark digits 5/5" in status
    assert "wrist residual" in status
    np.testing.assert_allclose(tracked.target[tracked.wrist], source.target[source.wrist], atol=.001)
    source.target[source.wrist] = [.27, .09, -.25]
    source.advance()
    rotated = source.world_points(source.data)
    missing = rotated.copy()
    missing[9] = np.nan
    tracked.update(None, missing, None)
    np.testing.assert_allclose(tracked.target[tracked.wrist], source.target[source.wrist], atol=.001)
    wrist_target = tracked.target[tracked.wrist].copy()
    missing[[0, 5]] = np.nan
    assert "wrist holding" in tracked.update(None, missing, None)
    np.testing.assert_array_equal(tracked.target[tracked.wrist], wrist_target)
    tracked.reset_wrist()
    tracked.update(None, rotated, None)
    np.testing.assert_allclose(tracked.target[tracked.wrist], tracked.pose_model.base[tracked.wrist], atol=.001)
    tracked.update({WRIST[0]: .25}, at_rest, None)
    assert tracked.target[tracked.wrist[0]] == .25


def test_myoarm_scene_shows_fixed_shoulder_bones():
    import mujoco

    tracked = Tracking(None, "myoarm")
    model = tracked.model
    tracked.setup_scene(mujoco.MjvCamera(), mujoco.MjvOption())
    for name in ("scapula_r", "clavicle_r"):
        geoms = (model.geom_bodyid == model.body(name).id) & (model.geom_group == 0)
        assert np.any(geoms)
        np.testing.assert_array_equal(model.geom_rgba[geoms, 3], 1)


def test_myoarm_anatomy_controls_work_without_incoming_poses(monkeypatch):
    import mujoco
    import mujoco.viewer

    now = 0.
    presses = iter("123333334214")
    overlays = []
    frames = []
    viewer = SimpleNamespace(
        cam=mujoco.MjvCamera(), opt=mujoco.MjvOption(), lock=nullcontext,
        is_running=lambda: True, set_texts=overlays.append,
    )

    def launch(model, data, *, key_callback, **kwargs):
        scene = mujoco.MjvScene(model, maxgeom=500)

        def sync():
            default = mujoco.MjvPerturb()
            mujoco.mjv_updateScene(model, data, viewer.opt, default, viewer.cam,
                                   mujoco.mjtCatBit.mjCAT_ALL, scene)
            visible = [(g.objtype, g.objid) for g in scene.geoms[:scene.ngeom]]
            frames.append((viewer.cam.type, viewer.cam.distance, visible))

        def sleep(seconds):
            nonlocal now
            now += seconds
            key = next(presses, None)
            if key:
                key_callback(ord(key))

        viewer.sync = sync
        monkeypatch.setattr(live_myohand.time, "sleep", sleep)
        return nullcontext(viewer)

    def recv(_):
        raise BlockingIOError

    stream = SimpleNamespace(recv=recv, close=lambda: None)
    monkeypatch.setattr(live_myohand, "read_udp", lambda *_: stream)
    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    monkeypatch.setattr(live_myohand, "time", SimpleNamespace(perf_counter=lambda: now, sleep=None))
    monkeypatch.setattr("sys.argv", ["live_myohand.py", "udp", "--model", "myoarm", "--seconds", ".23"])
    live_myohand.main()

    assert frames[1][2] != frames[0][2]  # Torso toggled on with no new pose.
    assert frames[2][:2] == (mujoco.mjtCamera.mjCAMERA_TRACKING, .32)
    for index in range(3, 8):
        assert any(kind == mujoco.mjtObj.mjOBJ_TENDON for kind, _ in frames[index][2])
    assert frames[3][2] != frames[4][2]
    assert not any(kind == mujoco.mjtObj.mjOBJ_TENDON for kind, _ in frames[8][2])
    assert any(kind == mujoco.mjtObj.mjOBJ_JOINT for kind, _ in frames[9][2])
    assert any("Shoulder: elevation" in text[2] for overlay in overlays for text in overlay)
    assert frames[-1] == frames[0]


@pytest.mark.parametrize("steps", [0, 250], ids=["kinematic", "dynamic"])
def test_myoarm_moves_the_arm_with_the_shoulder_blade_fixed(steps):
    import mujoco

    source, tracked = Tracking(None), Tracking(None, "myoarm")
    tracked.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    tracked.advance()
    fixed = {name: (tracked.data.body(name).xpos.copy(), tracked.data.body(name).xmat.copy())
             for name in ("clavicle_r", "scapula_r")}
    upper_arm = tracked.data.body("humerus_r").xmat.copy()
    packet = json.loads(synthetic(source, 1, 1.4, False))
    packet["joints_rad"].update(shoulder_elv_r=.4, elv_angle_r=.2, elbow_flexion_r=.6)
    _, *pose = incoming_pose(json.dumps(packet))
    tracked.update(*pose)
    model = tracked.model
    assert tracked.target[model.joint("cmc_flexion").id] == packet["joints_rad"]["cmc_flexion_r"]
    tracked.advance(steps)
    for name, (position, orientation) in fixed.items():
        np.testing.assert_array_equal(tracked.data.body(name).xpos, position)
        np.testing.assert_array_equal(tracked.data.body(name).xmat, orientation)
    assert np.linalg.norm(tracked.data.body("humerus_r").xmat - upper_arm) > .2
    assert tracked.data.qpos[model.joint("elbow_flexion_r").id] > .2
    assert np.linalg.norm(tracked.data.qpos[tracked.wrist] - tracked.pose_model.base[tracked.wrist]) > .2
    if not steps:
        assert np.max(np.abs(tracked.data.efc_pos[:model.neq])) < 1e-8


def test_new_subject_clears_previous_fingers_and_wrist():
    tracker = Tracking(None, "myoarm", palm_orientation=True)
    packet = {"schema": "myohand.pose.v1", "hand": "right", "seq": 1,
              "subject_id": "session:1", "joints_rad": {"mcp2_flexion_r": .65, "flexion_r": .3}}
    _, *inputs = incoming_pose(json.dumps(packet))
    tracker.update(*inputs)
    finger = tracker.indices["mcp2_flexion_r"]
    wrist = tracker.indices["flexion_r"]
    assert tracker.target[finger] == .65 and tracker.target[wrist] == .3
    packet.update(seq=2, subject_id="session:2", joints_rad={"elbow_flexion_r": .6})
    _, *inputs = incoming_pose(json.dumps(packet))
    tracker.update(*inputs)
    assert tracker.target[finger] == tracker.pose_model.base[finger]
    assert tracker.target[wrist] == tracker.pose_model.base[wrist]
    assert tracker.target[tracker.indices["elbow_flexion_r"]] == .6


def optical_packet(source, camera, sequence):
    source.advance()
    body = [None] * 33
    shoulder, elbow, wrist = source.data.xanchor[source.arm.anchors]
    right, up = MODEL_TORSO[:, :2].T
    left_shoulder = shoulder - .4 * right
    for i, point in zip((11, 12, 14, 16, 23, 24),
                        (left_shoulder, shoulder, elbow, wrist, left_shoulder - .45 * up, shoulder - .45 * up)):
        body[i] = (camera.apply(point) + [.2, .1, .8]).tolist()
    hand = camera.apply(source.world_points(source.data)) + [.2, .1, .8]
    return {"schema": "myohand.pose.v1", "hand": "right", "seq": sequence,
            "landmark_order": "wrist_thumb_index_middle_ring_little_21", "landmarks_m": hand.tolist(),
            "body_landmark_order": "mediapipe_pose_33", "body_landmarks_m": body}


def test_myohand_uses_hand_from_combined_person_packet():
    source = Tracking(None, "myoarm")
    tracker = Tracking(None)
    packet = optical_packet(source, Rotation.identity(), 1)
    packet["subject_id"] = "session:1"
    _, *pose = incoming_pose(json.dumps(packet))
    assert "landmark digits 5/5" in tracker.update(*pose)
    assert tracker.subject_id == "session:1"


def test_optical_myoarm_follows_rotated_camera_and_holds_occluded_joints():
    source = Tracking(None, "myoarm")
    tracker = Tracking(None, "myoarm", palm_orientation=True)
    camera = Rotation.from_euler("xyz", [.55, -.3, .62])
    source.target[source.arm.ids] = [.2, .5, .1, .45]
    source.advance()
    for step in range(15):
        weight = step / 14
        source.target[source.arm.ids] = [.2 + .72 * weight, .5 - .8 * weight, .1, .45 + .65 * weight]
        source.target[source.wrist] = np.array([.12, -.08, .15]) * weight
        source.target[source.pose_model.groups[1]] = np.array([.6, .22, .7, .4]) * weight
        packet = optical_packet(source, camera, step)
        _, *pose = incoming_pose(json.dumps(packet))
        status = tracker.update(*pose)
        assert "shoulder + elbow" in status and "landmark digits 5/5" in status
    tracker.advance()
    measured = np.diff(source.data.xanchor[source.arm.anchors], axis=0)
    fitted = np.diff(tracker.data.xanchor[tracker.arm.anchors], axis=0)
    np.testing.assert_allclose(measured / np.linalg.norm(measured, axis=1, keepdims=True),
                               fitted / np.linalg.norm(fitted, axis=1, keepdims=True), atol=.045)
    assert np.linalg.norm(tracker.target[tracker.pose_model.groups[1]]) > .6
    assert np.linalg.norm(tracker.target[tracker.wrist]) > .1
    assert np.max(np.abs(tracker.data.efc_pos[:tracker.model.neq])) < 1e-8
    # Restart with a raised arm, rather than relying on a prior fit for convergence.
    tracker.target[:] = tracker.pose_model.base
    tracker.update(*pose)
    tracker.advance()
    fitted = np.diff(tracker.data.xanchor[tracker.arm.anchors], axis=0)
    np.testing.assert_allclose(measured / np.linalg.norm(measured, axis=1, keepdims=True),
                               fitted / np.linalg.norm(fitted, axis=1, keepdims=True), atol=.055)

    held_arm = tracker.target[tracker.arm.ids].copy()
    held_wrist = tracker.target[tracker.wrist].copy()
    packet["body_landmarks_m"][14] = None
    packet["body_landmarks_m"][23] = None
    for i in (0, 5, 9):
        packet["landmarks_m"][i] = None
    _, *occluded = incoming_pose(json.dumps(packet))
    assert "arm holding" in tracker.update(*occluded)
    np.testing.assert_array_equal(tracker.target[tracker.arm.ids], held_arm)
    np.testing.assert_array_equal(tracker.target[tracker.wrist], held_wrist)


def test_myoarm_roll_survives_torso_dropout_and_missing_palm_points():
    source = Tracking(None, "myoarm")
    tracker = Tracking(None, "myoarm", palm_orientation=True)
    camera = Rotation.from_euler("xyz", [.4, -.2, .38])
    source.target[source.arm.ids] = [.6, .2, .25, 1.25]
    neutral = optical_packet(source, camera, 0)
    neutral["body_landmarks_m"][23] = None  # One visible hip still defines up.
    _, *pose = incoming_pose(json.dumps(neutral))
    assert "wrist residual" in tracker.update(*pose)
    held_arm = tracker.target[tracker.arm.ids].copy()

    for i, angle in enumerate(np.linspace(.1, .8, 8), start=1):
        source.target[source.wrist[0]] = angle
        packet = optical_packet(source, camera, i)
        del packet["body_landmarks_m"]
        packet["landmarks_m"][5] = packet["landmarks_m"][13] = None
        _, *pose = incoming_pose(json.dumps(packet))
        status = tracker.update(*pose)
        assert "wrist residual" in status
    assert tracker.target[tracker.wrist[0]] == pytest.approx(.8, abs=.055)
    np.testing.assert_array_equal(tracker.target[tracker.arm.ids], held_arm)


def test_myoarm_body_markers_do_not_change_the_measured_wrist_orientation(monkeypatch):
    source = Tracking(None, "myoarm")
    tracker = Tracking(None, "myoarm", palm_orientation=True)
    camera = Rotation.from_euler("xyz", [.2, -.4, .3])
    source.target[source.arm.ids] = [.55, .2, .1, .8]
    packet = optical_packet(source, camera, 0)
    observed = []
    solve = tracker.fit_wrist_orientation

    def capture(orientation):
        observed.append(orientation)
        return solve(orientation)

    monkeypatch.setattr(tracker, "fit_wrist_orientation", capture)
    # A body packet can arrive before its torso landmarks are valid.
    _, *pose = incoming_pose(json.dumps({**packet, "body_landmarks_m": [None] * 33}))
    assert "wrist residual" in tracker.update(*pose)
    source.target[source.wrist] = [.4, .1, -.2]
    hand = optical_packet(source, camera, 1)["landmarks_m"]
    _, *pose = incoming_pose(json.dumps({**packet, "landmarks_m": hand}))
    tracker.update(*pose)
    previous_arm = tracker.target[tracker.arm.ids].copy()
    source.target[source.arm.ids] = [.85, -.45, -.1, 1.15]
    body_only_change = optical_packet(source, camera, 2)
    body_only_change["landmarks_m"] = hand
    _, *pose = incoming_pose(json.dumps(body_only_change))
    tracker.update(*pose)
    assert np.linalg.norm(previous_arm - tracker.target[tracker.arm.ids]) > .1
    assert (observed[-1].inv() * observed[-2]).magnitude() < 1e-8


def test_myohand_tracks_palm_roll_when_a_palm_anchor_is_missing():
    source, tracker = Tracking(None), Tracking(None, palm_orientation=True)
    camera = Rotation.from_euler("xyz", [.2, -.4, .3])
    for roll in np.linspace(0., .6, 5):
        source.target[source.wrist[0]] = roll
        source.advance()
        hand = camera.apply(source.world_points(source.data)) + [.2, .1, .8]
        hand[5] = np.nan
        assert "wrist residual" in tracker.update(None, hand, None)
    assert tracker.target[tracker.wrist[0]] == pytest.approx(.6, abs=.05)


def test_optical_myoarm_can_bend_elbow_when_torso_is_hidden():
    tracker = Tracking(None, "myoarm")
    packet = {"schema": "myohand.pose.v1", "hand": "right", "seq": 0,
              "body_landmark_order": "mediapipe_pose_33", "body_landmarks_m": [None] * 33}
    for i, point in ((12, [0, 0, 0]), (14, [0, 0, -.3]), (16, [0, -.3, -.3])):
        packet["body_landmarks_m"][i] = point
    _, *pose = incoming_pose(json.dumps(packet))
    assert tracker.update(*pose) == "elbow only | fingers holding · right-hand 3D unavailable"
    assert tracker.target[tracker.arm.ids[-1]] == pytest.approx(np.pi / 2)
    assert not np.any(tracker.target[tracker.arm.ids[:3]])
    with pytest.raises(ValueError, match="require MyoArm"):
        Tracking(None).update(*pose)


def test_myoarm_moves_visible_finger_segments_with_an_occluded_tip():
    source = Tracking(None, "myoarm")
    tracker = Tracking(None, "myoarm", palm_orientation=True)
    camera = Rotation.identity()
    source.target[source.arm.ids] = [.5, .2, .1, .6]
    digit = source.pose_model.groups[1]
    source.target[digit] = [.1, .03, .3, .25]
    packet = optical_packet(source, camera, 0)
    _, *pose = incoming_pose(json.dumps(packet))
    tracker.update(*pose)
    held_tip = tracker.target[digit[-1]]
    assert held_tip == pytest.approx(.25, abs=.01)

    for i, curl in enumerate(np.linspace(.2, .7, 6), start=1):
        source.target[digit] = [curl, .03, curl + .2, .65]
        packet = optical_packet(source, camera, i)
        packet["landmarks_m"][8] = None
        _, *pose = incoming_pose(json.dumps(packet))
        status = tracker.update(*pose)
        assert "landmark digits 5/5" in status
    np.testing.assert_allclose(tracker.target[digit[:3]], source.target[digit[:3]], atol=.015)
    assert tracker.target[digit[-1]] == pytest.approx(held_tip, abs=.003)


def test_optical_myoarm_wrist_tracks_each_axis_and_clips_it_independently():
    source = Tracking(None, "myoarm")
    tracker = Tracking(None, "myoarm", palm_orientation=True)
    source.target[source.arm.ids] = [.6, .2, .25, 1.25]
    camera = Rotation.from_euler("xyz", [.33, -.2, .4])

    def apply(degrees):
        source.target[source.wrist] = np.deg2rad(degrees)
        packet = optical_packet(source, camera, 1)
        _, *pose = incoming_pose(json.dumps(packet))
        return tracker.update(*pose)

    axes = ("roll", "deviation", "flex")
    for axis, examples in enumerate(((-70, 70, 104), (-7, 19, -20, 35), (-35, 35, -60, 60))):
        for angle in examples:
            apply([0., 0., 0.])
            goal = np.zeros(3)
            goal[axis] = angle
            # Sweep through several frames like a live wrist movement.
            for fraction in np.linspace(.2, 1., 5):
                status = apply(goal * fraction)
            np.testing.assert_allclose(np.degrees(tracker.wrist_estimate), goal, atol=2.5)
            lo = np.degrees(tracker.pose_model.lo[tracker.wrist])
            hi = np.degrees(tracker.pose_model.hi[tracker.wrist])
            np.testing.assert_allclose(np.degrees(tracker.target[tracker.wrist]), np.clip(goal, lo, hi), atol=2.5)
            assert (f"model limit: {axes[axis]}" in status) == (not lo[axis] < angle < hi[axis])

    # A jump across the angular wrap must retain the signed deviation estimate.
    apply([-75., 25., 60.])
    apply([75., -25., -65.])
    assert np.degrees(tracker.wrist_estimate[1]) < 0
    assert tracker.target[tracker.wrist[1]] == tracker.pose_model.lo[tracker.wrist[1]]


@pytest.mark.parametrize("model_name", ["myohand", "myoarm"])
def test_motion_heat_builds_and_cools(model_name, packets):
    tracked = Tracking(None, model_name)
    heat = MotionHeat(tracked.model)
    baseline = tracked.model.tendon_rgba.copy()
    for i, packet in enumerate(packets):
        _, *pose = incoming_pose(packet)
        tracked.update(*pose)
        heat.observe(tracked.target, i / 30)
        heat.paint(1 / 30, fresh=True)
    warmed = float(heat.heat.max())
    assert .01 < warmed <= 1
    assert np.max(np.abs(tracked.model.tendon_rgba - baseline)) > .1
    for _ in range(180):
        heat.paint(1 / 30, fresh=False)
    assert heat.heat.max() < warmed * .12
