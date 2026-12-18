from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")


@pytest.fixture
def exo_viewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_scene import VIEWER
    if not (VIEWER / "demo" / "export_myohand.py").is_file():
        pytest.skip("Set EMG2POSE_EXO_VIEWER to run with the optional NML_Hand_Exo viewer")


def test_pose_studio_sliders_drive_the_selected_arm(monkeypatch, exo_viewer):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from pose_studio import LiveUpperBody

    names = ("humerus_r", "humerus_l", "2distph_r")
    studio = LiveUpperBody(dict(parts=[dict(id=name, track=name) for name in names], paths=[]))
    start = studio.pose({}, [])["poses"]
    shoulder = studio.pose({"shoulder_elv_r": 65}, [])["poses"]
    finger = studio.pose({"mcp2_flexion_r": 60}, [])["poses"]
    assert sum(len(group["joints"]) for group in studio.controls["r"]) == 27
    assert sum(len(group["joints"]) for group in studio.controls["l"]) == 27
    assert not np.allclose(shoulder["humerus_r"], start["humerus_r"])
    np.testing.assert_allclose(shoulder["humerus_l"], start["humerus_l"])
    assert not np.allclose(finger["2distph_r"], start["2distph_r"])
    np.testing.assert_allclose(finger["humerus_r"], start["humerus_r"])
    with pytest.raises(ValueError, match="Invalid angle"):
        studio.pose({"elbow_flexion_r": float("nan")}, [])


def test_stream_only_renders_changes(exo_viewer, monkeypatch):
    from pose_stream import BodyStream
    from pose_studio import LiveUpperBody
    import time

    studio = LiveUpperBody(dict(parts=[], paths=[]))
    stream = BodyStream(0, studio.model)
    try:
        first = studio.pose({}, [], stream)
        assert "poses" in first
        assert "poses" not in studio.pose({}, [], stream, since=first["revision"])
        stream.latest = time.monotonic(), (1., None, np.full((33, 3), np.nan), {})
        next_frame = studio.pose({}, [], stream, since=first["revision"])
        assert "poses" in next_frame
        rev = next_frame["revision"]
        monkeypatch.setattr("pose_stream.monotonic", lambda: stream.latest[0] + .61)
        held = studio.pose({}, [], stream, since=rev)
        assert "paused" in held["status"] and "poses" not in held
        assert "poses" in studio.pose({}, [], stream)
        reset = studio.pose({}, [], stream, reset=True, since=rev)
        assert "poses" in reset and reset["revision"] != rev
    finally:
        stream.sock.close()


def test_movement_csv_validation_and_motion(monkeypatch, exo_viewer):
    import studio_server as pose_studio
    import setup_makehuman

    monkeypatch.setattr(setup_makehuman, "resources", lambda: None)
    live = pose_studio.LiveUpperBody(dict(parts=[], paths=[]))
    header = "time_s,elbow_flexion_r\n"
    for bad in ("0,10\n0,30", "1,10\n2,30", "0,nan\n1,30", "0,10\n1,999", "0,10", "0,10\n1,"):
        with pytest.raises(ValueError):
            pose_studio.movement_scene(header + bad, live)
    with pytest.raises(ValueError, match="Unknown joint"):
        pose_studio.movement_scene("time_s,invalid\n0,1\n1,2", live)
    initial = live.data.qpos.copy()
    scene = pose_studio.movement_scene(header + "0,10\n1,85", live)
    assert scene["times"] == [0, 1] and scene["tracks"]
    np.testing.assert_array_equal(live.data.qpos, initial)
    script = pose_studio.studio_script()
    assert script.index(b"function setupSettings") < script.index(b"initialize().catch")
    assert b"modelResult" in script and b"const AnatomyGeometry" in script


def test_arm_clip_uses_hand_wrist_and_consistent_torso_anchors(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pose_studio import load_arm_recording

    path = tmp_path / "recording.npz"
    body = np.zeros((25, 33, 3))
    body[-1, 24] = np.nan
    hand = np.ones((25, 21, 3))
    times = 100. + np.arange(25) / 25
    np.savez(path, time_s=times, body_landmarks_m=body, hand_landmarks_m=hand, label="Example arm")

    replay_times, rig, digits, label = load_arm_recording(path)
    np.testing.assert_allclose(replay_times, np.arange(25) / 25)
    np.testing.assert_array_equal(rig[:, 16], digits[:, 0])
    assert np.isnan(rig[:, 24]).all()
    assert np.isfinite(rig[:, 23]).all()
    assert label == "Example arm"

    times[15:] += .04
    np.savez(path, time_s=times, body_landmarks_m=body, hand_landmarks_m=hand, label="Example arm")
    with pytest.raises(ValueError, match="no dropped intervals"):
        load_arm_recording(path)


def test_live_anatomy_excludes_defective_skin_and_streams_visible_paths(monkeypatch, exo_viewer):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_scene import capture_scene
    from anatomy_skin import DEFAULT_AVATAR
    from anatomy_viewer import demo_pose
    from pose_studio import CAMERA, LiveUpperBody
    import myo_sim

    model, data = myo_sim.load("myotorso_arms")
    scene = capture_scene(model, data, np.array([0.]), lambda _, t: demo_pose(model, data, t),
                          description="Test", camera=CAMERA, studio_layers=True, skin_path=DEFAULT_AVATAR)
    assert "skin" not in scene
    assert any(path.get("muscle") == "Torso muscle volumes" for path in scene["paths"])
    studio = LiveUpperBody(scene)
    hidden = studio.pose({}, [])
    assert not hidden["paths"]
    assert "skin/ulna_r" not in hidden["poses"]

    layers = ["Avatar skin", "Arm muscle volumes"]
    start = studio.pose({}, layers)
    bend = studio.pose({"elbow_flexion_r": 95}, layers)
    for name, values in bend["paths"].items():
        index, count, _ = studio.tendons[name]
        expected = studio.exo.line_points(studio.data, index, count)
        np.testing.assert_allclose(values, expected.ravel(), atol=1e-8)
    assert not any(key.startswith("skin/") for key in start["poses"])
    assert any(not np.allclose(points, bend["paths"][name]) for name, points in start["paths"].items())


def test_sleeve_cross_section_cast_preserves_anchors_and_lands_on_skin(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_sleeve import SkinSlice

    xy = np.array([[30, 20], [-30, 20], [-30, -20], [30, -20]])
    vertices = np.vstack((np.column_stack((xy, np.zeros(4))), np.column_stack((xy, np.full(4, 50.)))))
    faces = np.array([(a, b, b + 4) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
                     + [(a, b + 4, a + 4) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))])
    section = SkinSlice(vertices, faces, 20.)
    for arc, expected in ((0, (30, 0, 20)), (.25, (0, 20, 20)), (-.25, (0, -20, 20))):
        indices, weights = section.contact(arc, 0., 0.)
        assert (weights >= 0).all() and np.isclose(weights.sum(), 1)
        np.testing.assert_allclose(weights @ vertices[indices], expected, atol=.15)
    indices, weights = section.contact(0, 5., 0.)
    np.testing.assert_allclose(weights @ vertices[indices], [30, 5, 20], atol=.15)


def test_sleeve_camera_fit_is_specific_to_the_arm_recording(monkeypatch, tmp_path):
    import hashlib
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_sleeve import load_placement

    arm = tmp_path / "arm.npz"
    arm.write_bytes(b"example arm clip")
    placement = tmp_path / "placement.json"
    contents = dict(arm_archive_sha256=hashlib.sha256(arm.read_bytes()).hexdigest(),
                    backing_fractions=[.20, .83], roll_deg=23, twist_deg=34,
                    summary="Camera fit", binding="Nominal pads")
    placement.write_text(json.dumps(contents), encoding="utf-8")
    assert load_placement(placement, arm)["fractions"] == (.20, .83)
    arm.write_bytes(b"a different arm clip")
    with pytest.raises(ValueError, match="different arm recording"):
        load_placement(placement, arm)


@pytest.mark.parametrize("option", ["--stream", "--mavis"])
def test_stream_port_cli(monkeypatch, option):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import studio_server as pose_studio

    ports = []
    monkeypatch.setattr(pose_studio, "serve", lambda *args: ports.append(args[-2]))
    pose_studio.main([option])
    pose_studio.main([option, "5012"])
    assert ports == [pose_studio.SAVED_STREAM, 5012]


def test_mavis_stream_bilateral_tracking_and_dropout(monkeypatch):
    import json
    import time
    from threading import Lock
    from scipy.spatial.transform import Rotation

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pose_stream import BodyStream, UpperBodyFit, decode_body
    from pose_studio import MODELS, myo_sim

    points = [[None] * 3 for _ in range(33)]
    points[11:17] = [[.2, 0, 1.5], [-.2, 0, 1.5], [.5, 0, 1.5], [-.5, 0, 1.5],
                     [.5, -.3, 1.5], [-.5, -.3, 1.5]]
    points[23:25] = [[.15, 0, 1], [-.15, 0, 1]]
    packet = dict(schema="mavis.rig_pose.v1", timestamp_clock="perf_counter", timestamp=1,
                  subject_id="a", coordinate_space="calibrated_world_meters", body_landmarks_m=points)
    sample = decode_body(json.dumps(packet))
    generic = decode_body(json.dumps(dict(packet, schema="rig_pose.v1")))
    np.testing.assert_equal(generic[2], sample[2])
    with pytest.raises(ValueError):
        decode_body(json.dumps(dict(packet, schema="unknown")))
    assert np.isnan(sample[2][0]).all()
    with pytest.raises(ValueError):
        decode_body(json.dumps(dict(packet, coordinate_space="pixels")))

    stream = BodyStream.__new__(BodyStream)
    stream.lock = Lock()
    stream.fit = fit = UpperBodyFit(myo_sim.load(MODELS["upper"])[0])
    stream.applied = None
    stream.latest = time.monotonic(), sample
    assert stream.pose().count("shoulder + elbow") == 2
    for arm in fit.arms.values():
        assert fit.target[arm.ids[-1]] == pytest.approx(np.pi / 2, abs=.15)
        assert fit.target[arm.ids[0]] > .7
    previous = fit.target.copy()
    rot = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    moved = sample[2] @ rot.T
    moved[13] = np.nan
    stream.latest = time.monotonic(), (2, "a", moved, {})
    assert "L arm holding" in stream.pose()
    np.testing.assert_allclose(fit.rotation, rot, atol=1e-7)
    left = fit.arms["l"].ids
    np.testing.assert_allclose(fit.target[left], previous[left])
    assert "tracking" in stream.pose(reset=True)
    np.testing.assert_allclose(fit.rotation, np.eye(3), atol=1e-7)
    stream.latest = time.monotonic() - 2, sample
    assert "paused" in stream.pose()
    moved[23] = np.nan
    stream.latest = time.monotonic(), (3, "b", moved, {})
    assert "Waiting" in stream.pose()
    np.testing.assert_allclose(fit.target, fit.rest)
    moved[7:9] = [[.08, 0, 1.7], [-.08, 0, 1.7]]
    stream.latest = time.monotonic(), (4, "b", moved, {})
    assert "pitch held" in stream.pose()
    moved[7:9, 1] += .1
    stream.latest = time.monotonic(), (5, "b", moved, {})
    stream.pose()
    np.testing.assert_allclose(fit.rotation, np.eye(3), atol=1e-7)


def test_full_body_registration_and_stream(monkeypatch):
    import mujoco as mj
    import myo_sim

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_viewer import apply_joint_couplings
    from male_surface import bind_pose, fit_male
    from anatomy_scene import tendon_regions
    from anatomy_muscles import surface_contour, muscle_profile
    from pose_stream import UpperBodyFit
    from setup_makehuman import resources

    model, data = myo_sim.load("myofullbody")
    for suffix, side in (("", "r"), ("_l", "l")):
        for muscle in ("BIClong", "BICshort", "TRIlong", "TRIlat", "TRImed"):
            key = muscle + "_tendon" + suffix
            region = tendon_regions(model, model.tendon(key).id)
            assert surface_contour(key, region) == "humerus_" + side
            assert muscle_profile(key, region, .3)[3] >= 14
        assert surface_contour("EO3_" + side + "_tendon", "Torso") == "waist"
    assert surface_contour("FDS2_tendon", "Arm") is None
    fit = UpperBodyFit(model)
    landmarks = np.full((33, 3), np.nan)
    landmarks[11:17] = [[.2, 0, 1.5], [-.2, 0, 1.5], [.5, 0, 1.5], [-.5, 0, 1.5],
                        [.5, -.3, 1.5], [-.5, -.3, 1.5]]
    landmarks[23:29] = [[.1, 0, 1], [-.1, 0, 1], [.1, -.4, 1], [-.1, 0, .6],
                        [.1, -.4, .6], [-.1, 0, .2]]
    fit.update(landmarks)
    assert fit.status.count("shoulder + elbow") == 2
    np.testing.assert_array_equal(fit.target[:7], model.qpos0[:7])
    data.qpos[:] = fit.target
    apply_joint_couplings(model, data.qpos)
    mj.mj_forward(model, data)
    assert data.joint("hip_flexion_l").qpos[0] == pytest.approx(np.pi / 2)
    assert data.joint("knee_angle_l").qpos[0] == pytest.approx(np.pi / 2)
    assert data.joint("knee_angle_r").qpos[0] == pytest.approx(0.)
    assert data.body("tibia_l").xpos[2] > data.body("tibia_r").xpos[2] + .25
    landmarks[27] = np.nan
    fit.update(landmarks)
    assert "L hip only" in fit.status
    assert fit.target[model.joint("knee_angle_l").qposadr[0]] == pytest.approx(np.pi / 2)

    root = resources()
    if root is None:
        pytest.skip("Install the optional MakeHuman assets to verify skin binding")
    from anatomy_proportions import display_model
    from emg2hand.optical_detail import standing_pose

    original = model
    offsets, vertices = original.body_pos.copy(), original.mesh_vert.copy()
    model = display_model(original)
    np.testing.assert_array_equal(original.body_pos, offsets)
    np.testing.assert_array_equal(original.mesh_vert, vertices)
    standing = mj.MjData(model)
    standing.qpos[:] = standing_pose(model)
    apply_joint_couplings(model, standing.qpos)
    mj.mj_forward(model, standing)
    skin, bindings = fit_male(model, root, np.asarray)
    assert skin["profile"] == "makehuman-male-v1"
    assert set(skin["regions"]) == {0, 1, 2, 3}
    assert skin["regions"].size == len(skin["restPoints"])
    assert np.isfinite(skin["restPoints"]).all()
    assert skin["faces"].max() < len(skin["restPoints"])
    np.testing.assert_allclose(skin["weight"].sum(1), 1)
    assert {"skin/head", "skin/neck", "skin/humerus_l", "skin/femur_r", "skin/tibia_l"} <= bindings.keys()
    rest = bind_pose(model)
    source = skin["material"]
    waist = (np.abs(source[:, 2] - 1120) < 10) & (np.abs(source[:, 0]) < 175)
    width = np.ptp(skin["restPoints"][waist, 0])
    assert 280 < width < 295  # mm, compared with 308 before tapering
    from anatomy_skin import bone_cloud

    def bound_surface(track):
        index = skin["tracks"].index("skin/" + track)
        share = ((skin["bone"] == index) * skin["weight"]).sum(axis=1)
        return skin["restPoints"][share > .5] / 1000

    def check_alignment(track, bodies, axes):
        surface = bound_surface(track)
        mesh = bone_cloud(model, rest, [
            model.geom(i).name for i in np.flatnonzero(model.geom_group == 0)
            if model.body(model.geom_bodyid[i]).name in bodies
        ])
        assert (surface.min(0) < mesh.min(0)).all()
        assert (surface.max(0) > mesh.max(0)).all()
        outer = (surface.min(0) + surface.max(0)) / 2
        inner = (mesh.min(0) + mesh.max(0)) / 2
        np.testing.assert_allclose(outer[:axes], inner[:axes], atol=.002)

    check_alignment("head", ["head"], 3)
    crown = bound_surface("head")[:, 2].max()
    for side in ("r", "l"):
        foot = bound_surface("calcn_" + side)
        sole = foot[:, 2].min()
        stature = crown - sole
        assert 1.73 < stature < 1.78
        assert .145 < np.ptp(foot[:, 1]) / stature < .163
        assert .35 < (standing.site("MFtip_" + side).xpos[2] - sole) / stature < .395
        assert .79 < (standing.body("humerus_" + side).xpos[2] - sole) / stature < .83
        # The skin extends up the ankle. Compare centers in the horizontal plane.
        check_alignment("calcn_" + side, [key + "_" + side for key in ("talus", "calcn", "toes")], 2)
        for finger, site in enumerate(("TH", "IF", "MF", "RF", "LF"), 1):
            distal = "distal_thumb" if finger == 1 else f"distph{finger}"
            tip = rest.site(site + "tip_" + side).xpos
            assert np.min(np.linalg.norm(bound_surface(distal + "_" + side) - tip, axis=1)) < .004
    for name, i in bindings.items():
        transform = np.eye(4)
        transform[:3, :3] = rest.xmat[i].reshape(3, 3)
        transform[:3, 3] = rest.xpos[i] * 1000
        inverse = skin["inverseFrames"][skin["tracks"].index(name)].T
        np.testing.assert_allclose(transform @ inverse, np.eye(4), atol=1e-8)


def test_head_and_bilateral_fingers_in_world_coordinates(monkeypatch):
    import json
    import mujoco as mj
    import myo_sim
    from scipy.spatial.transform import Rotation

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pose_stream import UpperBodyFit, decode_body
    from anatomy_viewer import apply_joint_couplings

    model, data = myo_sim.load("myofullbody")
    fit = UpperBodyFit(model)
    body = np.full((33, 3), np.nan)
    body[[11, 12, 23, 24]] = [[.2, 0, 1.5], [-.2, 0, 1.5], [.1, 0, 1], [-.1, 0, 1]]
    body[[0, 7, 8]] = [[0, -.12, 1.68], [.08, 0, 1.69], [-.08, 0, 1.69]]
    fit.update(body)
    np.testing.assert_allclose(fit.head.rotation, np.eye(3), atol=1e-7)
    turn = Rotation.from_euler("xyz", [12, -7, 34], degrees=True).as_matrix()
    world = Rotation.from_euler("xyz", [15, 12, -28], degrees=True).as_matrix()
    body[:11] = body[:11] @ turn.T
    fit.update(body @ world.T)
    np.testing.assert_allclose(fit.rotation, world, atol=1e-7)
    np.testing.assert_allclose(fit.head.rotation, turn, atol=1e-7)
    data.qpos[:] = fit.rest
    mj.mj_forward(model, data)
    before = data.geom("hat_skull").xmat.reshape(3, 3).copy()
    torso = data.body("torso").xmat.copy()
    fit.head.render(model, data)
    np.testing.assert_allclose(data.geom("hat_skull").xmat.reshape(3, 3), turn @ before, atol=1e-7)
    np.testing.assert_allclose(data.body("torso").xmat, torso)
    expected = fit.rest.copy()
    hands = {}
    for side, label, factor in [("r", "right", 1.), ("l", "left", .45)]:
        hand = fit.hands[side]
        expected[model.jnt_qposadr[hand.wrist]] = np.deg2rad([32, 6, -15]) * factor
        expected[model.jnt_qposadr[hand.digits]] = np.deg2rad([
            [-14, 12, -18, -30], [34, 5, 45, 22], [42, 0, 55, 45], [54, 6, 66, 35], [60, 7, 70, 40]
        ]) * factor
        hand.data.qpos[:] = expected
        hands[label] = (hand.forward() @ world.T).tolist()
    check = expected.copy()
    apply_joint_couplings(model, check)
    fit.apply_couplings(expected)
    np.testing.assert_allclose(expected, check)
    packet = dict(schema="mavis.rig_pose.v1", timestamp_clock="perf_counter", timestamp=3,
                  coordinate_space="calibrated_world_meters", hand_landmarks_m=hands)
    _, _, blank, observed = decode_body(json.dumps(packet))
    assert np.isnan(blank).all()
    body[:11] = np.nan
    fit.update(body @ world.T, observed)
    assert fit.status.count("5/5 digits") == 2
    assert "Head held" in fit.status
    np.testing.assert_allclose(fit.head.rotation, turn, atol=1e-7)
    for hand in fit.hands.values():
        indices = model.jnt_qposadr[np.r_[hand.wrist, hand.digits.ravel()]]
        np.testing.assert_allclose(fit.target[indices], expected[indices], atol=.015)
    previous = fit.target.copy()
    observed["r"][5:9] = np.nan
    fit.update(blank, {"r": observed["r"]})
    np.testing.assert_allclose(fit.target, previous)
    fit.reset()
    np.testing.assert_allclose(fit.target, fit.rest)
    np.testing.assert_array_equal(fit.head.rotation, np.eye(3))
    assert fit.head.reference is None
