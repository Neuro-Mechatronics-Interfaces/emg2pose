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


def test_live_surfaces_follow_pose_and_only_stream_when_visible(monkeypatch, exo_viewer):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anatomy_scene import capture_scene
    from anatomy_skin import DEFAULT_AVATAR
    from anatomy_viewer import demo_pose
    from pose_studio import CAMERA, LiveUpperBody
    import myo_sim

    if not DEFAULT_AVATAR.is_file():
        pytest.skip("Local MyoVerse avatar is unavailable")
    model, data = myo_sim.load("myotorso_arms")
    scene = capture_scene(model, data, np.array([0.]), lambda _, t: demo_pose(model, data, t),
                          description="Test", camera=CAMERA, studio_layers=True, skin_path=DEFAULT_AVATAR)
    assert any(path.get("muscle") == "Torso muscle volumes" for path in scene["paths"])
    studio = LiveUpperBody(scene)
    hidden = studio.pose({}, [])
    assert not hidden["paths"]
    assert "skin/ulna_r" not in hidden["poses"]

    layers = ["Avatar skin", "Arm muscle volumes"]
    start = studio.pose({}, layers)
    bend = studio.pose({"elbow_flexion_r": 95}, layers)
    assert not np.allclose(start["poses"]["skin/ulna_r"], bend["poses"]["skin/ulna_r"])
    np.testing.assert_allclose(start["poses"]["skin/ulna_l"], bend["poses"]["skin/ulna_l"])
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
