import numpy as np
import pytest

import base64
import gzip
import json

from emg2hand.face_grids import (
    FaceGrid, TMSI_LARGE_HALF, TMSI_LARGE_ORDER, drape_grid, grid_pitch_error,
    identify_tmsi_large, project_marker_grid, rigid_fit,
)
from emg2hand.face_signal import blink_clock_check, centered_rms
from emg2hand.face_replay import FaceReplay


def encode(array):
    return base64.b64encode(array.tobytes()).decode()


@pytest.fixture
def load_take(tmp_path):
    def load(**changes):
        mark = dict(indices=[0, 1, 2], weights=[1., 0., 0.])
        points = np.zeros((4, 478, 3), "<f4")
        points[:, 263, 0] = 1
        data = dict(times=[0., .1, .2, .3], flags=[1]*4, frameRate=10,
                    points=encode(points), faces="", channels=list("abcd"),
                    rms=encode(np.arange(8, dtype="<f4")), rmsScale=10.,
                    emgRate=10, emgEnd=.2, emgOffset=.1,
                    scale=100., reference=[0, 0, 0], crop=[0, 0, 32, 32],
                    markerFrames=[0], muscles=[],
                    boards=[dict(channels=bank, columns=2, contacts=[mark]*2)
                            for bank in ([0, 1], [2, 3])])
        bundle = tmp_path / "take.json.gz"
        with gzip.open(bundle, "wt") as stream:
            json.dump({**data, **changes}, stream)
        return FaceReplay(bundle)
    return load


def test_independent_signal_is_missing_outside_overlap(load_take):
    replay = load_take()
    assert np.isnan(replay.rms_at(0)).all()
    np.testing.assert_array_equal(replay.rms_at(1), np.arange(4))
    np.testing.assert_array_equal(replay.rms_at(2), np.arange(4, 8))
    assert np.isnan(replay.rms_at(3)).all()


def test_reject_unreliable_banks_and_timing(load_take):
    with pytest.raises(ValueError, match="Duplicate RMS"):
        load_take(rms=encode(np.array([1, 2, 1, 2, 3, 4, 3, 4], "<f4")))
    assert not load_take(rms=encode(np.zeros(8, "<f4"))).rms.any()
    boards = load_take().boards
    for board in boards:
        del board["binding"]
    boards[1]["channels"] = boards[1]["contactChannels"] = [1, 3]
    with pytest.raises(ValueError, match="overlapping"):
        load_take(boards=boards)
    with pytest.raises(ValueError, match="duration"):
        load_take(emgEnd=.4)
    with pytest.raises(ValueError, match="Common-clock"):
        load_take(emgRate=None, emgOffset=0)
    with pytest.raises(ValueError, match="tracking status"):
        load_take(flags=[1, 2, 1, 3])
    with pytest.raises(ValueError, match="mesh"):
        load_take(faces=encode(np.array([0, 1, 478], "<u2")))
    with pytest.raises(ValueError, match="times"):
        blink_clock_check([0]*3, 25, [0, .2, .1], np.ones((3, 2)), 0)
    assert blink_clock_check([0]*3, 25, [0, .1, .2], np.ones((3, 2)), 0) == {}


def test_variable_camera_timing_and_preview_cannot_display_activity(tmp_path):
    bundle = tmp_path / "preview.json.gz"
    data = dict(times=[0., .022, .099, .13], flags=[1]*4, frameRate=25,
                points=encode(np.zeros((4, 478, 3), "<f4")), faces="",
                channels=["example"], rms=encode(np.ones((4, 1), "<f4")),
                rmsScale=1., scale=100., reference=[0, 0, 0], crop=[0, 0, 32, 32],
                markerFrames=[0], boards=[], muscles=[],
                geometryPreview=dict(reason="Example", grid=dict(
                    rows=8, columns=8, row_pitch_mm=4., column_pitch_mm=4.)))
    with gzip.open(bundle, "wt") as stream:
        json.dump(data, stream)
    replay = FaceReplay(bundle)
    assert replay.preview_spec.span_mm == (28, 28)
    assert np.isnan(replay.rms_at(2)).all()
    assert replay.playback_index(0, .03) == 1
    assert replay.playback_index(1, .07) == 1
    assert replay.playback_index(1, .08) == 2
    assert replay.playback_index(1, 10.) == 3


def test_tmsi_grid_and_projection_preserve_physical_pitch():
    assert TMSI_LARGE_HALF.span_mm == (26.25, 61.25)
    corners = np.array([[20, 20], [60, 20], [60, 60], [20, 60]])
    points = project_marker_grid(FaceGrid("small", 4, 4, 2, 2), corners, 10, 22).reshape(4, 4, 2)
    np.testing.assert_allclose(np.diff(points[:, 0, 1]), 8)
    np.testing.assert_allclose(np.diff(points[0, :, 0]), 8)
    with pytest.raises(ValueError, match="larger"):
        project_marker_grid(FaceGrid("mismatched", 8, 8, 4, 4), corners, 16, 22)
    assert identify_tmsi_large(("CREF", *TMSI_LARGE_ORDER[:32], *reversed(TMSI_LARGE_ORDER[32:]), "AUX"))
    assert not identify_tmsi_large(list(reversed(TMSI_LARGE_ORDER)))


def test_metric_attachment_rejects_impossible_placement_and_never_stretches_fallback():
    vertices = np.array([[-45., -45., 0.],[45., -45., 0.],[45.,45.,0.],[-45.,45.,0.]])
    faces = [[0,1,2], [0,2,3]]
    anchors = np.array([[-12,-20],[12,-20],[12,20],[-12,20]])
    binding, error = drape_grid(vertices, faces, TMSI_LARGE_HALF, anchors)
    assert error < 1e-8
    points = binding.move(vertices)
    moved = rigid_fit(points, points*[1.4,.7,1] + [5,10,3])
    assert grid_pitch_error(moved, TMSI_LARGE_HALF) < 1e-8
    with pytest.raises(ValueError, match="cannot fit"):
        drape_grid(vertices*.1, faces, TMSI_LARGE_HALF, anchors*.1)


def test_signal_retains_amplitude_and_independent_clock_search():
    phase = np.arange(4000)/2000
    t, rms = centered_rms(np.sin(2*np.pi*100*phase)[:,None]*20, 2000, 25)
    assert len(t) == 50
    np.testing.assert_allclose(rms[15:35], 20/np.sqrt(2), rtol=.02)
    clock = np.arange(0, 75, .04)
    centers = [5,13,21,30,42,51,62,70]
    waveform = sum(np.exp(-((clock-peak)/.085)**2) for peak in centers)
    bipolar = 2 + 30*sum(np.exp(-((clock+1.16-peak)/.07)**2) for peak in centers)
    fits = blink_clock_check(waveform, 25, clock, np.c_[bipolar,bipolar], 1.0)
    assert fits["early"]["offset_s"] == pytest.approx(1.16, abs=.04)
    assert fits["late"]["offset_s"] == pytest.approx(1.16, abs=.04)
