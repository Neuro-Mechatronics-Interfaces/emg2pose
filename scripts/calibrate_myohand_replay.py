"""Fit on one optical track and replay the predictions on an independent take."""

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from emg2hand.myohand_trajectory import JOINT_NAMES, MyoDigits
from emg2hand.replay_calibration import CalibrationReplay, calibration_segments, tune


def replay_file(path, output, times, angles, replay, settings, kin):
    with np.load(path, allow_pickle=False) as z:
        at, left, right = z["at"], z["left"], z["right"]
        target, palm, lengths = z["target_rad"], z["current_m"], z["lengths_m"]
    actual = np.full_like(target, np.nan)
    activation = np.full((len(at), len(replay.hand.muscles)), np.nan)
    clock = np.full(len(at), np.nan)
    count = 0
    boundaries = np.r_[0, np.flatnonzero(np.diff(left)) + 1, len(at)]
    for a, b in itertools.pairwise(boundaries):
        sl = slice(a, b)
        if not np.isfinite(target[sl]).all():
            continue
        if not np.array_equal(at[sl], np.arange(left[a] + 1, right[a])):
            raise ValueError("Incomplete test window")
        ix = np.r_[left[a], at[sl]]
        # No labels inside the blackout enter the muscle controller.
        goals = np.vstack((angles[left[a]], target[sl]))
        q, act, stamps = replay.run(settings, times[ix], goals)
        actual[sl], activation[sl], clock[sl] = q[1:], act[1:], stamps[1:]
        count += 1
    np.savez(
        output / ("calibrated-" + path.name),
        at=at,
        actual_rad=actual,
        activation=activation,
        integrated_s=clock,
        muscle_m=kin.retarget(actual, palm, lengths),
    )
    return count


def run(source, test, output):
    if source.resolve() == test.resolve():
        raise ValueError("Calibration and test recordings must differ")
    output.mkdir(parents=True, exist_ok=False)
    replay = CalibrationReplay()
    kin = MyoDigits(replay.hand.pose)
    with np.load(source / "track.npz", allow_pickle=False) as z:
        if tuple(z["names"]) != JOINT_NAMES:
            raise ValueError("Unexpected training joint order")
        times, angles = z["times"], z["angles_rad"]
    segments = calibration_segments(times, angles)
    settings, scores = tune(replay, times, angles)
    report = {
        "train": source.name,
        "test": test.name,
        "selected": asdict(settings),
        "clip_indices": [[s.start, s.stop] for s in segments],
        "grid": [{**asdict(k), "degrees": v} for k, v in scores.items()],
    }
    (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(source.name, test.name, settings, scores[settings], flush=True)
    with np.load(test / "track.npz", allow_pickle=False) as z:
        if tuple(z["names"]) != JOINT_NAMES or tuple(z["muscles"]) != replay.hand.muscle_names:
            raise ValueError("Unexpected test joint or muscle order")
        if np.array_equal(z["times"], times) and np.array_equal(z["angles_rad"], angles, equal_nan=True):
            raise ValueError("Duplicate calibration track")
        test_times, test_angles = z["times"], z["angles_rad"]
    paths = sorted(test.glob("gap-*-fold-0.npz"), key=lambda p: -int(p.name.split("-")[1]))
    if not paths or list(test.glob("gap-*-fold-1.npz")):
        raise ValueError("Expected transfer predictions")
    for path in paths:
        count = replay_file(path, output, test_times, test_angles, replay, settings, kin)
        print(path.name, count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.test, args.output)
