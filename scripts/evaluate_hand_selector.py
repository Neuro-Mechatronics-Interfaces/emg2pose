"""Learn on source out-of-fold gaps, score on the opposite take's transfer gaps."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from emg2hand.blackout_selection import (
    DigitSelector,
    prediction_features,
    training_gain,
)
from emg2hand.myohand_trajectory import FLEX


def windows(z):
    left, right, at = z["left"], z["right"], z["at"]
    bounds = np.r_[0, np.flatnonzero(np.diff(left)) + 1, len(left)]
    for a, b in itertools.pairwise(bounds):
        if not np.array_equal(at[a:b], np.arange(left[a] + 1, right[a])):
            raise ValueError("Non-contiguous blackout")
        yield slice(a, b)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def learn(folder):
    track = load(folder / "track.npz")
    dt = float(np.median(np.diff(track["times"])))
    x, y = [], []
    for path in sorted(folder.glob("gap-*-fold-*.npz")):
        z = load(path)
        for sl in windows(z):
            dt_gap = (sl.stop - sl.start) * dt
            if dt_gap <= 0.3005:
                continue
            current, registered = z["current_m"][sl], z["registered_m"][sl]
            x.append(prediction_features(current, registered, z["lengths_m"], dt_gap))
            y.append(training_gain(current, registered, track["points_m"][z["at"][sl]]))
    if not x:
        raise ValueError("No long source windows")
    return DigitSelector.fit(np.vstack(x), np.concatenate(y))


def choose(selector, z, dt):
    current, registered = z["current_m"], z["registered_m"]
    adaptive, fixed = current.copy(), current.copy()
    choices = np.zeros((len(current), 5), dtype=bool)
    scores = np.full(choices.shape, np.nan)
    for sl in windows(z):
        pred, used, score = selector.apply(
            current[sl], registered[sl], z["lengths_m"], (sl.stop - sl.start) * dt
        )
        adaptive[sl], choices[sl], scores[sl] = pred, used, score
        eligible = np.r_[False, np.repeat(np.isfinite(score), 4)]
        fixed[sl, eligible] = (current[sl, eligible] + registered[sl, eligible]) / 2
    np.testing.assert_array_equal(np.isfinite(current), np.isfinite(adaptive))
    return adaptive, fixed, choices, scores


def summarize(row, key, names, errors):
    valid = np.isfinite(errors).all(0)
    row[key + "_n"] = int(valid.sum())
    for name, err in zip(names, errors):
        subset = err[valid]
        row[key + "_" + name] = float(subset.mean()) if len(subset) else None
        row[key + "_" + name + "_p95"] = float(np.percentile(subset, 95)) if len(subset) else None


def evaluate(source, test, replay, dest):
    if source.name == test.name or source.resolve() == test.resolve():
        raise ValueError("Use the other take as the training source")
    if not list(source.glob("gap-*-fold-1.npz")) or list(test.glob("gap-*-fold-1.npz")):
        raise ValueError("Expected source out-of-fold and test transfer predictions")
    report = json.loads((replay / "calibration.json").read_text(encoding="utf-8"))
    if (report["train"], report["test"]) != (source.name, test.name):
        raise ValueError("Calibration does not match the requested training and test takes")
    selector = learn(source)
    dest.mkdir(parents=True, exist_ok=False)
    np.savez(dest / "selector.npz", **vars(selector))
    track = load(test / "track.npz")
    dt = float(np.median(np.diff(track["times"])))
    for path in sorted(test.glob("gap-*-fold-0.npz"), key=lambda p: int(p.name.split("-")[1])):
        z = load(path)
        adaptive, fixed, choices, scores = choose(selector, z, dt)
        calibrated = load(replay / ("calibrated-" + path.name))
        original = load(test / ("muscle-" + path.name))
        at = z["at"]
        for run in [calibrated, original]:
            np.testing.assert_array_equal(at, run["at"])
            mask = np.isfinite(run["actual_rad"]).all(1)
            np.testing.assert_allclose(
                run["integrated_s"][mask], track["times"][at[mask]], rtol=0, atol=0.001001
            )
        for field in ["actual_rad", "muscle_m"]:
            np.testing.assert_array_equal(np.isfinite(calibrated[field]), np.isfinite(original[field]))
        # The two optical endpoint offsets are already stored in the registered
        # kinematic track. Apply the identical offsets to both mechanical methods.
        offset = z["registered_m"] - z["joint_m"]
        aligned_old = original["muscle_m"] + offset
        aligned_new = calibrated["muscle_m"] + offset
        np.testing.assert_array_equal(np.isfinite(aligned_new), np.isfinite(calibrated["muscle_m"]))
        np.savez(
            dest / path.name,
            at=at,
            adaptive_m=adaptive,
            blended_m=fixed,
            aligned_default_m=aligned_old,
            aligned_calibrated_m=aligned_new,
            choices=choices,
            predicted_gain_mm=scores,
        )
        starts = np.r_[True, np.diff(z["left"]) != 0]
        row = {
            "train": source.name,
            "test": test.name,
            "frames": int(z["right"][0] - z["left"][0] - 1),
            "chosen_digits": int(choices[starts].sum()),
            "eligible_digits": int(np.isfinite(scores[starts]).sum()),
            "muscle_windows": int(mask[starts].sum()),
        }
        # Reference labels enter only after all predictions have been saved.
        reference = track["points_m"][at, 4::4]
        predictions = np.stack(
            [
                z["current_m"],
                fixed,
                adaptive,
                original["muscle_m"],
                calibrated["muscle_m"],
                aligned_old,
                aligned_new,
            ]
        )
        errors = 1000 * np.linalg.norm(predictions[:, :, 4::4] - reference, axis=-1)
        names = (
            "current",
            "blend",
            "adaptive",
            "default",
            "calibrated",
            "aligned_default",
            "aligned_calibrated",
        )
        summarize(row, "all_mm", names[:3], errors[:3])
        summarize(row, "whole_mm", names, errors)
        angles = np.stack([z["target_rad"], original["actual_rad"], calibrated["actual_rad"]])
        diff = np.abs(np.rad2deg(angles[:, :, FLEX] - track["angles_rad"][at][:, FLEX]))
        summarize(row, "flex_deg", ("command", "default", "calibrated"), diff)
        yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("paired", "heldout", "replay", "output"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--takes", nargs=2, type=int, required=True)
    args = ap.parse_args()
    rows = []
    for n, index in enumerate(args.takes):
        name = f"take-{index}"
        source = args.paired / f"take-{args.takes[1 - n]}"
        rows.extend(evaluate(source, args.heldout / name, args.replay / name, args.output / name))
    if not rows:
        ap.error("No test files")
    with (args.output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
