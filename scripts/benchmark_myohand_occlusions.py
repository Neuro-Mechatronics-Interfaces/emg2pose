"""Optional offline comparison against MaViS's saved EMG blackout benchmark.

Needs emg2hand[desktop] and the experimental MaViS blackout module installed or on PYTHONPATH.
The two packages remain independent at install time. Write outside the checkout.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from handtrack.applications._playback_emg import load_emg
from handtrack.processing._emg_occlusion import predict_fold, split_frames

from emg2hand.muscle_hand import MuscleHand
from emg2hand.myohand_trajectory import (
    JOINT_NAMES,
    MyoDigits,
    anchor_correct,
    track_gap,
)


def inputs(manifest, i):
    take = json.loads(manifest.read_text(encoding="utf-8-sig"))["takes"][i]
    if take.get("mode") != "hand" or "right" not in take.get("side", "").lower():
        raise ValueError("Expected a right hand review")
    with np.load(manifest.parent / take["poses"], allow_pickle=False) as z:
        t = z["times"].astype(float)
        t -= t[0]
        ids = z["subjects"]
        if (
            not np.isfinite(ids).all()
            or len(np.unique(ids)) != 1
            or not np.allclose(np.diff(t), 1 / take["hz"], rtol=0.1)
        ):
            raise ValueError("Need a single regular subject track")
        points = np.where((z["used"].sum(1) >= 2)[..., None], z["xyz"], np.nan)
    emg = load_emg(manifest.parent, take["emg"], t)
    features = np.full((len(t), len(emg.channels)), np.nan)
    for j, seconds in enumerate(t):
        index = emg.sample(seconds)
        if index is not None:
            features[j] = emg.values[index]
    return points, t, features, emg.channels, take


def lengths_from_training(points):
    """Robust optical lengths, estimated independently of the evaluation block."""
    sizes = np.linalg.norm(np.diff(points[:, 1:].reshape(-1, 5, 4, 3), axis=2), axis=3)
    usable = (sizes > 0.005) & (sizes < 0.08)
    if (usable.sum(0) < 30).any():
        raise ValueError("Insufficient training segment lengths")
    return np.nanmedian(np.where(usable, sizes, np.nan), axis=0)


def window_targets(kin, base_path, w, predictions, times, points, lengths):
    with np.load(base_path, allow_pickle=False) as base:
        if list(base["methods"]) != ["linear", "geometry", "assisted", "shifted"]:
            raise ValueError("Unexpected baseline methods")
        for key in ("at", "left", "right"):
            np.testing.assert_array_equal(base[key], getattr(w, key))
        np.testing.assert_allclose(base["seconds"], times[w.at], rtol=0, atol=1e-8)
        np.testing.assert_allclose(base["reference_m"], points[w.at], rtol=1e-6, equal_nan=True)
        baseline = base["predicted_m"][:, :, 2].astype(float)
    q = np.clip(predictions[..., 0], kin.lo.ravel()[:, None], kin.hi.ravel()[:, None])
    joint = kin.retarget(q[:, :, 2], baseline, lengths)
    return {
        "at": w.at,
        "left": w.left,
        "right": w.right,
        "times": times[w.at],
        "current_m": baseline,
        "target_rad": q[:, :, 2],
        "geometric_rad": q[:, :, 1],
        "shifted_rad": q[:, :, 3],
        "joint_m": joint,
        "lengths_m": lengths,
    }


def register(kin, points, angles, times, data):
    left, right = data["left"], data["right"]

    def residual(ix):
        return points[ix] - kin.retarget(angles[ix], points[ix], data["lengths_m"])

    fraction = (times[data["at"]] - times[left]) / (times[right] - times[left])
    registered = anchor_correct(data["joint_m"], residual(left), residual(right), fraction)
    return registered


def run_take(args, index, other=None):
    folder = args.output / f"take-{index}"
    folder.mkdir(parents=True, exist_ok=False)
    points, times, features, channels, take = inputs(args.manifest, index)
    hand = MuscleHand()
    kin = MyoDigits(hand.pose)
    angles, residual = kin.inverse(points)
    source = None
    if other is not None:
        pts, stamps, emg, names, training = inputs(args.manifest, other)
        if (
            channels != names
            or training["hz"] != take["hz"]
            or set(training["videos"]).intersection(take["videos"])
        ):
            raise ValueError("Need distinct recordings with matching channel order and camera rate")
        source = (kin.inverse(pts)[0][..., None], stamps, emg)
        transferred_lengths = lengths_from_training(pts)
    print(
        index,
        len(times),
        "frames, accepted digit fits",
        np.isfinite(angles[:, ::4]).sum(0),
        "whole hands",
        np.isfinite(angles).all(1).sum(),
        flush=True,
    )
    np.savez(
        folder / "track.npz",
        times=times,
        points_m=points,
        angles_rad=angles,
        direction_error_deg=residual,
        names=JOINT_NAMES,
        muscles=hand.muscle_names,
    )
    for fold in range(5 if source is None else 1):
        train, _ = split_frames(times, fold)
        lengths = lengths_from_training(points[train]) if source is None else transferred_lengths
        for gap, w, predictions, fitted in predict_fold(
            angles[..., None], times, features, fold, args.gaps, source=source
        ):
            if not fitted.all():
                raise ValueError("Under-observed training coordinates")
            key = f"gap-{gap}-fold-{fold}.npz"
            baseline = args.baseline / folder.name / key
            data = window_targets(kin, baseline, w, predictions, times, points, lengths)
            data["registered_m"] = register(kin, points, angles, times, data)
            np.savez(folder / key, **data)
        print(index, "fold", fold, "complete", flush=True)


def simulate(folder, gaps):
    hand = MuscleHand()
    kin = MyoDigits(hand.pose)
    with np.load(folder / "track.npz") as track:
        times = track["times"]
        angles = track["angles_rad"]
    for gap in gaps:
        count = 0
        for source in sorted(folder.glob(f"gap-{gap}-fold-*.npz")):
            with np.load(source) as z:
                left, at, target = z["left"], z["at"], z["target_rad"]
                palm, lengths = z["current_m"], z["lengths_m"]
            actual = np.full_like(target, np.nan)
            activations = np.full((len(at), len(hand.muscles)), np.nan)
            clock = np.full(len(at), np.nan)
            for start in range(0, len(at), gap):
                sl = slice(start, start + gap)
                if not np.isfinite(target[sl]).all():
                    continue
                ix = np.r_[left[start], at[sl]]
                if not np.all(np.diff(ix) == 1):
                    raise ValueError("Non-contiguous simulation")
                # Only the first pose is observed. The controller receives predicted angles thereafter.
                goals = np.vstack((angles[ix[0]], target[sl]))
                q, act, samples = track_gap(hand, times[ix], goals)
                actual[sl], activations[sl], clock[sl] = q[1:], act[1:], samples[1:]
                count += 1
            np.savez(
                folder / ("muscle-" + source.name),
                at=at,
                integrated_s=clock,
                actual_rad=actual,
                activation=activations,
                muscle_m=kin.retarget(actual, palm, lengths),
            )
        print(folder.name, gap, count, "independent simulated windows", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--takes", nargs="+", type=int, default=[0])
    ap.add_argument("--gaps", nargs="+", type=int, default=[3, 8, 15, 24, 50])
    ap.add_argument("--stage", choices=["angles", "muscle", "both"], default="both")
    ap.add_argument(
        "--transfer", action="store_true", help="Fit on the other take, using the transfer baseline"
    )
    args = ap.parse_args()
    if args.transfer and len(args.takes) != 2:
        ap.error("--transfer needs two take indices")
    for n, i in enumerate(args.takes):
        if args.stage != "muscle":
            run_take(args, i, args.takes[1 - n] if args.transfer else None)
        if args.stage != "angles":
            simulate(args.output / f"take-{i}", args.gaps)


if __name__ == "__main__":
    main()
