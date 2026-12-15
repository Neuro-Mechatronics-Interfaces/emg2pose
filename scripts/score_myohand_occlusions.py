"""Summarize paired held-out errors from benchmark_myohand_occlusions.py."""

import argparse
import csv
from pathlib import Path

import numpy as np
from benchmark_myohand_occlusions import register

from emg2hand.muscle_hand import MuscleHand
from emg2hand.myohand_trajectory import FLEX, MyoDigits


def measurements(folder, kin, gap):
    with np.load(folder / "track.npz") as z:
        times, points, angles = z["times"], z["points_m"], z["angles_rad"]
    for fold in range(5 if (folder / f"gap-{gap}-fold-1.npz").exists() else 1):
        f = folder / f"gap-{gap}-fold-{fold}.npz"
        with np.load(f) as z, np.load(f.with_name("muscle-" + f.name)) as sim:
            at = z["at"]
            np.testing.assert_array_equal(at, sim["at"])
            current = z["current_m"]
            registered = register(kin, points, angles, times, z)
            if "registered_m" in z:
                np.testing.assert_allclose(registered, z["registered_m"], equal_nan=True)
            actual = sim["actual_rad"]
            muscle = sim["muscle_m"]
            # Current model predicts landmarks. Fit its angles using the same axes
            # without filtering out poorly aligned predictions from the score.
            current_rad, _ = kin.inverse(current, max_error_deg=180.0)
            positions = np.stack([current, z["joint_m"], registered, (current + registered) / 2, muscle])
            blend_rad, _ = kin.inverse(positions[3], max_error_deg=180.0)
            coordinates = np.stack(
                [current_rad, z["geometric_rad"], z["target_rad"], z["shifted_rad"], blend_rad, actual]
            )
            ref = points[at]
            tip_error = 1000 * np.linalg.norm(positions[:, :, 4::4] - ref[:, 4::4], axis=-1)
            angle_error = np.abs(np.rad2deg(coordinates[:, :, FLEX] - angles[at][:, FLEX]))
            supported = np.isfinite(actual).all(1)
            if supported.any():
                assert np.max(abs(sim["integrated_s"][supported] - times[at][supported])) <= 0.001001
                assert np.isfinite(sim["activation"][supported]).all()
            yield tip_error, angle_error, supported


def score(folder, kin, gap):
    errors, angle_errors, supported = zip(*measurements(folder, kin, gap))
    tips = np.concatenate(errors, axis=1)
    degrees = np.concatenate(angle_errors, axis=1)
    row = {
        "take": folder.name,
        "hidden_frames": gap,
        "simulated_windows": int(np.concatenate(supported).sum() // gap),
        "baseline_tip_samples": int(np.isfinite(tips[0]).sum()),
    }
    for key, array, count, names in [
        ("tip_mm", tips, 4, ("current", "joint", "registered", "blend", "muscle")),
        ("flex_deg", degrees, 5, ("current", "geometry", "joint", "shifted", "blend", "muscle")),
    ]:
        for subset, n in (("digit", count), ("whole", len(names))):
            ok = np.isfinite(array[:n]).all(0)
            row[f"{key}_{subset}_n"] = int(ok.sum())
            for name, values in zip(names[:n], array[:n]):
                x = values[ok]
                row[f"{key}_{subset}_{name}"] = float(np.mean(x)) if len(x) else None
                row[f"{key}_{subset}_{name}_p95"] = float(np.percentile(x, 95)) if len(x) else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gaps", nargs="+", type=int, default=[3, 8, 15, 24, 50])
    args = parser.parse_args()
    kin = MyoDigits(MuscleHand().pose)
    rows = []
    for folder in sorted(args.output.glob("take-*")):
        for gap in args.gaps:
            row = score(folder, kin, gap)
            rows.append(row)
            print(
                folder.name,
                gap,
                row["simulated_windows"],
                "mean mm on complete simulations",
                [row[f"tip_mm_whole_{m}"] for m in ("current", "joint", "registered", "blend", "muscle")],
                flush=True,
            )
    if not rows:
        parser.error("No take folders")
    with (args.output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
