"""Replay one named joint-angle trajectory through the MyoHand muscle controller."""

import argparse
import json
from pathlib import Path

import numpy as np

from emg2hand.muscle_hand import FLEXION_JOINTS, MuscleHand


def select_flexion(values, names):
    values = np.asarray(values)
    if (values.ndim != 2 or names.shape != (values.shape[1],)
            or names.dtype.kind != "U" or len(set(names)) != len(names)):
        raise ValueError("Expected unique Unicode joint names matching the trajectory columns")
    indices = {name: i for i, name in enumerate(names)}
    missing = set(FLEXION_JOINTS) - indices.keys()
    if missing:
        raise ValueError("Missing flexion joints: " + ", ".join(sorted(missing)))
    return values[:, [indices[name] for name in FLEXION_JOINTS]]


def load_trajectory(path, deployment_summary=None, trial=None):
    with np.load(path, allow_pickle=False) as source:
        if deployment_summary is None:
            names = source["joint_names"]
            time = source["time_s"]
            target = source["target_rad"]
            reference = source.get("reference_rad")
            valid = source.get("reference_valid")
        else:
            names = np.asarray(json.loads(deployment_summary.read_text(encoding="utf-8-sig"))["joint_names"])
            rows = np.flatnonzero(source["trial"] == trial)
            if not rows.size:
                raise ValueError(f"Trial {trial!r} is absent from the archive")
            time = source["time"]
            rows = rows[np.argsort(time[rows], kind="stable")]
            time = time[rows]
            target = source["filtered_rad"][rows]
            reference = source["target_rad"][rows]
            valid = source["valid"][rows]
    if valid is not None and reference is None:
        raise ValueError("reference_valid requires reference_rad")
    return (
        time,
        select_flexion(target, names),
        None if reference is None else select_flexion(reference, names),
        None if valid is None else select_flexion(valid, names),
    )


def synthetic_trajectory():
    time = np.arange(301) * .02
    peak = np.deg2rad([-20., -25., *([20., 35., 20.] * 4)])
    progress = np.minimum(np.clip(time - 1, 0., 1.), np.clip(5 - time, 0., 1.))
    target = (.5 - .5 * np.cos(np.pi * progress[:, None])) * peak
    return time, target, None, None


def replay(time, target, reference=None, reference_valid=None):
    time, target = np.asarray(time, dtype=float), np.asarray(target, dtype=float)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0) or target.shape != (len(time), len(FLEXION_JOINTS))):
        raise ValueError("Expected increasing finite timestamps and one row of flexion targets per sample")
    if reference_valid is not None and reference is None:
        raise ValueError("Reference validity requires a reference trajectory")
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        if reference.shape != target.shape:
            raise ValueError("Reference and target shapes differ")
        valid = np.isfinite(reference)
        if reference_valid is not None:
            reference_valid = np.asarray(reference_valid)
            if reference_valid.shape != target.shape or reference_valid.dtype.kind != "b":
                raise ValueError("Reference validity must be a boolean mask matching the reference")
            valid &= reference_valid

    hand = MuscleHand()
    dt = hand.model.opt.timestep
    duration = float(time[-1]) - float(time[0])
    if duration / dt >= 2**63:
        raise ValueError("Trajectory duration exceeds the native step range")
    time = time - time[0]
    steps = np.ceil(time / dt - 1e-8).astype(np.int64)
    if np.any(np.diff(steps) <= 0):
        raise ValueError("Each input sample must occupy a distinct native simulation step")

    pose, governed, excitation, activation, status = [], [], [], [], []
    peak_overshoot = peak_excitation = 0.
    previous = 0
    for index, step in enumerate(steps):
        # Advance using earlier commands before applying the sample at this time.
        for _ in range(step - previous):
            hand.step()
            qpos = hand.data.qpos
            overshoot = np.maximum(hand.pose.lo - qpos, qpos - hand.pose.hi).max()
            peak_overshoot = max(peak_overshoot, float(overshoot))
            peak_excitation = max(peak_excitation, float(hand.data.ctrl.max()))
        previous = step
        pose.append(hand.data.qpos[hand.joints])
        governed.append(hand.reference.copy())
        excitation.append(hand.data.ctrl[hand.muscles])
        activation.append(hand.data.act[hand.activation_ids])
        status.append(hand.status)
        hand.set_target(target[index])

    result = dict(time_s=time, simulated_time_s=steps * dt, joint_names=np.array(FLEXION_JOINTS),
                  actuator_names=np.array(hand.muscle_names), target_rad=target,
                  pose_rad=np.array(pose), governed_rad=np.array(governed),
                  excitation=np.array(excitation), activation=np.array(activation),
                  reference_status=np.array(status))
    summary = dict(samples=len(time), step_s=dt, peak_excitation=peak_excitation,
                   peak_joint_limit_overshoot_deg=float(np.rad2deg(peak_overshoot)))
    # Match the legacy replay's one-second warm-up and use common valid entries.
    tracking = (time >= 1.) & (result["reference_status"] == "tracking")
    if tracking.any():
        error = result["pose_rad"][tracking] - result["governed_rad"][tracking]
        summary["controller_rmse_deg"] = float(np.rad2deg(np.sqrt(np.mean(error**2))))
    if reference is not None:
        result.update(reference_rad=reference, reference_valid=valid)
        score = valid & tracking[:, None] & np.isfinite(target)
        summary["scored_reference_values"] = int(score.sum())
        if score.any():
            for key, values in (("simulated", result["pose_rad"]), ("direct", target)):
                error = values[score] - reference[score]
                summary[f"{key}_vs_reference_rmse_deg"] = float(np.rad2deg(np.sqrt(np.mean(error**2))))
    return result, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Trajectory NPZ; omit for a synthetic trial")
    parser.add_argument("--deployment-summary", type=Path, help="Summary JSON for a deployment examples NPZ")
    parser.add_argument("--trial", help="Trial ID when reading deployment examples")
    parser.add_argument("--output", type=Path, help="Optional path for a new replay NPZ")
    args = parser.parse_args()
    if (args.trial is None) != (args.deployment_summary is None) or args.deployment_summary and args.input is None:
        parser.error("--input, --deployment-summary and --trial are required together for deployment examples")
    if args.output is not None and args.output.exists():
        parser.error("Output already exists")
    try:
        data = (synthetic_trajectory() if args.input is None
                else load_trajectory(args.input, args.deployment_summary, args.trial))
        result, summary = replay(*data)
        if args.output is not None:
            with args.output.open("xb") as stream:
                np.savez_compressed(stream, **result, summary_json=np.array(json.dumps(summary)))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
