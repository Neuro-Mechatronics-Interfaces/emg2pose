"""Run private EMG2Hand stages locally, with a read-only plan by default.

Resume verifies cached inputs and artifacts. Keep stale outputs and choose a
fresh results directory if their provenance differs from the current run.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from audit_reconstruct_landmarks_orientation import REF as LANDMARK_SCHEMA
from emg2hand.batch import plan, prepare_batch
from emg2hand.dataset import PREPARED_SCHEMA_VERSION
from emg2hand.io import file_sha256


SCRIPTS = Path(__file__).resolve().parent


def pair(path):
    return path, path.with_suffix(".json")


def existing_outputs(outputs):
    present = [path.exists() for path in outputs]
    if any(present) and not all(path.is_file() for path in outputs):
        raise ValueError(f"Incomplete or invalid cached output: {outputs[0]}")
    return all(present)


def require_cache_metadata(path, expected):
    try:
        actual = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot verify cached output metadata: {path}") from error
    if not isinstance(actual, dict):
        raise ValueError(f"Invalid cached output metadata: {path}")
    mismatches = [key for key, value in expected.items() if actual.get(key) != value]
    if mismatches:
        raise ValueError(f"Stale cached output {path}, mismatched: {', '.join(mismatches)}. Use a fresh results directory.")


def require_prepared(path, expected):
    require_cache_metadata(path.with_suffix(".json"), expected)
    with np.load(path, allow_pickle=False) as prepared:
        if "angle_valid" not in prepared:
            raise ValueError(f"Stale prepared cache {path}, missing angle_valid. Use a fresh results directory.")
        mask = prepared["angle_valid"]
        if mask.dtype != np.dtype(bool) or mask.shape != prepared["angles"].shape:
            raise ValueError(f"Invalid angle_valid in {path}. Use a fresh results directory.")


def fingerprints(paths):
    return {str(path): file_sha256(path) for path in paths}


def invoke(script, flags, execute, *, outputs=(), inputs=(), metadata=None):
    arguments = [str(value) for value in flags]
    script_path = SCRIPTS / script
    command = [sys.executable, str(script_path), *arguments]
    if outputs:
        # Standalone landmark exports carry their own provenance. The other
        # stages record source and output hashes alongside the generated files.
        receipt = outputs[0].with_name(outputs[0].name + ".workflow.json")
        if existing_outputs(outputs):
            if metadata is not None:
                require_cache_metadata(outputs[1], metadata)
            else:
                require_cache_metadata(receipt, {
                    "arguments": arguments, "script": script, "script_sha256": file_sha256(script_path),
                    "inputs": fingerprints(inputs), "outputs": fingerprints(outputs),
                })
            print("SKIP verified:", outputs[0], flush=True)
            return
        if receipt.exists():
            raise ValueError(f"Incomplete cached output for {receipt}. Use a fresh results directory.")

    print("RUN" if execute else "PLAN", subprocess.list2cmdline(command), flush=True)
    if not execute:
        return
    tracked_inputs = fingerprints(inputs) if outputs and metadata is None else None
    subprocess.run(command, check=True)
    if outputs and not existing_outputs(outputs):
        raise ValueError(f"Stage produced no output: {outputs[0]}")
    if metadata is not None:
        require_cache_metadata(outputs[1], metadata)
    elif tracked_inputs is not None:
        if fingerprints(inputs) != tracked_inputs:
            raise ValueError(f"Stage inputs changed while running: {script}")
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump({
                "arguments": arguments, "script": script, "script_sha256": file_sha256(script_path),
                "inputs": tracked_inputs, "outputs": fingerprints(outputs),
            }, stream, indent=2)


def run_session(args, root, out, row):
    session = row["session"]
    source, labels = Path(row["candidate_xdf"][0]).resolve(), Path(row["labels"]).resolve()
    processed = out / "processed"
    prefix = f"{args.subject}_{session}"
    slot = args.hand_slot
    prep = processed / f"{prefix}_run-001_prepared.npz"
    kin = processed / f"{prefix}_run-001_landmark_orientation_slot{slot}.npz"
    common = ["--results-root", out, "--subject", args.subject, "--session", session, "--hand-slot", slot]

    has_prepared = existing_outputs(pair(prep))
    # A new dry run only describes its actions. It need not hash a raw XDF
    # unless an existing artifact needs to be validated.
    source_hash = file_sha256(source) if has_prepared or args.execute else None
    if has_prepared or args.execute:
        expected = {
            "prepared_schema_version": PREPARED_SCHEMA_VERSION,
            "source": str(source), "source_sha256": source_hash,
            "labels": str(labels), "labels_sha256": file_sha256(labels),
            "subject": args.subject, "session": session,
            "emg_stream": "OpenEphys_EMG", "angle_stream": "StereoHandTracker_Angles",
        }
    if has_prepared:
        require_prepared(prep, expected)
        print("SKIP verified:", prep, flush=True)
    else:
        print("RUN prepare-batch" if args.execute else "PLAN prepare-batch", session, flush=True)
        if args.execute:
            result = prepare_batch(root, args.subject, [session], processed, execute=True)
            print(json.dumps(result, indent=2), flush=True)
            if result[0]["status"] != "prepared" or not existing_outputs(pair(prep)):
                raise ValueError(f"Preparation failed for {session}")
            require_prepared(prep, expected)

    has_landmarks = existing_outputs(pair(kin))
    if has_landmarks and not (has_prepared or args.execute):
        raise ValueError(f"Landmark cache requires its prepared input: {kin}")
    landmark_metadata = {
        "schema_revision": LANDMARK_SCHEMA, "source": str(source), "source_sha256": source_hash,
        "hand_slot": slot, "laterality": args.laterality, "max_gap_s": .1, "neutral_interval_s": [None, None],
        "prepared": str(prep), "prepared_sha256": file_sha256(prep) if has_prepared or args.execute else None,
    }
    invoke("audit_reconstruct_landmarks_orientation.py",
           ["--data-root", root, *common, "--laterality", args.laterality],
           args.execute, outputs=pair(kin), metadata=landmark_metadata)
    invoke("inspect_landmark_quality.py", common, args.execute)
    extended = processed / f"{prefix}_extended_slot{slot}.npz"
    benchmark_inputs = (prep, kin, SCRIPTS / "benchmark_masked_human.py")
    shared_benchmark_inputs = (*benchmark_inputs, SCRIPTS / "benchmark_human_extended.py")
    invoke("benchmark_human_extended.py",
           ["--results-root", out, "--subject", args.subject, "--sessions", session, "--hand-slot", slot],
           args.execute, outputs=pair(extended), inputs=benchmark_inputs)
    invoke("report_human_benchmark.py", ["--predictions", extended], args.execute,
           outputs=(extended.with_suffix(".html"),), inputs=pair(extended))
    oracle = processed / f"{prefix}_orientation_oracle_slot{slot}.npz"
    invoke("benchmark_orientation_oracle.py", common, args.execute,
           outputs=pair(oracle), inputs=shared_benchmark_inputs)
    targets = kin.with_name(kin.stem + "_ik_targets.npz")
    invoke("prepare_ik_targets.py", common, args.execute, outputs=pair(targets), inputs=(kin,))
    if args.mlp:
        mlp = processed / f"{prefix}_mlp_slot{slot}.npz"
        invoke("benchmark_temporal_mlp.py", common, args.execute, outputs=pair(mlp), inputs=shared_benchmark_inputs)
        invoke("report_human_benchmark.py", ["--predictions", mlp], args.execute,
               outputs=(mlp.with_suffix(".html"),), inputs=pair(mlp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=os.getenv("DATA_ROOT"))
    parser.add_argument("--results-root", default=os.getenv("RESULTS_ROOT"))
    parser.add_argument("--subject", default="sub-001")
    parser.add_argument("--sessions", nargs="+", default=["ses-008"])
    parser.add_argument("--hand-slot", type=int, choices=(0, 1), default=0)
    parser.add_argument("--laterality", choices=("right", "left", "unknown"), default="right")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mlp", action="store_true", help="also run the optional neural baseline")
    args = parser.parse_args()
    if not args.data_root or not args.results_root:
        parser.error("provide DATA_ROOT and RESULTS_ROOT")
    root, out = Path(args.data_root).resolve(strict=True), Path(args.results_root).resolve()
    if root == out or root in out.parents:
        parser.error("results must be outside raw data")
    try:
        rows = plan(root, args.subject, args.sessions)
        print(json.dumps(rows, indent=2), flush=True)
        if any(row["status"] != "ready" for row in rows):
            raise ValueError("Dataset plan not ready")
        for row in rows:
            run_session(args, root, out, row)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Workflow failed: {error}\n")
    print("Done." if args.execute else "Dry run only. Add --execute to run.")


if __name__ == "__main__":
    main()
