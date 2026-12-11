"""Compare orientation-aware gesture decoders on pinned, prepared cue trials."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


POSTURES = ("pronated", "neutral", "supinated")
PREP_SHA = "1c1858296abfa94b9e1ae93815de80542b165d5d56bdddb061224afc55941721"
CUES_SHA = "48500f255f26b22aa8ab0323b9d3c2a2221c5312f60608c2866d4ea7e022843b"


def read_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quaternion_mean(values):
    unit = values / np.linalg.norm(values, axis=1, keepdims=True)
    return np.linalg.eigh(unit.T @ unit)[1][:, -1]


def extract_trials(prepared, cue_summary):
    prep_path = prepared / "summary.json"
    if read_sha(prep_path) != PREP_SHA or read_sha(cue_summary) != CUES_SHA:
        raise ValueError("Prepared or cue summary checksum differs from the pinned source")
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    cues = json.loads(cue_summary.read_text(encoding="utf-8"))
    if cues["source_sha256"] != PREP_SHA:
        raise ValueError("Cue summary came from a different prepared dataset")
    sessions = {r["recording"]: r for r in cues["records"]}
    rows, rejected = [], Counter()
    channel_labels = None
    for rec in prep["records"]:
        cue_record = sessions[rec["recording"]]
        trials = cue_record["trials"]
        if not trials:
            continue
        source = prepared / rec["shard"]
        if read_sha(source) != rec["sha256"]:
            raise ValueError(f"Prepared shard checksum mismatch: {source.name}")
        with np.load(source, allow_pickle=False) as data:
            if "imu1_wxyz" not in data:
                rejected["imu_stream_missing"] += len(trials)
                continue
            labels = tuple(data["channel_labels"].tolist())
            if labels != tuple(rec["channel_labels"]) or len(set(labels)) != len(labels):
                raise ValueError("Prepared channel labels do not match the recorded schema")
            if channel_labels is not None and labels != channel_labels:
                raise ValueError("Prepared channel orders differ across recordings")
            channel_labels = labels
            t, x, imu = (data[k] for k in ("time", "emg_rms", "imu1_wxyz"))
            good = data["emg_valid"].all(axis=1) & np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1)
            paired = good & data["bend_valid"].any(axis=1)
            imu_good = np.isfinite(imu).all(axis=1) & (np.linalg.norm(imu, axis=1) > 1e-8)
            references = {}
            for posture, times in cue_record["calibration_events"].items():
                starts, ends = times["start"], times["end"]
                if len(starts) == len(ends) == 1 and starts[0] + 1 < ends[0] < trials[0]["start"]:
                    mask = (t >= starts[0] + .5) & (t <= ends[0] - .5) & imu_good
                    if mask.sum() >= 10:
                        references[posture] = quaternion_mean(imu[mask])
            if references.keys() != set(POSTURES):
                rejected["incomplete_pretrial_reference"] += len(trials)
                continue
            reference_matrix = np.stack([references[p] for p in POSTURES])
            for trial in trials:
                keep = (t >= trial["start"] + .5) & (t <= trial["end"] - .5) & paired & imu_good
                if keep.sum() < 10:
                    rejected["fewer_than_10_matched_samples"] += 1
                    continue
                q = quaternion_mean(imu[keep])
                distances = 2 * np.arccos(np.clip(np.abs(reference_matrix @ q), 0, 1))
                rows.append(dict(subject=rec["subject"], recording=rec["recording"],
                                 gesture=trial["gesture"], posture=trial["posture"],
                                 repetition=trial["rep"], start=trial["start"], samples=int(keep.sum()),
                                 emg=np.log1p(x[keep].mean(axis=0)), distances=distances))
    return rows, dict(rejected)


def balanced_accuracy(truth, predictions):
    labels = np.unique(truth)
    return float(np.mean([np.mean(predictions[truth == label] == label) for label in labels]))


def classifier(x, label):
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(x, label)


def predict_folds(rows):
    subject, posture, gesture, rep = (np.array([r[k] for r in rows])
                                      for k in ("subject", "posture", "gesture", "repetition"))
    emg, dist = (np.stack([r[k] for r in rows]) for k in ("emg", "distances"))
    fused = np.column_stack((emg, dist))
    predictions, folds = [], []
    for person in np.unique(subject):
        own = subject == person
        splits = {
            "held_repetition": [(str(r), own & (rep != r), own & (rep == r), POSTURES)
                                for r in np.unique(rep[own])],
            "held_participant": [(str(person), ~own, own, POSTURES)],
            "held_posture": [(p, own & (posture != p), own & (posture == p),
                              tuple(q for q in POSTURES if q != p)) for p in POSTURES],
        }
        for scheme, cases in splits.items():
            for fold, train, test, experts in cases:
                test_postures = np.unique(posture[test])
                training_counts = [Counter(gesture[train & (posture == p)]) for p in experts]
                label_sets = [{label for label, count in counts.items() if count >= 2}
                              for counts in training_counts]
                label_sets.extend(set(gesture[test & (posture == p)]) for p in test_postures)
                common = sorted(set.intersection(*label_sets))
                tr = train & np.isin(gesture, common)
                indices = np.flatnonzero(test & np.isin(gesture, common))
                fold_info = dict(scheme=scheme, subject=str(person), fold=fold, gestures=common,
                                 train_trials=int(tr.sum()), eligible_test_trials=int(test.sum()),
                                 matched_test_trials=len(indices))
                folds.append(fold_info)
                if len(common) < 2:
                    fold_info["status"] = "insufficient_common_gestures"
                    continue
                fold_info["status"] = "evaluated"
                actual = posture[indices]
                estimated = np.array(experts)[dist[indices][:, [POSTURES.index(p) for p in experts]].argmin(axis=1)]
                pred = {
                    "pooled_emg": classifier(emg[tr], gesture[tr]).predict(emg[indices]),
                    "emg_plus_imu": classifier(fused[tr], gesture[tr]).predict(fused[indices]),
                }
                by_expert = {}
                majority = {}
                for p in experts:
                    member = tr & (posture == p)
                    by_expert[p] = classifier(emg[member], gesture[member]).predict(emg[indices])
                    counts = Counter(gesture[member])
                    majority[p] = max(common, key=lambda label: counts[label])
                pred["imu_gate"] = [by_expert[p][j] for j, p in enumerate(estimated)]
                pred["posture_only"] = [majority[p] for p in estimated]
                if scheme != "held_posture":
                    pred["cue_oracle_gate"] = [by_expert[p][j] for j, p in enumerate(actual)]
                for j, ix in enumerate(indices):
                    row = {k: v for k, v in rows[ix].items() if k not in ("emg", "distances")}
                    predictions.append(dict(**row, split=scheme, fold=fold, imu_posture=str(estimated[j]),
                                            predictions={k: str(v[j]) for k, v in pred.items()}))
    return predictions, folds


def summarize(predictions):
    results = []
    for scheme in sorted({r["split"] for r in predictions}):
        for posture in POSTURES:
            subset = [r for r in predictions if r["split"] == scheme and r["posture"] == posture]
            if not subset:
                continue
            people = []
            for person in sorted({r["subject"] for r in subset}):
                trials = [r for r in subset if r["subject"] == person]
                truth = np.array([r["gesture"] for r in trials])
                scores = {k: balanced_accuracy(truth, np.array([r["predictions"][k] for r in trials]))
                          for k in trials[0]["predictions"]}
                people.append(dict(subject=person, n_trials=len(trials), n_gestures=len(set(truth)), scores=scores,
                                   imu_agreement=float(np.mean([r["imu_posture"] == posture for r in trials]))))
            methods = people[0]["scores"]
            results.append(dict(split=scheme, posture=posture, n_trials=len(subset), participants=people,
                                scores={k: float(np.mean([p["scores"][k] for p in people])) for k in methods},
                                imu_agreement=(float(np.mean([p["imu_agreement"] for p in people]))
                                               if scheme != "held_posture" else None)))
    return results


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [("held_repetition", "Held repetition"), ("held_participant", "Held participant"),
             ("held_posture", "Held posture")]
    methods = [("pooled_emg", "Pooled EMG", "#586983"), ("emg_plus_imu", "EMG + IMU", "#9082b8"),
               ("imu_gate", "IMU-gated", "#087d78"), ("cue_oracle_gate", "Cue-oracle gate", "#d5923e")]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), sharey=True)
    for ax, (scheme, title) in zip(axes, specs):
        rows = [r for r in results if r["split"] == scheme]
        for i, (method, label, color) in enumerate(methods):
            if rows and method in rows[0]["scores"]:
                ax.bar(np.arange(len(rows)) + .18 * (i-1.5), [100*r["scores"][method] for r in rows],
                       width=.17, label=label, color=color, zorder=3)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(np.arange(len(rows)), [r["posture"].title() for r in rows])
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e2e8ef", zorder=0)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Balanced accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = args.project_root / "Results"
    rows, rejected = extract_trials(results / "cohort_prepared" / "cohortprep01",
                                    results / "cohort_cues" / "cues01" / "summary.json")
    if not rows:
        raise ValueError("No trials met the matched setup")
    predictions, folds = predict_folds(rows)
    scores = summarize(predictions)
    metadata = dict(prepared_sha256=PREP_SHA, cue_summary_sha256=CUES_SHA, code_sha256=read_sha(Path(__file__)),
                    sklearn_version=sklearn_version, numpy_version=np.__version__,
                    minimum_training_trials_per_expert_and_gesture=2,
                    matched_input_trials=len(rows), rejected=rejected, folds=folds, results=scores)
    plot(scores, args.output / "accuracy_by_posture.png")
    (args.output / "trial_predictions.json").write_text(json.dumps(predictions, allow_nan=False), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    for row in scores:
        print(row["split"], row["posture"], row["n_trials"],
              {k: round(100 * v, 1) for k, v in row["scores"].items()})


if __name__ == "__main__":
    main()
