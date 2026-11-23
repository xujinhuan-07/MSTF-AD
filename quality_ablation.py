"""Capacity-matched 2^3 factorial descriptor ablation; official training only."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import QuantileTransformer

from assess_improvements import rank_threshold
from baselines import metrics, threshold_for_fpr
from improvement_pilot import nominal_threshold, scores, write_json
from mstf import MSTF
from opssat import ROOT, FILES, load_opssat
from preprocessing import SegmentPreprocessor
from quality_features import QUALITY_FEATURES, extract_quality
from quality_pilot import train


GROUPS = {
    "stability": QUALITY_FEATURES[:4],
    "gaps": QUALITY_FEATURES[4:6],
    "dynamics": QUALITY_FEATURES[6:],
}
MODES = {"_".join(name for name, flag in zip(GROUPS, flags) if flag) or "none": flags
         for flags in product((0, 1), repeat=3)}
FULL = "stability_gaps_dynamics"
POLICIES = {"normal_rank": rank_threshold, "nominal_quantile": nominal_threshold,
            "f05_constrained": threshold_for_fpr}
FIELDS = ["recall", "fpr", "average_precision", "pauc_01", "precision"]


def mask_features(extra, flags):
    if extra.ndim != 2 or extra.shape[1] != len(QUALITY_FEATURES) or len(flags) != 3:
        raise ValueError("Use the registered 14 columns and three group flags")
    enabled = {feature for (name, columns), flag in zip(GROUPS.items(), flags) if flag for feature in columns}
    mask = np.array([name in enabled for name in QUALITY_FEATURES])
    return np.where(mask[None, :], extra, 0).astype(np.float32)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reuse_manifest():
    source = ROOT / "outputs/quality_pilot"
    plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    for name, expected in plan["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Original pilot source changed: {name}")
    paths = [source / "plan.json", source / "fold_assignments.csv", source / "observed_descriptors.csv"]
    for fold in range(3):
        for seed in (42, 43, 44):
            for mode in ("capacity_control", "quality"):
                directory = source / "runs" / f"fold{fold}_{mode}_{seed}"
                paths.extend(directory / name for name in ("complete.json", "weights.pt", "calibration_scores.csv", "predictions.csv"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def register(out, device):
    plan = dict(schema=1, scope="Exploratory sequential development study; official training only, no new test",
                groups=GROUPS, modes=MODES, folds=3, fold_seed=20261121, inner_split_seed="900+fold",
                seeds=[42, 43, 44], device=device, epochs=30,
                capacity="All modes use 32 statistical input columns; excluded descriptors are zeroed after fit-only transformation",
                controls="Reuse 18 frozen prior runs (none/full); train remaining 54 runs under exactly the same protocol",
                training="quality_pilot.train: weighted BCE, length128, batch64, lr.001, dropout.2, cosine, clip5, final epoch30",
                primary=dict(policy="normal_rank", budget=.01),
                secondary=dict(policies=list(POLICIES), budgets=[.01, .05]),
                analyses="Report all cells; balanced factorial main effects; remove-one from full; segment and channel changes. No significance tests.",
                followup_rule=dict(vs_none=dict(pauc_gain_min=.005, recall_gain_min=.01, fpr_increase_max=.0025,
                                               ap_decrease_max=.003, pauc_fold_wins_min=2),
                                   vs_full=dict(fpr_increase_max=0., recall_decrease_max=.01),
                                   decision="Follow-up only; no automatic deployment or external validation claim"),
                dataset_md5=FILES, source_sha256={name: digest(ROOT / name) for name in (
                    "quality_ablation.py", "quality_pilot.py", "quality_features.py", "assess_improvements.py",
                    "improvement_pilot.py", "baselines.py", "mstf.py", "sequences.py", "preprocessing.py")},
                reused_artifacts=reuse_manifest())
    path = out / "plan.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8")); previous.pop("created_utc", None)
        if previous != json.loads(json.dumps(plan)):
            raise ValueError("Ablation protocol changed; use a new output directory")
    else:
        write_json(path, dict(plan, created_utc=datetime.now(timezone.utc).isoformat()))


def save_evaluation(directory, mode, fold, seed, calibration, validation, cal_scores, val_scores, parameters, reused):
    calibration[["channel", "anomaly"]].assign(score=cal_scores).to_csv(directory / "calibration_scores.csv", index_label="segment")
    rows, predictions = [], []
    for policy, function in POLICIES.items():
        for budget in (.01, .05):
            threshold = function(calibration.anomaly.to_numpy(), cal_scores, budget)
            tags = dict(mode=mode, fold=fold, seed=seed, policy=policy, budget=budget)
            rows.append(dict(**tags, parameters=parameters, reused=reused,
                             calibration_fpr=float((cal_scores[calibration.anomaly.eq(0)] > threshold).mean()),
                             pauc_01=roc_auc_score(validation.anomaly, val_scores, max_fpr=.01),
                             **metrics(validation.anomaly.to_numpy(), val_scores, threshold)))
            predictions.append(validation[["channel", "anomaly"]].assign(**tags, score=val_scores,
                                                                       alert=(val_scores > threshold).astype(int)))
    pd.DataFrame(rows).to_csv(directory / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(directory / "predictions.csv", index_label="segment")
    write_json(directory / "complete.json", dict(mode=mode, fold=fold, seed=seed, reused=reused, parameters=parameters))
    print(f"{fold=} {seed=} {mode:<25} recall={rows[0]['recall']:.4f} FPR={rows[0]['fpr']:.4f} pAUC={rows[0]['pauc_01']:.4f} reused={reused}", flush=True)


def analyze(out):
    directories = [path.parent for path in sorted((out / "runs").glob("*/complete.json"))]
    if len(directories) != 72:
        raise ValueError(f"Expected 72 cells including 18 reused controls, got {len(directories)}")
    frame = pd.concat([pd.read_csv(path / "metrics.csv") for path in directories], ignore_index=True)
    frame.to_csv(out / "metrics.csv", index=False)
    prediction = pd.concat([pd.read_csv(path / "predictions.csv") for path in directories], ignore_index=True)
    prediction.to_csv(out / "predictions.csv", index=False)
    primary = frame[frame.policy.eq("normal_rank") & frame.budget.eq(.01)]
    summary = primary.groupby("mode")[FIELDS].mean().reindex(MODES)
    summary.to_csv(out / "primary_summary.csv")
    primary.groupby(["fold", "mode"])[FIELDS].mean().to_csv(out / "primary_fold_means.csv")
    effects, removals, interactions = [], [], []
    paired = primary.set_index(["fold", "seed", "mode"])[FIELDS].unstack("mode")
    for position, group in enumerate(GROUPS):
        deltas = []
        for mode, flags in MODES.items():
            if flags[position]:
                off = tuple(0 if i == position else flag for i, flag in enumerate(flags))
                reference = next(name for name, value in MODES.items() if value == off)
                delta = pd.DataFrame({field: paired[(field, mode)] - paired[(field, reference)] for field in FIELDS})
                effects.extend(dict(group=group, with_mode=mode, without_mode=reference, fold=fold, seed=seed, **row.to_dict())
                               for (fold, seed), row in delta.iterrows())
                if mode == FULL:
                    removals.append(dict(removed_group=group, remaining_mode=reference,
                                         **{field + "_change_on_removal": -float(delta[field].mean()) for field in FIELDS}))
    pd.DataFrame(effects).to_csv(out / "factorial_paired_effects.csv", index=False)
    pd.DataFrame(effects).groupby("group")[FIELDS].mean().to_csv(out / "group_effects.csv")
    pd.DataFrame(removals).to_csv(out / "remove_one_group.csv", index=False)
    # Difference-of-differences for each pair, averaged over inclusion of the third group.
    names = list(GROUPS)
    for first in range(3):
        for second in range(first + 1, 3):
            third = next(i for i in range(3) if i not in (first, second))
            for flag in (0, 1):
                cells = {}
                for a, b in product((0, 1), repeat=2):
                    flags = [0, 0, 0]; flags[first] = a; flags[second] = b; flags[third] = flag
                    cells[a, b] = next(name for name, value in MODES.items() if value == tuple(flags))
                for field in FIELDS:
                    difference = paired[field][cells[1, 1]] - paired[field][cells[1, 0]] - paired[field][cells[0, 1]] + paired[field][cells[0, 0]]
                    interactions.append(dict(first=names[first], second=names[second], third_enabled=flag,
                                             metric=field, mean_interaction=float(difference.mean())))
    pd.DataFrame(interactions).to_csv(out / "interactions.csv", index=False)
    pred = prediction[prediction.policy.eq("normal_rank") & prediction.budget.eq(.01)]
    reference = pred[pred["mode"].eq("none")][["segment", "fold", "seed", "alert"]].rename(columns={"alert": "reference_alert"})
    changed = pred.merge(reference, on=["segment", "fold", "seed"], validate="many_to_one")
    changed["transition"] = np.select([changed.alert.eq(1) & changed.reference_alert.eq(0),
                                       changed.alert.eq(0) & changed.reference_alert.eq(1)],
                                      ["added_alert", "removed_alert"], default="unchanged")
    changed[changed.transition.ne("unchanged")].to_csv(out / "changed_cases.csv", index=False)
    changed.groupby(["mode", "channel", "anomaly", "transition"]).size().rename("segment_seed_count").to_csv(out / "channel_transitions.csv")
    fold_means = primary.groupby(["fold", "mode"]).pauc_01.mean().unstack()
    decisions = []
    for mode in MODES:
        if mode == "none":
            continue
        delta = summary.loc[mode] - summary.loc["none"]
        delta_full = summary.loc[mode] - summary.loc[FULL]
        wins = int((fold_means[mode] > fold_means["none"]).sum())
        eligible = bool(delta.pauc_01 >= .005 and delta.recall >= .01 and delta.fpr <= .0025
                        and delta.average_precision >= -.003 and wins >= 2
                        and delta_full.fpr <= 1e-12 and delta_full.recall >= -.01)
        decisions.append(dict(mode=mode, pauc_gain=float(delta.pauc_01), recall_gain=float(delta.recall),
                              fpr_change=float(delta.fpr), full_recall_change=float(delta_full.recall),
                              full_fpr_change=float(delta_full.fpr), pauc_fold_wins=wins, eligible_for_followup=eligible))
    pd.DataFrame(decisions).to_csv(out / "candidate_checks.csv", index=False)
    write_json(out / "assessment.json", dict(scope="OPSSAT official training only, repeated exploratory development",
        completed_cells=72, newly_trained=54, reused_controls=18, primary_policy="normal_rank", primary_budget=.01,
        decisions=decisions, deployed=False,
        caution="Balanced descriptive group effects include interactions; nine fold-seed runs are not independent datasets. No significance claims."))
    plot(summary, out)
    print(summary.round(4).to_string()); print(pd.DataFrame(decisions).round(4).to_string(index=False))


def plot(summary, out):
    labels = {"none": "No new features", "dynamics": "Dynamics", "gaps": "Gaps", "gaps_dynamics": "Gaps + dynamics",
              "stability": "Stability", "stability_dynamics": "Stability + dynamics", "stability_gaps": "Stability + gaps", FULL: "All groups"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
    for ax, field, title, scale in zip(axes, ["recall", "fpr", "pauc_01"], ["Recall (%)", "Observed FPR (%)", "Standardized pAUC (FPR <= 1%)"], [100, 100, 1]):
        ax.barh(range(8), summary[field] * scale, color=["#64748b" if name == "none" else "#087f8c" for name in summary.index])
        ax.set_yticks(range(8), [labels[name] for name in summary.index] if ax is axes[0] else [])
        ax.invert_yaxis(); ax.set_xlabel(title); ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        for i, value in enumerate(summary[field] * scale):
            ax.text(value, i, f" {value:.2f}" if scale == 100 else f" {value:.4f}", va="center", fontsize=8)
        ax.set_xlim(0, float(summary[field].max() * scale * 1.18))
    fig.suptitle("Capacity-matched descriptor ablation | training-only 3 folds x 3 seeds\nFixed normal-rank calibration, 1% budget; validation FPR is observed", fontsize=11)
    fig.savefig(out / "group_comparison.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/quality_ablation")
    args = parser.parse_args()
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    args.out.mkdir(parents=True, exist_ok=True); register(args.out, args.device)
    features, raw = load_opssat(); features = features[features.train.eq(1)]; raw = raw[raw.segment.isin(features.index)]
    quality = extract_quality(features, raw)
    quality.to_csv(args.out / "observed_descriptors.csv")
    assignments = []
    for fold, (training, evaluation) in enumerate(StratifiedKFold(3, shuffle=True, random_state=20261121).split(features, features.anomaly)):
        fit, cal = train_test_split(features.iloc[training], test_size=.25, stratify=features.iloc[training].anomaly, random_state=900 + fold)
        val = features.iloc[evaluation]
        for name, part in (("fit", fit), ("calibration", cal), ("validation", val)):
            assignments.append(part[["channel", "anomaly"]].assign(fold=fold, split=name))
        sequence, statistics = SegmentPreprocessor(128).fit(fit, raw).transform(features, raw)
        transformer = QuantileTransformer(n_quantiles=min(256, len(fit)), output_distribution="normal", random_state=42)
        transformer.fit(quality.loc[fit.index].to_numpy())
        extra = transformer.transform(quality.to_numpy()).astype(np.float32)
        fit_rows = features.index.get_indexer(fit.index); cal_rows = features.index.get_indexer(cal.index); val_rows = features.index.get_indexer(val.index)
        for seed in (42, 43, 44):
            for mode, flags in MODES.items():
                directory = args.out / "runs" / f"fold{fold}_{mode}_{seed}"
                if (directory / "complete.json").exists():
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                def heartbeat(epoch, loss):
                    write_json(args.out / "progress.json", dict(run=directory.name, epoch=epoch, epochs=30, loss=loss,
                                                               heartbeat_utc=datetime.now(timezone.utc).isoformat()))
                heartbeat(0, None)
                if mode in ("none", FULL):
                    source_mode = "capacity_control" if mode == "none" else "quality"
                    source = ROOT / "outputs/quality_pilot/runs" / f"fold{fold}_{source_mode}_{seed}"
                    old_cal = pd.read_csv(source / "calibration_scores.csv").set_index("segment").loc[cal.index]
                    old_val = pd.read_csv(source / "predictions.csv")
                    old_val = old_val[old_val.policy.eq("nominal_quantile") & old_val.budget.eq(.01)].set_index("segment").loc[val.index]
                    np.testing.assert_array_equal(old_cal.anomaly, cal.anomaly)
                    np.testing.assert_array_equal(old_val.anomaly, val.anomaly)
                    cal_scores, val_scores = old_cal.score.to_numpy(), old_val.score.to_numpy()
                    parameters = sum(p.numel() for p in MSTF(32, "mstf").parameters())
                    write_json(directory / "source.json", dict(directory=str(source.relative_to(ROOT)), weights_sha256=digest(source / "weights.pt")))
                else:
                    inputs = (sequence, np.concatenate([statistics, mask_features(extra, flags)], axis=1))
                    model, history, duration = train(inputs, features.anomaly.to_numpy(), fit_rows, seed, args.device, heartbeat)
                    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, directory / "weights.pt")
                    pd.DataFrame(history).to_csv(directory / "training_loss.csv", index=False)
                    write_json(directory / "training.json", dict(seconds=duration, active_groups=[name for name, flag in zip(GROUPS, flags) if flag]))
                    cal_scores = scores(model, inputs, cal_rows, args.device); val_scores = scores(model, inputs, val_rows, args.device)
                    parameters = sum(p.numel() for p in model.parameters()); del model
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                save_evaluation(directory, mode, fold, seed, cal, val, cal_scores, val_scores, parameters, mode in ("none", FULL))
    pd.concat(assignments).to_csv(args.out / "fold_assignments.csv", index_label="segment")
    analyze(args.out)
    write_json(args.out / "progress.json", dict(status="complete", heartbeat_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    main()
