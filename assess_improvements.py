"""Post-hoc, training-only audit of calibration and signal-descriptor pilots.

This does not alter the frozen pilot protocols, nominate a deployment, or
choose an operating threshold from validation labels.
"""

import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from baselines import metrics
from improvement_pilot import nominal_threshold, write_json
from opssat import ROOT


def rank_threshold(labels, scores, budget):
    """Alarm iff the conservative normal-reference p-value is <= budget.

    The p-value is (1 + # calibration-normal scores >= score)/(n + 1).
    Marginal interpretation requires exchangeable normal calibration and
    evaluation scores, conditional on the fitted model. This gives neither
    conditional-on-calibration nor time-drift/FDR guarantees.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Provide aligned finite one-dimensional scores and labels")
    if not np.isin(labels, [0, 1]).all() or not 0 <= budget < 1:
        raise ValueError("Use binary labels and a budget in [0, 1)")
    normal = np.sort(scores[labels == 0])
    if not len(normal):
        raise ValueError("Normal calibration scores are required")
    allowed_rank = int(np.floor(budget * (len(normal) + 1) + 1e-12))
    return float(normal[-allowed_rank]) if allowed_rank else float("inf")


def verify_sources():
    checks = []
    for folder in ("extended", "improvement_pilot", "quality_pilot"):
        plan = json.loads((ROOT / "outputs" / folder / "plan.json").read_text(encoding="utf-8"))
        for name, expected in plan["source_sha256"].items():
            actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            checks.append(dict(experiment=folder, source=name, matches=actual == expected))
            if actual != expected:
                raise ValueError(f"Frozen source changed: {folder}/{name}")
    return checks


def main():
    out = ROOT / "outputs/improvement_assessment"
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(scope="Post-hoc exploratory audit, after both pilots completed. Official training only.",
                modes=["original", "capacity_control", "quality"], budgets=[.01, .05],
                policies=["empirical_normal_quantile", "normal_rank"],
                model_selection="None; retain original predeclared candidate decisions unchanged.",
                interpretation="Three overlapping training folds, each with three paired seeds. Nine runs are not nine independent datasets.",
                reference="https://arxiv.org/abs/2104.08279",
                script_sha256=hashlib.sha256((ROOT / "assess_improvements.py").read_bytes()).hexdigest())
    plan_path = out / "plan.json"
    if plan_path.exists():
        prior = json.loads(plan_path.read_text(encoding="utf-8")); prior.pop("created_utc", None)
        if prior != plan:
            raise ValueError("Assessment changed; use a separate output directory")
    else:
        write_json(plan_path, dict(plan, created_utc=datetime.now(timezone.utc).isoformat()))
    source_checks = verify_sources()
    rows, predictions = [], []
    for directory in sorted((ROOT / "outputs/quality_pilot/runs").iterdir()):
        if not (directory / "complete.json").exists():
            raise ValueError(f"Incomplete fit: {directory.name}")
        run = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        cal = pd.read_csv(directory / "calibration_scores.csv")
        val = pd.read_csv(directory / "predictions.csv")
        val = val[val.policy.eq("nominal_quantile") & val.budget.eq(.01)]
        if val.segment.duplicated().any() or set(val.segment) & set(cal.segment):
            raise ValueError("Calibration and validation membership must be separate")
        for budget in (.01, .05):
            for policy, function in (("empirical_normal_quantile", nominal_threshold), ("normal_rank", rank_threshold)):
                threshold = function(cal.anomaly, cal.score, budget)
                metadata = dict(mode=run["mode"], fold=run["fold"], seed=run["seed"], policy=policy, budget=budget)
                rows.append(dict(**metadata, calibration_normal_count=int(cal.anomaly.eq(0).sum()),
                                 calibration_fpr=float(cal.loc[cal.anomaly.eq(0), "score"].gt(threshold).mean()),
                                 pauc_01=roc_auc_score(val.anomaly, val.score, max_fpr=.01),
                                 **metrics(val.anomaly, val.score, threshold)))
                predictions.append(val[["segment", "channel", "anomaly", "score"]].assign(
                    **metadata, alert=val.score.gt(threshold).astype(int)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "calibration_metrics.csv", index=False)
    pd.concat(predictions).to_csv(out / "calibration_predictions.csv", index=False)
    fields = ["recall", "fpr", "average_precision", "pauc_01"]
    summary = frame.groupby(["mode", "policy", "budget"])[fields].mean()
    summary.to_csv(out / "calibration_summary.csv")
    fold_means = frame.groupby(["fold", "mode", "policy", "budget"])[fields].mean()
    fold_means.to_csv(out / "fold_means.csv")
    original = pd.read_csv(ROOT / "outputs/quality_pilot/metrics.csv")
    original = original[original.policy.eq("nominal_quantile") & original.budget.eq(.01)]
    fold_pauc = original.groupby(["fold", "mode"]).pauc_01.mean().unstack()
    fold_pauc.to_csv(out / "ranking_by_fold.csv")
    plot(original, summary, out)
    write_json(out / "verification.json", dict(
        frozen_sources=source_checks, fits=27, score_only_calibration_rows=len(frame),
        original_candidate_decision=json.loads((ROOT / "outputs/quality_pilot/assessment.json").read_text(encoding="utf-8")),
        interpretation_cautions=[
            "Exploratory repeated development evaluation; no new untouched official test.",
            "AP and pAUC are ranking metrics, not accuracy or evidence of operational event detection.",
            "The nominal calibration budget is not an upper bound on observed validation FPR.",
            "Normal-rank calibration assumes exchangeability for marginal error interpretation; no guarantee under ESA drift.",
            "Fold averages are descriptive; overlapping fits and repeated seeds do not supply independent replications.",
            "All modes receive both fixed calibration rules; no threshold or budget chosen using validation labels.",
            "Predeclared promotion failed and remains failed; this diagnostic cannot retroactively change it.",
            "Signal descriptors may encode channel-specific patterns; temporal/channel transfer remains untested.",
            "No production weights or existing evaluation artifacts were replaced."] ))
    print(summary.round(5).to_string())


def plot(original, summary, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"original": "#64748b", "capacity_control": "#b27648", "quality": "#087f8c"}
    labels = {"original": "Original", "capacity_control": "Capacity control", "quality": "Signal descriptors"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for mode in colors:
        values = original[original["mode"].eq(mode)].groupby("fold").pauc_01.mean()
        axes[0].plot(values.index + 1, values, "o-", color=colors[mode], label=labels[mode], lw=2)
        for policy, marker in (("empirical_normal_quantile", "o"), ("normal_rank", "s")):
            row = summary.loc[(mode, policy, .01)]
            axes[1].scatter(row.fpr * 100, row.recall * 100, marker=marker, s=65, color=colors[mode])
    axes[0].set(xlabel="Development fold (mean of 3 seeds)", ylabel="Standardized partial ROC AUC (FPR <= 1%)", xticks=[1, 2, 3])
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(xlabel="Observed validation FPR (%)", ylabel="Validation recall (%)")
    axes[1].set_title("1% normal-calibration budget\nCircle: empirical quantile; square: finite-sample rank", fontsize=10)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.suptitle("Training-only pilot: better ranking, unresolved alarm trade-off", fontsize=13)
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
