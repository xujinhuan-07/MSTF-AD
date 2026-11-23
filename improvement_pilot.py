"""Development-only paired ablations for residual fusion and low-FPR ranking."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from baselines import metrics, threshold_for_fpr
from mstf import MSTF
from opssat import ROOT, FEATURES, FILES, load_opssat
from preprocessing import SegmentPreprocessor


MODES = ("gate", "concat", "residual", "auxiliary", "ranked")
BUDGETS = (.01, .05)


class ResidualFusion(nn.Module):
    def __init__(self, auxiliary=False):
        super().__init__()
        base = MSTF(len(FEATURES), "mstf")
        self.temporal, self.statistics = base.temporal, base.statistics
        self.gate, self.classifier = base.gate, base.classifier
        self.bypass = nn.Sequential(nn.Linear(96, 48), nn.GELU())
        self.normalize = nn.LayerNorm(48)
        self.auxiliary = auxiliary
        if auxiliary:
            self.temporal_head = nn.Linear(48, 1)
            self.statistics_head = nn.Linear(48, 1)

    def forward(self, sequence, statistics, return_aux=False):
        temporal = self.temporal(sequence)
        statistical = self.statistics(statistics)
        joined = torch.cat([temporal, statistical], dim=1)
        weight = self.gate(joined)
        representation = self.normalize(weight * temporal + (1 - weight) * statistical + .5 * self.bypass(joined))
        logits = self.classifier(representation).squeeze(1)
        if return_aux and self.auxiliary:
            return logits, self.temporal_head(temporal).squeeze(1), self.statistics_head(statistical).squeeze(1)
        return logits


def build_model(mode):
    if mode in {"gate", "concat"}:
        return MSTF(len(FEATURES), "mstf" if mode == "gate" else "concat")
    if mode not in MODES:
        raise ValueError("Unknown pilot model")
    return ResidualFusion(auxiliary=mode in {"auxiliary", "ranked"})


def hard_normal_ranking(logits, labels, margin=1., negatives=8):
    positive = logits[labels.eq(1)]
    nominal = logits[labels.eq(0)]
    if not len(positive) or not len(nominal):
        return logits.sum() * 0
    hard = nominal.topk(min(negatives, len(nominal))).values
    return F.softplus(margin - (positive[:, None] - hard[None, :])).mean()


def nominal_threshold(labels, scores, budget):
    normal = np.sort(scores[labels == 0])
    if not len(normal):
        raise ValueError("Calibration requires normal examples")
    allowed = min(int(np.floor(budget * len(normal))), len(normal) - 1)
    return float(normal[-allowed - 1])


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def train(mode, inputs, labels, rows, seed, device, epochs, heartbeat):
    torch.manual_seed(seed)
    model = build_model(mode).to(device)
    # Keep batch order and dropout randomness aligned despite extra head parameters.
    generator = torch.Generator().manual_seed(seed + 23)
    loader = DataLoader(TensorDataset(*(torch.from_numpy(value[rows]) for value in inputs),
                                     torch.tensor(labels[rows], dtype=torch.float32)),
                        batch_size=64, shuffle=True, generator=generator)
    torch.manual_seed(seed + 10000)
    weight = float((labels[rows] == 0).sum() / labels[rows].sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    began = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        totals = np.zeros(3)
        for sequence, statistics, target in loader:
            if time.perf_counter() - began > 900:
                raise TimeoutError("Pilot fit exceeded 15 minutes")
            sequence, statistics, target = sequence.to(device), statistics.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            if mode in {"auxiliary", "ranked"}:
                logits, temporal, statistical = model(sequence, statistics, return_aux=True)
                auxiliary = .1 * (criterion(temporal, target) + criterion(statistical, target))
            else:
                logits = model(sequence, statistics)
                auxiliary = logits.sum() * 0
            classification = criterion(logits, target)
            ranking = .1 * hard_normal_ranking(logits, target) if mode == "ranked" else logits.sum() * 0
            loss = classification + auxiliary + ranking
            if not torch.isfinite(loss):
                raise ValueError("Non-finite pilot loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            totals += np.array([float(classification.detach()), float(auxiliary.detach()), float(ranking.detach())]) * len(target)
        schedule.step()
        record = dict(epoch=epoch + 1, classification=totals[0] / len(rows),
                      auxiliary=totals[1] / len(rows), ranking=totals[2] / len(rows))
        history.append(record)
        heartbeat(epoch + 1, record)
    model.eval()
    return model, history, time.perf_counter() - began


def scores(model, inputs, rows, device):
    values = []
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            selected = rows[start:start + 128]
            values.append(model(*(torch.from_numpy(value[selected]).to(device) for value in inputs)).cpu().numpy())
    result = np.concatenate(values).astype(np.float64)
    if not np.isfinite(result).all(): raise ValueError("Invalid pilot scores")
    return result


def aggregate(out):
    runs = [path.parent for path in sorted((out / "runs").glob("*/complete.json"))]
    frame = pd.concat([pd.read_csv(path / "metrics.csv") for path in runs], ignore_index=True)
    frame.to_csv(out / "metrics.csv", index=False)
    predictions = pd.concat([pd.read_csv(path / "predictions.csv") for path in runs], ignore_index=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    fields = ["fpr", "recall", "average_precision", "pauc_01", "f0_5"]
    summary = frame.groupby(["mode", "policy", "budget"])[fields].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(out / "summary.csv")
    fold_means = frame.groupby(["mode", "fold", "policy", "budget"])[fields].mean().reset_index()
    fold_means.to_csv(out / "fold_means.csv", index=False)
    current = frame[frame.policy.eq("nominal_quantile") & frame.budget.eq(.01)]
    primary = current.groupby("mode")[fields].mean()
    control = primary.loc["gate"]
    decisions = []
    for mode in MODES[1:]:
        row = primary.loc[mode]
        by_fold = fold_means[(fold_means.policy == "nominal_quantile") & (fold_means.budget == .01)]
        pair = by_fold.pivot(index="fold", columns="mode", values="pauc_01")
        wins = int((pair[mode] > pair.gate).sum())
        delta = row - control
        nominate = (delta.pauc_01 >= .005 and wins >= 2 and delta.recall >= .01
                    and delta.fpr <= .0025 and delta.average_precision >= -.003)
        decisions.append({"mode":mode, "pauc_01_gain":float(delta.pauc_01), "recall_gain":float(delta.recall),
                          "fpr_change":float(delta.fpr), "ap_change":float(delta.average_precision),
                          "pauc_fold_wins":wins, "eligible_for_followup":bool(nominate)})
    pd.DataFrame(decisions).to_csv(out / "candidate_checks.csv", index=False)
    # Diagnose gate saturation without treating attention weights as causal explanations.
    gates = [pd.read_csv(path / "gates.csv") for path in runs if (path / "gates.csv").exists()]
    if gates:
        pd.concat(gates).to_csv(out / "gate_diagnostics.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    colors = ["#688da2", "#8ca6bb", "#3f8e91", "#6ba790", "#bd9972"]
    names = ["Gate", "Concat", "Residual", "+ Auxiliary", "+ Hard-normal rank"]
    stats = current.groupby("mode")[["pauc_01", "recall", "fpr"]].agg(["mean", "std"]).reindex(MODES)
    for axis, field, title, scale in zip(axes, ["pauc_01", "recall", "fpr"],
                                        ["Standardized partial AUC (FPR ≤ 1%)", "Recall (%)", "Observed validation FPR (%)"], [1,100,100]):
        axis.bar(np.arange(5), stats[field]["mean"] * scale, yerr=stats[field]["std"] * scale,
                 color=colors, width=.65, capsize=3)
        axis.set_xticks(np.arange(5), names, rotation=25, ha="right", fontsize=8)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=.15); axis.set_axisbelow(True)
    fig.suptitle("Training-partition CV / 3 folds × 3 seeds / normal-quantile 1% calibration budget")
    fig.savefig(out / "comparison.png", dpi=180); plt.close(fig)
    write_json(out / "assessment.json", {
        "scope":"Official training partition only; official test untouched by this pilot",
        "fits":len(runs), "validation_units":"1594 training segments, each evaluated in one outer fold per seed",
        "summary_sd":"Descriptive variation across folds and seeds, not an independent-sample standard error",
        "promotion_rule":"pAUC01 +0.005, recall +0.01, AP ≥ -0.003, FPR increase ≤ 0.0025; pAUC gains in at least 2/3 folds; then follow-up only",
        "candidates":decisions, "deployed":False,
        "limitations":["Exploratory comparison after earlier development studies, not a new external test.",
                        "Outer training sets overlap; no independent-fold t-test or confirmatory significance claim.",
                        "Calibration FPR is an empirical budget, not a guarantee on future samples.",
                        "No new ESA training is claimed."]})
    print(primary.round(4).to_string(), flush=True)
    print(pd.DataFrame(decisions).round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/improvement_pilot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1: parser.error("Use positive epochs")
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"schema":1, "fold_seed":20261121, "inner_split_seed":"900 + fold", "folds":3,
            "seeds":[42,43,44], "modes":MODES, "epochs":args.epochs, "device":args.device,
            "scope":"OPSSAT official training only", "budgets":BUDGETS,
            "training":{"length":128,"lr":.001,"dropout":.2,"weight_decay":.0001,
                        "loss":"fit-class-ratio weighted BCE", "optimizer":"AdamW + cosine decay", "gradient_clip":5.,
                        "auxiliary_loss_weight":.1,"ranking_loss_weight":.1,"ranking_margin":1.,"hard_normal_top_k":8},
            "promotion_rule":{"pauc_01_gain_min":.005,"recall_gain_min":.01,"fpr_increase_max":.0025,
                              "ap_decrease_max":.003,"pauc_fold_wins_min":2},
            "dataset_md5":FILES, "source_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                for name in ["improvement_pilot.py","mstf.py","sequences.py","preprocessing.py","baselines.py"]}}
    plan_path = args.out / "plan.json"
    normalized = json.loads(json.dumps(plan))
    if plan_path.exists():
        prior = json.loads(plan_path.read_text(encoding="utf-8")); prior.pop("created_utc",None)
        if prior != normalized: raise ValueError("Pilot plan changed; choose a new output directory")
    else: write_json(plan_path, dict(plan, created_utc=datetime.now(timezone.utc).isoformat()))
    features, raw = load_opssat()
    excluded = set(features.index[features.train.eq(0)])
    features = features[features.train.eq(1)]
    raw = raw[raw.segment.isin(features.index)]
    assignments = []
    splitter = StratifiedKFold(3, shuffle=True, random_state=20261121)
    for fold,(train_ids,eval_ids) in enumerate(splitter.split(features,features.anomaly)):
        fit, calibration = train_test_split(features.iloc[train_ids],test_size=.25,
                                            stratify=features.iloc[train_ids].anomaly,random_state=900+fold)
        validation = features.iloc[eval_ids]
        if set(features.channel) - set(fit.channel): raise ValueError("A fitting fold is missing a telemetry channel")
        for label, part in (("fit",fit),("calibration",calibration),("validation",validation)):
            assert not set(part.index) & excluded
            assignments.append(part[["channel","anomaly"]].assign(fold=fold,split=label))
        inputs = SegmentPreprocessor(128).fit(fit,raw).transform(features,raw)
        fit_rows = features.index.get_indexer(fit.index)
        cal_rows = features.index.get_indexer(calibration.index)
        val_rows = features.index.get_indexer(validation.index)
        for seed in (42,43,44):
            for mode in MODES:
                directory = args.out / "runs" / f"fold{fold}_{mode}_{seed}"
                if (directory / "complete.json").exists(): continue
                directory.mkdir(parents=True,exist_ok=True)
                def heartbeat(epoch,loss):
                    write_json(args.out / "progress.json",dict(run=directory.name,epoch=epoch,epochs=args.epochs,
                               loss=loss,heartbeat_utc=datetime.now(timezone.utc).isoformat()))
                heartbeat(0,None)
                model,history,duration = train(mode,inputs,features.anomaly.to_numpy(),fit_rows,seed,args.device,args.epochs,heartbeat)
                torch.save({key:value.detach().cpu() for key,value in model.state_dict().items()},directory / "weights.pt")
                cal_scores = scores(model,inputs,cal_rows,args.device)
                val_scores = scores(model,inputs,val_rows,args.device)
                calibration[["channel","anomaly"]].assign(score=cal_scores).to_csv(directory / "calibration_scores.csv")
                rows, predictions = [], []
                for budget in BUDGETS:
                    for policy,function in (("f05_constrained",threshold_for_fpr),("nominal_quantile",nominal_threshold)):
                        threshold = function(calibration.anomaly.to_numpy(),cal_scores,budget)
                        rows.append(dict(mode=mode,seed=seed,fold=fold,policy=policy,budget=budget,
                                         calibration_fpr=float((cal_scores[calibration.anomaly.eq(0)]>threshold).mean()),
                                         pauc_01=roc_auc_score(validation.anomaly,val_scores,max_fpr=.01),
                                         training_seconds=duration,parameters=sum(p.numel() for p in model.parameters()),
                                         **metrics(validation.anomaly.to_numpy(),val_scores,threshold)))
                        predictions.append(validation[["channel","anomaly"]].assign(mode=mode,seed=seed,fold=fold,
                                           policy=policy,budget=budget,score=val_scores,alert=(val_scores>threshold).astype(int)))
                pd.DataFrame(rows).to_csv(directory / "metrics.csv",index=False)
                pd.concat(predictions).to_csv(directory / "predictions.csv",index_label="segment")
                pd.DataFrame(history).to_csv(directory / "training_loss.csv",index=False)
                if mode == "gate":
                    with torch.no_grad():
                        seq = torch.from_numpy(inputs[0][val_rows]).to(args.device)
                        stat = torch.from_numpy(inputs[1][val_rows]).to(args.device)
                        weight = model.gate(torch.cat([model.temporal(seq),model.statistics(stat)],1)).cpu().numpy()
                    validation[["channel","anomaly"]].assign(gate_mean=weight.mean(1),gate_std=weight.std(1),
                        saturation=((weight<.05)|(weight>.95)).mean(1),fold=fold,seed=seed).to_csv(directory / "gates.csv")
                write_json(directory / "complete.json",dict(fold=fold,seed=seed,mode=mode,seconds=duration))
                print(f"fold={fold} seed={seed} mode={mode:10s} AP={rows[0]['average_precision']:.4f} pAUC01={rows[0]['pauc_01']:.4f} recall={rows[1]['recall']:.4f} FPR={rows[1]['fpr']:.4f} time={duration:.1f}s",flush=True)
                del model
                if args.device == "cuda": torch.cuda.empty_cache()
    pd.concat(assignments).to_csv(args.out / "fold_assignments.csv",index_label="segment")
    aggregate(args.out)
    write_json(args.out / "progress.json",dict(status="complete",heartbeat_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__": main()
