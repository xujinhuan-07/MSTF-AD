"""Run a shared low-false-alarm protocol for baseline and MSTF-AD variants."""
"""主实验入口：比较传统基线、仅统计、仅时序、拼接、门控、单尺度和普通 BCE 等配置"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from baselines import anomaly_scores, metrics, models, split_development, threshold_for_fpr
from mstf import MSTF
from opssat import DATA, FEATURES, ROOT, load_opssat
from preprocessing import SegmentPreprocessor


VARIANTS = ["statistics", "temporal", "concat", "single_scale", "mstf", "mstf_unweighted"]
BUDGETS = (.01, .05, .10)


def model_inputs(features, raw, fit, length):
    preprocessor = SegmentPreprocessor(length).fit(fit, raw)
    return preprocessor.transform(features, raw)


def train_network(variant, inputs, labels, fit_rows, seed, args):
    torch.manual_seed(seed)
    sequence, statistics = (torch.from_numpy(data) for data in inputs)
    target = torch.from_numpy(labels.astype(np.float32))
    batches = TensorDataset(sequence[fit_rows], statistics[fit_rows], target[fit_rows])
    loader = DataLoader(batches, batch_size=64, shuffle=True)
    model = MSTF(statistics.shape[1], variant).to(args.device)
    weight = labels[fit_rows]
    ratio = 1.0 if variant == "mstf_unweighted" else (weight == 0).sum() / weight.sum()
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], device=args.device,
                                                       dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    for _ in range(args.epochs):
        model.train()
        for seq_batch, stat_batch, y_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(seq_batch.to(args.device), stat_batch.to(args.device))
            loss(logits, y_batch.to(args.device)).backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def neural_scores(variant, inputs, labels, fit_rows, eval_rows, seed, args):
    model = train_network(variant, inputs, labels, fit_rows, seed, args)
    sequence, statistics = (torch.from_numpy(data) for data in inputs)
    with torch.no_grad():
        scores = [
            model(sequence[rows].to(args.device), statistics[rows].to(args.device)).cpu().numpy()
            for rows in eval_rows
        ]
    return scores, sum(p.numel() for p in model.parameters())


def evaluate(name, seed, calibration, evaluation, calibration_scores, scores, n_parameters):
    records, predictions = [], []
    y_calibration = calibration["anomaly"].to_numpy()
    labels = evaluation["anomaly"].to_numpy()
    for budget in BUDGETS:
        threshold = threshold_for_fpr(y_calibration, calibration_scores, budget)
        records.append({
            "model": name, "seed": seed, "budget": budget, "parameters": n_parameters,
            "calibration_fpr": float((calibration_scores[y_calibration == 0] > threshold).mean()),
            **metrics(labels, scores, threshold),
        })
        predictions.append(evaluation[["channel", "anomaly"]].assign(
            model=name, seed=seed, budget=budget, score=scores,
            alert=(scores > threshold).astype(int),
        ))
    return records, predictions


def save_results(output, records, scored, evaluation):
    results = pd.DataFrame(records)
    results.to_csv(output / "metrics.csv", index=False)
    predictions = pd.concat(scored)
    predictions.to_csv(output / "predictions.csv")
    summary = results.groupby(["model", "budget"])[
        ["fpr", "recall", "average_precision", "f0_5"]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(output / "summary.csv")

    by_channel = predictions[predictions["budget"].eq(.05)].groupby(
        ["model", "seed", "channel", "anomaly"]
    )["alert"].agg(alarms="sum", segments="size", alarm_rate="mean")
    by_channel.to_csv(output / "channel_diagnostics.csv")
    print(summary.xs(.05, level="budget").round(3).to_string())

    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    for name in ["rbf_svm", "random_forest", "statistics", "temporal", "concat", "mstf"]:
        if name in summary.index.get_level_values("model"):
            line = summary.loc[name]
            ax.plot(100 * line["fpr_mean"], 100 * line["recall_mean"],
                    "o-", label=name.replace("_", " "))
    ax.axvline(5, color="#999999", linestyle=":", label="5% FPR reference")
    ax.set(xlabel="Observed false-positive rate (%)", ylabel="Recall (%)",
           title=f"{evaluation} operating points · calibration budgets 1%, 5%, 10%")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(output / "operating_points.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--official-test", action="store_true",
                        help="Evaluate a locked configuration on the official test split.")
    args = parser.parse_args()
    if args.epochs <= 0 or args.length < 8:
        parser.error("Use positive epochs and a length of at least 8")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Use distinct training seeds")
    torch.set_num_threads(3)
    features, raw = load_opssat(args.data)
    train = features[features["train"].eq(1)]
    fit, calibration, validation = split_development(train, args.split_seed)
    if args.official_test:
        evaluation = features[features["train"].eq(0)]
        evaluation_name = "Official test"
    else:
        features = train
        evaluation = validation
        evaluation_name = "Validation"
    if args.out is None:
        args.out = ROOT / "outputs" / ("mstf_test" if args.official_test else "mstf")
    inputs = model_inputs(features, raw, fit, args.length)
    fit_rows = features.index.get_indexer(fit.index)
    eval_rows = [features.index.get_indexer(frame.index) for frame in [calibration, evaluation]]
    labels = features["anomaly"].to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    records, scored = [], []
    for seed in args.seeds:
        for name, model in models(seed).items():
            training = fit[fit["anomaly"].eq(0)] if name == "isolation_forest" else fit
            model.fit(training[FEATURES], training["anomaly"])
            result, predictions = evaluate(
                name, seed, calibration, evaluation,
                anomaly_scores(model, name, calibration[FEATURES]),
                anomaly_scores(model, name, evaluation[FEATURES]), None,
            )
            records.extend(result)
            scored.extend(predictions)
        for variant in args.variants:
            (cal_scores, scores), n_parameters = neural_scores(
                variant, inputs, labels, fit_rows, eval_rows, seed, args
            )
            result, predictions = evaluate(
                variant, seed, calibration, evaluation, cal_scores, scores, n_parameters
            )
            records.extend(result)
            scored.extend(predictions)
            primary = result[1]
            print(f"{seed=} {variant:<16} AP={primary['average_precision']:.3f} "
                  f"FPR={primary['fpr']:.3f} recall={primary['recall']:.3f}", flush=True)
    save_results(args.out, records, scored, evaluation_name)
    config = dict(vars(args), budgets=BUDGETS, n_fit=len(fit),
                  n_calibration=len(calibration), n_evaluation=len(evaluation),
                  evaluation=evaluation_name)
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2),
                                         encoding="utf-8")
    pd.concat([frame[["channel", "anomaly"]].assign(split=name) for name, frame in [
        ("fit", fit), ("calibration", calibration), ("validation", validation),
    ]]).sort_index().to_csv(args.out / "development_split.csv")


if __name__ == "__main__":
    main()
