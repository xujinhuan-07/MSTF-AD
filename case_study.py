"""Summarize held-out MSTF-AD errors by segment length and sampling cadence."""
"""	复盘误报和漏报，按通道等条件统计错误，选取波形案例"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opssat import DATA, ROOT, load_opssat


def compare_alerts(rows, output):
    """Pair models within each seed and resample segments within channel and class."""
    alerts = rows.reset_index().pivot(index=["segment", "channel", "anomaly", "seed"],
                        columns="model", values="alert")
    rng = np.random.default_rng(2026)
    records = []
    for baseline in ["random_forest", "concat", "temporal", "statistics"]:
        if baseline not in alerts:
            continue
        pair = alerts[["mstf", baseline]].dropna()
        difference = (pair["mstf"] - pair[baseline]).groupby(
            level=["segment", "channel", "anomaly"]
        ).mean()
        for label, metric in [(0, "fpr"), (1, "recall")]:
            subset = difference.xs(label, level="anomaly")
            draws = np.zeros(4000, dtype=float)
            for _, block in subset.groupby(level="channel"):
                sample = rng.choice(block.to_numpy(), size=(4000, len(block)), replace=True)
                draws += sample.sum(axis=1)
            interval = np.quantile(draws / len(subset), [.025, .975])
            records.append({
                "baseline": baseline, "metric": metric, "difference_mstf_minus_baseline": subset.mean(),
                "bootstrap_95_low": interval[0], "bootstrap_95_high": interval[1],
                "segments": len(subset),
            })
    pd.DataFrame(records).to_csv(output / "paired_effects.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs" / "mstf_test")
    args = parser.parse_args()
    features, raw = load_opssat(args.data)
    rows = pd.read_csv(args.run / "predictions.csv", index_col="segment")
    rows = rows[rows["budget"].eq(.05)]
    if not rows["model"].eq("mstf").any():
        parser.error("The selected run needs predictions from the mstf variant")
    compare_alerts(rows, args.run)
    rows = rows[rows["model"].eq("mstf")]
    cases = rows.groupby("segment").agg(alert_votes=("alert", "sum"), seeds=("seed", "size"))
    cases = cases.join(features[["channel", "anomaly", "sampling", "len"]])
    cases["length_group"] = pd.cut(cases["len"], bins=[0, 40, 200, float("inf")],
                                   labels=["1–40", "41–200", "201+"])
    cases["majority_alert"] = cases["alert_votes"].gt(cases["seeds"] / 2)
    cases["disagreement"] = cases["alert_votes"].between(1, cases["seeds"] - 1)
    cases["wrong"] = cases["majority_alert"].ne(cases["anomaly"])
    cases["kind"] = cases["anomaly"].map({0: "nominal", 1: "anomaly"})
    strata = []
    for group in ["channel", "sampling", "length_group"]:
        counts = cases.groupby([group, "kind"], observed=True).agg(
            segments=("wrong", "size"), errors=("wrong", "sum"),
            disagreements=("disagreement", "sum"),
        ).reset_index(names=[group, "kind"]).rename(columns={group: "level"})
        strata.append(counts.assign(group=group))
    pd.concat(strata).to_csv(args.run / "error_strata.csv", index=False)
    cases[cases["wrong"]].to_csv(args.run / "error_cases.csv")

    errors = cases[cases["wrong"]]
    if errors.empty:
        return
    examples = []
    for label, examples_by_label in errors.groupby("anomaly"):
        examples_by_label = examples_by_label.sort_values("alert_votes", ascending=bool(label))
        for segment, row in examples_by_label.head(2).iterrows():
            examples.append((segment, row))

    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 2.65 * len(examples)),
                             layout="constrained", squeeze=False)
    for ax, (segment, row) in zip(axes[:, 0], examples):
        observed = raw[raw["segment"].eq(segment)]
        elapsed = (observed["timestamp"] - observed["timestamp"].iloc[0]).dt.total_seconds()
        error = "Missed anomaly" if row["anomaly"] else "False alarm"
        ax.scatter(elapsed, observed["value"], s=9, color="#9A4229")
        ax.set(title=f"{error} | {row['channel']} | segment {segment} | "
                     f"{row['alert_votes']}/{row['seeds']} alert votes",
               xlabel="Elapsed seconds", ylabel="Telemetry value")
        ax.grid(alpha=.2)
    fig.savefig(args.run / "error_waveforms.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
