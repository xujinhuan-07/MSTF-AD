"""Compare channel runs and summarize unique mission events."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from esa_audit import CHANNELS
from esa_rolling import PRIMARY_BUDGET
from opssat import ROOT


PROTOCOL_KEYS = [
    "bins_minutes", "lookback_bins", "threshold_history_days", "history_lag_days",
    "min_history_windows", "daily_update_timezone", "threshold_history_labels",
    "primary_budget", "budgets", "seed",
]
OPERATING_POINT = ["model", "policy", "budget"]


def summarize_group(scores, matches, bins_minutes):
    event_keys = OPERATING_POINT + ["category", "event_id"]
    if matches.duplicated(event_keys + ["channel"]).any():
        raise ValueError("Each event may only have one verdict per channel and operating point")
    events = matches.groupby(event_keys).agg(
        annotated_channels=("channel", "nunique"),
        covered_channels=("has_valid_window", "sum"),
        detected_channels=("detected", "sum"),
    ).reset_index()
    events["detected_everywhere"] = events["detected_channels"].eq(events["annotated_channels"])
    events["detected_anywhere"] = events["detected_channels"].gt(0)
    events["covered_anywhere"] = events["covered_channels"].gt(0)
    comparison_keys = ["model", "budget", "category", "event_id"]
    fixed = events[events["policy"].eq("fixed")].set_index(comparison_keys)["detected_anywhere"]
    events = events.join(fixed.rename("fixed_detected_anywhere"), on=comparison_keys)
    if events["fixed_detected_anywhere"].isna().any():
        raise ValueError("Each event requires its matching fixed-threshold verdict")
    events["gained_vs_fixed"] = events["detected_anywhere"] & ~events["fixed_detected_anywhere"]
    events["lost_vs_fixed"] = ~events["detected_anywhere"] & events["fixed_detected_anywhere"]

    totals = scores.groupby(OPERATING_POINT).agg(
        channels=("channel", "nunique"),
        valid_windows=("valid_windows", "sum"),
        normal_windows=("normal_windows", "sum"),
        false_positive_windows=("false_positive_windows", "sum"),
        false_alert_episodes=("false_alert_episodes", "sum"),
    )
    totals["window_fpr"] = totals["false_positive_windows"] / totals["normal_windows"]
    totals["valid_channel_days"] = totals["valid_windows"] * bins_minutes / (24 * 60)
    totals["false_episodes_per_channel_day"] = (
        totals["false_alert_episodes"] / totals["valid_channel_days"]
    )
    for label, prefix in [("Anomaly", "anomaly"), ("Rare Event", "rare")]:
        counts = events[events["category"].eq(label)].groupby(OPERATING_POINT).agg(**{
            f"{prefix}_events": ("event_id", "size"),
            f"{prefix}_covered_anywhere": ("covered_anywhere", "sum"),
            f"{prefix}_hit_anywhere": ("detected_anywhere", "sum"),
            f"{prefix}_hit_all_annotated_channels": ("detected_everywhere", "sum"),
            f"{prefix}_gained_vs_fixed": ("gained_vs_fixed", "sum"),
            f"{prefix}_lost_vs_fixed": ("lost_vs_fixed", "sum"),
        })
        totals = totals.join(counts)
        totals[f"{prefix}_hit_rate_anywhere"] = (
            totals[f"{prefix}_hit_anywhere"] / totals[f"{prefix}_events"]
        )
    return totals.reset_index(), events


def plot_group(summary, channels, output):
    data = summary[summary["budget"].eq(PRIMARY_BUDGET)]
    models = ["global_std", "logistic_regression", "random_forest", "mstf"]
    model_labels = ["Global standard deviation", "Logistic regression", "Random forest", "MSTF-AD"]
    policies = ["fixed", "rolling_quantile", "rolling_median_shift"]
    policy_labels = ["Fixed", "Rolling quantile", "Rolling median shift"]
    colors = ["#A34A30", "#296C8E", "#3C795D"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained", sharey=True)
    panels = [
        ("false_episodes_per_channel_day", "False episodes / valid channel-day", 1),
        ("anomaly_hit_rate_anywhere", "Unique anomalies detected (%)", 100),
        ("rare_hit_rate_anywhere", "Unique rare normal events alerted (%)", 100),
    ]
    row = np.arange(len(models))
    for i, (policy, label, color) in enumerate(zip(policies, policy_labels, colors)):
        values = data[data["policy"].eq(policy)].set_index("model").reindex(models)
        for ax, (column, title, scale) in zip(axes, panels):
            bars = ax.barh(row + (i - 1) * .22, values[column] * scale, height=.20,
                           color=color, label=label)
            ax.set_xlabel(title)
            ax.grid(axis="x", alpha=.20)
            ax.set_axisbelow(True)
            if scale == 100:
                ax.set_xlim(0, 100)
            else:
                ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=3)
                ax.set_xlim(0, max(1, data[column].max() * 1.2))
    axes[0].set_yticks(row, labels=model_labels)
    axes[0].invert_yaxis()
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    caption = ", ".join(channel.removeprefix("channel_") for channel in channels)
    fig.suptitle(f"ESA Mission 1 · channels {caption} · 0.1% calibration budget")
    fig.savefig(output / "group_policy_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs" / "esa_rolling")
    parser.add_argument("--channels", nargs="+", choices=CHANNELS, required=True)
    args = parser.parse_args()
    channels = sorted(set(args.channels))
    metrics, events = [], []
    protocol = None
    for channel in channels:
        directory = args.root / channel
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config["channel"] != channel:
            raise ValueError(f"Channel mismatch in {directory}")
        settings = {key: config[key] for key in PROTOCOL_KEYS}
        if protocol is not None and settings != protocol:
            raise ValueError(f"Compared runs must use the same evaluation protocol: {directory}")
        protocol = settings
        scores = pd.read_csv(directory / "policy_metrics.csv")
        if scores.duplicated(OPERATING_POINT).any():
            raise ValueError(f"Repeated operating point in {directory}")
        metrics.append(scores.assign(channel=channel))
        events.append(pd.read_csv(directory / "event_predictions.csv").assign(channel=channel))

    scores = pd.concat(metrics, ignore_index=True)
    if not scores.groupby(OPERATING_POINT)["channel"].nunique().eq(len(channels)).all():
        raise ValueError("Operating points must cover the same channels")
    scores.to_csv(args.root / "cross_channel_metrics.csv", index=False)
    matched = pd.concat(events, ignore_index=True)
    group, unique = summarize_group(scores, matched, protocol["bins_minutes"])
    unique.to_csv(args.root / "unique_events.csv", index=False)
    unique[unique["annotated_channels"].ge(2)].to_csv(args.root / "shared_events.csv", index=False)
    group.to_csv(args.root / "group_policy_metrics.csv", index=False)
    plot_group(group, channels, args.root)
    (args.root / "group_config.json").write_text(json.dumps(
        {"channels": channels, "protocol": protocol, "unique_event_rule": "any annotated channel"},
        indent=2,
    ), encoding="utf-8")
    print(group[group["budget"].eq(PRIMARY_BUDGET)][[
        "model", "policy", "anomaly_hit_anywhere", "anomaly_events", "rare_hit_anywhere",
        "rare_events", "false_episodes_per_channel_day",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
