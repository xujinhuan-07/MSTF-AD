"""Compare fixed and causal rolling thresholds on frozen ESA Mission 1 scores."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from esa_experiment import (BUDGETS, CADENCE, add_channel_arguments, event_evaluation,
                            score_channel, threshold_for_nominal_budget)
from opssat import ROOT


HISTORY = pd.Timedelta(days=30)
LAG = pd.Timedelta(days=1)
MIN_HISTORY = pd.Timedelta(days=14) // CADENCE
PRIMARY_BUDGET = .001


def daily_thresholds(history, test_index, calibration_nominal, budget):
    """Use only scores in [day-31d, day-1d), without historical labels."""
    fixed = threshold_for_nominal_budget(calibration_nominal, budget)
    reference_median = np.median(calibration_nominal)
    days = test_index.normalize().unique()
    left = history.index.searchsorted(days - LAG - HISTORY)
    right = history.index.searchsorted(days - LAG)
    quantile = np.full(len(days), fixed, dtype=float)
    median_shift = quantile.copy()
    counts = right - left
    scores = history.to_numpy()
    for i in np.flatnonzero(counts >= MIN_HISTORY):
        past = scores[left[i]:right[i]]
        quantile[i] = threshold_for_nominal_budget(past, budget)
        median_shift[i] = fixed + np.median(past) - reference_median
    return pd.DataFrame({
        "fixed": fixed, "rolling_quantile": quantile, "rolling_median_shift": median_shift,
        "history_windows": counts, "uses_fixed_fallback": counts < MIN_HISTORY,
    }, index=days.rename("day"))


def compare_policies(scores, calibration, test, events):
    records, event_rows, thresholds, monthly = [], [], [], []
    ordinary = (~test["anomaly"] & ~test["rare"]).to_numpy()
    nominal_cal = ~calibration["anomaly"].to_numpy()
    history_index = calibration.index.append(test.index)
    if not history_index.is_monotonic_increasing or history_index.has_duplicates:
        raise ValueError("Calibration and test scores must be in unique chronological order")
    for model, (cal_scores, test_scores) in scores.items():
        history = pd.Series(np.concatenate([cal_scores, test_scores]), index=history_index)
        if not np.isfinite(history).all():
            raise ValueError(f"Non-finite scores for {model}")
        for budget in BUDGETS:
            daily = daily_thresholds(history, test.index, cal_scores[nominal_cal], budget)
            thresholds.append(daily.assign(model=model, budget=budget))
            expanded = daily.loc[test.index.normalize()]
            for policy in ["fixed", "rolling_quantile", "rolling_median_shift"]:
                alerts = test_scores > expanded[policy].to_numpy()
                result, matched = event_evaluation(test, alerts, events)
                tags = {"model": model, "budget": budget, "policy": policy}
                records.append({**tags, **result})
                event_rows.append(matched.assign(**tags))
                if budget == PRIMARY_BUDGET:
                    windows = pd.Series(alerts[ordinary], index=test.index[ordinary])
                    by_month = windows.resample("MS").agg(ordinary_windows="size",
                                                          ordinary_fpr="mean")
                    monthly.append(by_month.assign(**tags))
    return (pd.DataFrame(records), pd.concat(event_rows), pd.concat(thresholds),
            pd.concat(monthly))


def pair_event_outcomes(events):
    keys = ["model", "budget", "event_id", "category"]
    wide = events.pivot(index=keys, columns="policy", values="detected")
    paired = []
    for policy in ["rolling_quantile", "rolling_median_shift"]:
        compared = wide[["fixed", policy]].rename(columns={policy: "adaptive"})
        compared["transition"] = np.select(
            [compared["fixed"] & ~compared["adaptive"], ~compared["fixed"] & compared["adaptive"],
             compared["fixed"] & compared["adaptive"]],
            ["lost", "gained", "retained"], default="neither",
        )
        paired.append(compared.assign(policy=policy).reset_index())
    return pd.concat(paired, ignore_index=True)


def plot_comparison(metrics, monthly, channel, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    policies = ["fixed", "rolling_quantile", "rolling_median_shift"]
    colors = ["#A34A30", "#296C8E", "#3C795D"]
    markers = {"global_std": "o", "logistic_regression": "v",
               "random_forest": "s", "mstf": "D"}
    primary = metrics[metrics["budget"].eq(PRIMARY_BUDGET)]
    for policy, color in zip(policies, colors):
        points = primary[primary["policy"].eq(policy)].set_index("model")
        name = policy.replace("_", " ")
        for model, row in points.iterrows():
            axes[0].scatter(row["false_episodes_per_valid_day"], 100 * row["anomaly_hit_rate"],
                            color=color, marker=markers[model], s=45, alpha=.88)
        months = monthly[(monthly["model"] == "mstf") & (monthly["policy"] == policy)]
        months = months[months["ordinary_windows"].ge(288)]
        axes[1].plot(months.index, 100 * months["ordinary_fpr"], color=color,
                     linewidth=1.15, label=name)
    axes[0].set(xlabel="False alert episodes per valid day", ylabel="Anomaly events detected (%)")
    axes[1].set(xlabel="Test month", ylabel="MSTF ordinary-window FPR (%)")
    for ax in axes:
        ax.grid(alpha=.2)
    axes[0].legend(handles=[
        Line2D([], [], color="#454C52", marker=marker, linestyle="none",
               label=model.replace("_", " "))
        for model, marker in markers.items()
    ], loc="lower right", frameon=False)
    axes[1].legend(frameon=False)
    fig.suptitle(f"ESA Mission 1 · {channel.replace('_', ' ')} · 0.1% threshold budget")
    fig.savefig(output / "rolling_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_channel_arguments(parser)
    args = parser.parse_args()
    output = args.out or ROOT / "outputs" / "esa_rolling" / args.channel
    scores, calibration, test, events, config = score_channel(
        args.data, args.channel, args.seed, args.device
    )
    metrics, matched, thresholds, monthly = compare_policies(scores, calibration, test, events)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "policy_metrics.csv", index=False)
    matched.to_csv(output / "event_predictions.csv", index=False)
    pair_event_outcomes(matched).to_csv(output / "event_transitions.csv", index=False)
    thresholds.to_csv(output / "daily_thresholds.csv")
    monthly.rename_axis("month").to_csv(output / "monthly_false_positive_rate.csv")
    plot_comparison(metrics, monthly, args.channel, output)
    (output / "config.json").write_text(json.dumps(dict(
        config, threshold_history_days=HISTORY.days, history_lag_days=LAG.days,
        min_history_windows=int(MIN_HISTORY), primary_budget=PRIMARY_BUDGET,
        budgets=BUDGETS, daily_update_timezone="UTC", threshold_history_labels=False,
    ), indent=2), encoding="utf-8")
    print(metrics.loc[metrics["budget"].eq(PRIMARY_BUDGET), [
        "model", "policy", "window_fpr", "anomaly_hit", "rare_hit",
        "false_episodes_per_valid_day",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
