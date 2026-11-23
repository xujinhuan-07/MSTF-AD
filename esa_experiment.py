"""Causal single-channel window and event evaluation for ESA Mission 1."""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from esa_audit import (CALIBRATION_START, CHANNEL_MEMBERS, ESA_DATA, TEST_START,
                       load_events, verify_channel)
from mstf import MSTF
from opssat import ROOT


CHANNEL = "channel_41"
CADENCE = pd.Timedelta(minutes=5)
LOOKBACK = 12
BUDGETS = (.001, .005, .01)
FEATURES = ["last", "span", "change", "range_1h", "change_1h", "count", "coverage"]


def load_channel(data, channel=CHANNEL):
    path = data / f"{channel}.zip"
    verify_channel(path, channel)
    # This is the checksum-verified pickle published inside the original archive.
    points = pd.read_pickle(path)
    value = points[channel]
    value.index = pd.to_datetime(value.index, utc=True)
    return value if value.index.is_monotonic_increasing else value.sort_index()


def positions(index, interval):
    """Indices of bins whose (end - cadence, end] interval overlaps the annotation."""
    start = index.searchsorted(interval.StartTime, side="left")
    end = index.searchsorted(interval.EndTime + CADENCE, side="left")
    return slice(start, end)


def window_features(values, events):
    bins = values.resample(CADENCE, closed="right", label="right").agg(
        ["first", "last", "min", "max", "count"]
    )
    index = bins.index
    invalid = np.zeros(len(bins), dtype=bool)
    anomaly = np.zeros(len(bins), dtype=bool)
    rare = np.zeros(len(bins), dtype=bool)
    for event in events.itertuples(index=False):
        selected = positions(index, event)
        if event.Category == "Anomaly":
            anomaly[selected] = True
        elif event.Category == "Rare Event":
            rare[selected] = True
        else:
            invalid[selected] = True

    valid = bins["count"].gt(0) & ~invalid
    count = valid.rolling(LOOKBACK, min_periods=LOOKBACK).sum()
    allowed = valid & count.ge(LOOKBACK // 2)
    allowed &= pd.Series(invalid, index=index).rolling(LOOKBACK).max().eq(0)
    # A partition has its own history. The first hour after a boundary is warm-up.
    rolling_min = bins["min"].rolling(LOOKBACK, min_periods=LOOKBACK // 2).min()
    rolling_max = bins["max"].rolling(LOOKBACK, min_periods=LOOKBACK // 2).max()
    frame = pd.DataFrame({
        "last": bins["last"],
        "span": bins["max"] - bins["min"],
        "change": bins["last"] - bins["first"],
        "range_1h": rolling_max - rolling_min,
        "change_1h": bins["last"] - bins["last"].ffill(limit=LOOKBACK // 2).shift(LOOKBACK - 1),
        "count": np.log1p(bins["count"]),
        "coverage": count / LOOKBACK,
        "min": bins["min"],
        "max": bins["max"],
        "anomaly": anomaly,
        "rare": rare,
    }, index=index)
    return frame.loc[allowed].copy(), bins


def fit_examples(frames, events, seed):
    rng = np.random.default_rng(seed)
    normal = frames[~frames["anomaly"] & ~frames["rare"]]
    sample = [normal.sample(n=min(len(normal), 16000), random_state=seed)]
    for category in ["Anomaly", "Rare Event"]:
        for _, intervals in events[events["Category"].eq(category)].groupby("ID"):
            rows = np.zeros(len(frames), dtype=bool)
            for event in intervals.itertuples(index=False):
                rows[positions(frames.index, event)] = True
            rows &= frames["anomaly"].to_numpy() == (category == "Anomaly")
            candidates = np.flatnonzero(rows)
            if candidates.size:
                chosen = rng.choice(candidates, size=min(32, candidates.size), replace=False)
                sample.append(frames.iloc[chosen])
    return pd.concat(sample).loc[lambda selected: ~selected.index.duplicated()].sort_index()


def calculate_scores(fit, calibration, test, events, seed):
    training = fit_examples(fit, events, seed)
    feature_fill = training[FEATURES].median()
    nominal = training.loc[~training["anomaly"], "last"]
    center, scale = nominal.mean(), nominal.std()
    if scale <= 0:
        raise ValueError("Nominal telemetry has zero variation")
    scores = {"global_std": [
        np.maximum(abs(frame["max"].to_numpy() - center),
                   abs(frame["min"].to_numpy() - center)) / scale
        for frame in [calibration, test]
    ]}
    classifiers = {
        "logistic_regression": make_pipeline(
            RobustScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=80, min_samples_leaf=4, n_jobs=3, random_state=seed,
            class_weight="balanced_subsample",
        ),
    }
    train_features = training[FEATURES].fillna(feature_fill)
    for name, model in classifiers.items():
        model.fit(train_features, training["anomaly"])
        scores[name] = [model.predict_proba(frame[FEATURES].fillna(feature_fill))[:, 1]
                        for frame in [calibration, test]]
    return scores, training


def window_tensors(frame, bins, scaling, statistics):
    positions = bins.index.get_indexer(frame.index)
    if (positions < LOOKBACK - 1).any():
        raise ValueError("Cannot encode a window without its complete time range")
    windows = positions[:, None] - np.arange(LOOKBACK - 1, -1, -1)
    last, low, high = (bins[column].to_numpy()[windows] for column in ["last", "min", "max"])
    valid = np.isfinite(last)
    center, scale = scaling
    oldest = last[np.arange(len(last)), valid.argmax(axis=1), None]
    peaks = np.where(abs(high - last) > abs(low - last), high - last, low - last)
    values = np.stack([last - center, last - oldest, peaks], axis=1) / scale
    values = np.where(valid[:, None, :], values, 0)
    signal = np.concatenate([np.sign(values) * np.log1p(abs(values)), valid[:, None]], axis=1)
    stat = statistics.transform(frame[FEATURES].fillna(0))
    return torch.from_numpy(signal.astype(np.float32)), torch.from_numpy(stat.astype(np.float32))


def fusion_scores(training, calibration, test, bins, seed, device):
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    nominal = training.loc[~training["anomaly"], "last"]
    scaling = (nominal.median(), nominal.quantile(.75) - nominal.quantile(.25))
    if scaling[1] <= 0:
        scaling = (scaling[0], nominal.std())
    statistics = QuantileTransformer(n_quantiles=min(256, len(training)),
                                     output_distribution="normal", random_state=seed)
    statistics.fit(training[FEATURES].fillna(0))
    x, stat = window_tensors(training, bins[0], scaling, statistics)
    labels = training["anomaly"].to_numpy()
    target = torch.from_numpy(labels.astype(np.float32))
    batches = DataLoader(TensorDataset(x, stat, target), batch_size=256, shuffle=True)
    model = MSTF(len(FEATURES), "mstf").to(device)
    weight = min(20.0, (len(labels) - labels.sum()) / labels.sum())
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([weight], device=device, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    for _ in range(12):
        model.train()
        for sequence, features, y in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(sequence.to(device), features.to(device))
            criterion(logits, y.to(device)).backward()
            optimizer.step()
    model.eval()
    scores = []
    with torch.no_grad():
        for frame, partition in [(calibration, bins[1]), (test, bins[2])]:
            chunks = []
            for start in range(0, len(frame), 4096):
                sequence, features = window_tensors(frame.iloc[start:start + 4096], partition,
                                                    scaling, statistics)
                output = model(sequence.to(device), features.to(device))
                chunks.append(output.cpu().numpy())
            scores.append(np.concatenate(chunks))
    return scores


def threshold_for_nominal_budget(scores, budget):
    # Strict > conservatively handles score ties.
    order = len(scores) - 1 - int(np.floor(len(scores) * budget))
    return float(np.partition(scores, order)[order])


def event_evaluation(frame, alerts, events):
    matched = []
    all_alert_times = frame.index[alerts]
    for event_id, intervals in events.groupby("ID"):
        if intervals["Category"].iloc[0] not in {"Anomaly", "Rare Event"}:
            continue
        delays = []
        opportunity = False
        for event in intervals.itertuples(index=False):
            opportunity |= len(frame.index[positions(frame.index, event)]) > 0
            times = all_alert_times[positions(all_alert_times, event)]
            if len(times):
                delays.append((times[0] - event.StartTime).total_seconds() / 60)
        matched.append({
            "event_id": event_id, "category": intervals["Category"].iloc[0],
            "has_valid_window": opportunity, "detected": bool(delays),
            "delay_minutes": min(delays) if delays else np.nan,
        })
    event_table = pd.DataFrame(matched)
    # Collapse consecutive alert bins into issues. Gaps in valid time end an issue.
    alert_bins = frame[alerts]
    gaps = alert_bins.index.to_series().diff().ne(CADENCE)
    episode = gaps.cumsum().to_numpy()
    true_episodes = alert_bins["anomaly"].groupby(episode).any()
    fp = int((~true_episodes).sum())
    normal = ~frame["anomaly"].to_numpy()
    result = {
        "valid_windows": len(frame),
        "normal_windows": int(normal.sum()),
        "false_positive_windows": int((alerts & normal).sum()),
        "window_fpr": float(alerts[normal].mean()),
        "alert_episodes": len(true_episodes),
        "false_alert_episodes": fp,
        "false_episodes_per_valid_day": fp / (len(frame) * CADENCE / pd.Timedelta(days=1)),
    }
    for category, prefix in [("Anomaly", "anomaly"), ("Rare Event", "rare")]:
        rows = event_table[event_table["category"].eq(category)]
        result[f"{prefix}_events"] = len(rows)
        result[f"{prefix}_with_valid_window"] = int(rows["has_valid_window"].sum())
        result[f"{prefix}_hit"] = int(rows["detected"].sum())
        result[f"{prefix}_hit_rate"] = float(rows["detected"].mean())
    result["anomaly_delay_median_minutes"] = event_table.loc[
        event_table["category"].eq("Anomaly"), "delay_minutes"
    ].median()
    return result, event_table


def plot_results(metrics, output, channel):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for name, records in metrics.groupby("model"):
        label = name.replace("_", " ")
        records = records.sort_values("false_episodes_per_valid_day")
        for ax, field, ylabel in zip(
            axes, ["anomaly_hit_rate", "rare_hit_rate"],
            ["Anomaly events detected (%)", "Rare nominal events alerted (%)"],
        ):
            ax.plot(records["false_episodes_per_valid_day"], 100 * records[field], "o-",
                    label=label)
            ax.set(xlabel="False alert episodes per valid day", ylabel=ylabel)
            ax.grid(alpha=.2)
    axes[1].legend(frameon=False)
    fig.suptitle(f"ESA Mission 1 · {channel.replace('_', ' ')} · chronological test")
    fig.savefig(output / "event_operating_points.png", dpi=170)
    plt.close(fig)


def score_drift(name, calibration, test, calibration_scores, test_scores):
    nominal = ~calibration["anomaly"].to_numpy()
    threshold = threshold_for_nominal_budget(calibration_scores[nominal], .001)
    diagnostics = []
    for period, frame, scores in [
        ("calibration", calibration, calibration_scores), ("test", test, test_scores),
    ]:
        clean = (~frame["anomaly"] & ~frame["rare"]).to_numpy()
        values = pd.Series(scores[clean], index=frame.index[clean])
        for year, block in values.groupby(values.index.year):
            diagnostics.append({
                "model": name, "period": period, "year": year, "ordinary_windows": len(block),
                "p50_score": block.median(), "p95_score": block.quantile(.95),
                "p99_score": block.quantile(.99), "threshold": threshold,
                "ordinary_fpr": float(block.gt(threshold).mean()),
            })
    return diagnostics


def score_channel(data, channel, seed, device):
    events = load_events(data)
    events = events[events["Channel"].eq(channel)]
    raw = load_channel(data, channel)
    print(f"Verified {channel}: {len(raw):,} telemetry points", flush=True)
    fit, fit_bins = window_features(raw[raw.index < CALIBRATION_START], events)
    calibration, calibration_bins = window_features(
        raw[(raw.index >= CALIBRATION_START) & (raw.index < TEST_START)], events
    )
    test, test_bins = window_features(raw[raw.index >= TEST_START], events)
    # Ceil-to-bin timestamp on the final raw reading must stay in its own partition.
    fit = fit[fit.index < CALIBRATION_START]
    calibration = calibration[calibration.index < TEST_START]
    test_events = events[events["EndTime"].ge(TEST_START)]
    print(f"Valid windows: fit={len(fit):,}, calibration={len(calibration):,}, "
          f"test={len(test):,}", flush=True)
    scores, training = calculate_scores(fit, calibration, test, events, seed)
    print("Classical scores complete. Training MSTF-AD.", flush=True)
    scores["mstf"] = fusion_scores(training, calibration, test,
                                   (fit_bins, calibration_bins, test_bins), seed, device)
    config = {
        "channel": channel, "raw_points": len(raw), "bins_minutes": 5,
        "lookback_bins": LOOKBACK, "fit_windows": len(fit), "training_examples": len(training),
        "positive_training_examples": int(training["anomaly"].sum()),
        "calibration_windows": len(calibration), "test_windows": len(test),
        "seed": seed, "device": device,
    }
    return scores, calibration, test, test_events, config


def add_channel_arguments(parser):
    parser.add_argument("--data", type=Path, default=ESA_DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--channel", choices=CHANNEL_MEMBERS, default=CHANNEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_channel_arguments(parser)
    args = parser.parse_args()
    if args.out is None:
        folder = "esa" if args.channel == CHANNEL else f"esa_{args.channel}"
        args.out = ROOT / "outputs" / folder
    scores, calibration, test, test_events, config = score_channel(
        args.data, args.channel, args.seed, args.device
    )
    records, event_rows, drift = [], [], []
    for name, (calibration_scores, test_scores) in scores.items():
        negatives = calibration_scores[~calibration["anomaly"].to_numpy()]
        drift.extend(score_drift(name, calibration, test, calibration_scores, test_scores))
        for budget in BUDGETS:
            threshold = threshold_for_nominal_budget(negatives, budget)
            result, matched = event_evaluation(test, test_scores > threshold, test_events)
            records.append({
                "model": name, "budget": budget, "threshold": threshold,
                "calibration_fpr": float((negatives > threshold).mean()), **result,
            })
            event_rows.append(matched.assign(model=name, budget=budget))
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(records)
    metrics.to_csv(args.out / "event_metrics.csv", index=False)
    pd.concat(event_rows).to_csv(args.out / "event_predictions.csv", index=False)
    pd.DataFrame(drift).to_csv(args.out / "nominal_score_drift.csv", index=False)
    plot_results(metrics, args.out, args.channel)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(metrics[["model", "budget", "window_fpr", "anomaly_hit_rate",
                   "rare_hit_rate", "false_episodes_per_valid_day"]].to_string(index=False))


if __name__ == "__main__":
    main()
