"""Inspect the published telemetry and create tables and plots."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from opssat import DATA, FEATURES, FILES, ROOT, SOURCE, download, load_opssat


def inspect_data(features, raw):
    groups = raw.groupby("segment")
    spans = groups["timestamp"].agg(start="min", end="max")
    spans["duration_seconds"] = (spans["end"] - spans["start"]).dt.total_seconds()
    spans["samples"] = groups.size()
    spans["nonfinite_values"] = (~np.isfinite(raw["value"])).groupby(raw["segment"]).sum()
    spans["max_step_seconds"] = groups["timestamp"].diff().dt.total_seconds().groupby(
        raw["segment"]
    ).max()
    spans = features[["train", "anomaly", "channel", "sampling"]].join(spans)
    spans["split"] = spans["train"].map({1: "train", 0: "test"})
    counts = (spans.groupby(["channel", "split", "anomaly"]).size()
              .unstack(fill_value=0).rename(columns={0: "nominal", 1: "anomalous"}))

    # Check whether any test record reuses a training timestamp on the same channel.
    keys = ["channel", "timestamp"]
    timestamps = raw[raw["train"].eq(1)][keys].drop_duplicates()
    shared = raw[raw["train"].eq(0)].merge(timestamps, on=keys, how="inner")
    intervals = spans.reset_index()[["segment", "train", "channel", "start", "end"]]
    candidates = intervals[intervals["train"].eq(0)].merge(
        intervals[intervals["train"].eq(1)], on="channel", suffixes=("_test", "_train")
    )
    overlaps = candidates[
        (candidates["start_test"] <= candidates["end_train"])
        & (candidates["end_test"] >= candidates["start_train"])
    ]
    nonfinite_features = (~np.isfinite(features[FEATURES])).sum()
    summary = {
        "source": SOURCE,
        "verified_md5": FILES,
        "columns": {
            "dataset.csv": ["segment"] + features.columns.tolist(),
            "segments.csv": raw.columns.tolist(),
        },
        "segment_count": len(features),
        "point_count": len(raw),
        "channel_count": int(features["channel"].nunique()),
        "splits": counts.groupby(level="split").sum().to_dict(orient="index"),
        "length_quantiles": spans["samples"].quantile([0, .25, .5, .75, 1]).to_dict(),
        "duration_seconds_quantiles": spans["duration_seconds"].quantile(
            [0, .25, .5, .75, 1]
        ).to_dict(),
        "sampling_value_counts": features["sampling"].value_counts().sort_index().to_dict(),
        "nonfinite_signal_values": int(spans["nonfinite_values"].sum()),
        "zero_signal_values": int(raw["value"].eq(0).sum()),
        "nonfinite_features": {k: int(v) for k, v in nonfinite_features.items() if v},
        "duplicate_timestamps_within_segment": int(raw.duplicated(["segment", "timestamp"]).sum()),
        "shared_channel_timestamp_test_rows": len(shared),
        "shared_channel_timestamp_test_segments": int(shared["segment"].nunique()),
        "overlapping_same_channel_test_segments": int(overlaps["segment_test"].nunique()),
        "raw_text_label_by_anomaly": raw.groupby(["label", "anomaly"]).size().unstack(
            fill_value=0
        ).to_dict(orient="index"),
    }
    return summary, counts, spans


def plot_distributions(counts, spans, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    palette = ["#22648E", "#CB583A"]
    counts.groupby(level="split").sum().reindex(["train", "test"]).plot.bar(
        ax=axes[0], color=palette, rot=0, ylabel="Segments", xlabel="", title="Official split"
    )
    counts.groupby(level="channel").sum().plot.barh(
        ax=axes[1], color=palette, stacked=True, xlabel="Segments", ylabel="",
        title="Channel composition", legend=False
    )
    for label, name, color in zip([0, 1], ["Nominal", "Anomalous"], palette):
        axes[2].hist(
            spans.loc[spans["anomaly"].eq(label), "samples"], bins=30,
            range=(0, spans["samples"].max()), alpha=.65, color=color, label=name
        )
    axes[2].set(title="Segment length", xlabel="Telemetry points", ylabel="Segments")
    axes[2].legend()
    fig.savefig(output / "distributions.png", dpi=165)
    plt.close(fig)


def plot_examples(spans, raw, output):
    train = spans[spans["train"].eq(1)]
    counts = train.groupby(["channel", "anomaly"]).size().unstack(fill_value=0)
    channel = counts.min(axis=1).idxmax()
    examples = train[train["channel"].eq(channel)]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), layout="constrained")
    for label, ax, color in zip([0, 1], axes, ["#22648E", "#CB583A"]):
        candidates = examples[examples["anomaly"].eq(label)]
        segment = (candidates["samples"] - candidates["samples"].median()).abs().idxmin()
        points = raw[raw["segment"].eq(segment)]
        elapsed = (points["timestamp"] - points["timestamp"].iloc[0]).dt.total_seconds()
        # Plot measured points only so a line does not fill gaps visually.
        ax.scatter(elapsed, points["value"], s=9, color=color)
        name = "Nominal" if label == 0 else "Anomalous"
        ax.set(title=f"{name} | {channel} | segment {segment}", ylabel="Telemetry value",
               xlabel="Elapsed seconds")
        ax.grid(alpha=.2)
    fig.savefig(output / "waveforms.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "audit")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(args.data)
    features, raw = load_opssat(args.data)
    summary, counts, spans = inspect_data(features, raw)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "summary.json").write_text(payload + "\n", encoding="utf-8")
    counts.to_csv(args.out / "channel_counts.csv")
    spans.to_csv(args.out / "segments_audit.csv")
    plot_distributions(counts, spans, args.out)
    plot_examples(spans, raw, args.out)
    print(payload)


if __name__ == "__main__":
    main()
