"""Fit-period channel relationships, without labels or replay-based selection."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from esa_context_data import CHANNELS, OUTPUT
from opssat import ROOT


def main():
    out = ROOT / "outputs/esa_context"
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    source = OUTPUT / "observations.parquet"
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["grid_sha256"]:
        raise ValueError("Observation grid changed")
    frame = pd.read_parquet(source, columns=list(CHANNELS)).loc[:"2004-12-31"]
    # Explicit NaN slots keep differences from crossing communication gaps.
    changes = frame.diff()
    winsorized = frame.clip(frame.quantile(.01), frame.quantile(.99), axis=1)
    limited_changes = changes.clip(changes.quantile(.01), changes.quantile(.99), axis=1)
    pairs = {"raw_level": frame.corr(), "raw_change": changes.corr(),
             "winsorized_level": winsorized.corr(), "winsorized_change": limited_changes.corr()}
    for name, values in pairs.items():
        values.to_csv(out / f"training_correlation_{name}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, name, title in zip(axes, ("winsorized_level", "winsorized_change"),
                               ("Observed levels", "Adjacent 5-minute changes")):
        values = pairs[name]
        plot = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(6), [str(i) for i in range(41, 47)])
        ax.set_yticks(range(6), [str(i) for i in range(41, 47)])
        ax.set_title(title)
        for row in range(6):
            for column in range(6):
                value = values.iloc[row, column]
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > .65 else "#182b38")
    fig.colorbar(plot, ax=axes, shrink=.8, label="Pearson correlation")
    fig.suptitle("Training observations through 2004 | fit-period 1st/99th percentile clipping\nLabels not used; relationships are descriptive, not causal", fontsize=10)
    fig.savefig(out / "training_channel_relationships.png", dpi=180); plt.close(fig)
    (out / "correlation_audit.json").write_text(json.dumps(dict(
        source_sha256=manifest["grid_sha256"], first=str(frame.index.min()), last=str(frame.index.max()),
        grid_rows=len(frame), ordinary_labels_used=False, fitting_period_only=True,
        note="Raw and fit-period winsorized diagnostics both retained. No channels, features or trial parameters selected from correlations.",
        script_sha256=hashlib.sha256((ROOT / "esa_context_diagnostics.py").read_bytes()).hexdigest()), indent=2), encoding="utf-8")
    print(pairs["winsorized_level"].round(3).to_string())


if __name__ == "__main__":
    main()
