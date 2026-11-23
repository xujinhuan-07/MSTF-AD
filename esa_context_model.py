"""Absolute-evidence MSTF with an additional, capacity-matched context path."""

import numpy as np
import torch
from torch import nn

from mstf import MSTF


class ContextTransform:
    """Fitting-only robust location/scale with explicit missing indicators."""
    def fit(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or not len(values) or np.isinf(values).any():
            raise ValueError("Context fitting requires a nonempty finite-or-missing matrix")
        self.center = np.zeros(values.shape[1], dtype=np.float64)
        self.scale = np.ones(values.shape[1], dtype=np.float64)
        for column in range(values.shape[1]):
            observed = values[np.isfinite(values[:, column]), column]
            if len(observed):
                self.center[column] = np.median(observed)
                scale = np.quantile(observed, .9) - np.quantile(observed, .1)
                self.scale[column] = scale if scale > 1e-12 else (float(observed.std()) or 1.)
        return self

    def transform(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.center) or np.isinf(values).any():
            raise ValueError("Unexpected context schema or infinite values")
        missing = ~np.isfinite(values)
        scaled = np.where(missing, 0., np.clip((values-self.center)/self.scale, -20., 20.))
        return np.concatenate([scaled, missing.astype(float)], axis=1).astype(np.float32)


def context_mask(values, columns, feature_groups, enabled):
    """Remove both values and missing patterns of disabled information groups."""
    if values.ndim != 2 or values.shape[1] != 2*len(columns):
        raise ValueError("Context values and missing flags must share the registered schema")
    flattened = [name for names in feature_groups.values() for name in names]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(columns):
        raise ValueError("Information groups must partition context columns")
    if not set(enabled).issubset(feature_groups):
        raise ValueError("Unknown context group")
    active = {name for group in enabled for name in feature_groups[group]}
    mask = np.asarray([name in active for name in columns], dtype=bool)
    return np.where(np.tile(mask, 2)[None, :], values, 0).astype(np.float32)


class ContextMSTF(nn.Module):
    """Keep raw temporal/statistical evidence; learn an additive context adjustment.

    The raw path is supervised as well. Keeping an information path does not
    guarantee preservation of event detections: that is evaluated explicitly.
    All ablation modes use this exact architecture and parameter count.
    """
    def __init__(self, context_features):
        super().__init__()
        self.raw = MSTF(7, "mstf")
        self.context = nn.Sequential(nn.Linear(context_features, 32), nn.LayerNorm(32), nn.GELU(),
                                     nn.Linear(32, 32), nn.GELU())
        self.adjust = nn.Sequential(nn.Linear(80, 48), nn.GELU(), nn.Dropout(.2), nn.Linear(48, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, sequence, statistics, context, return_raw=False):
        temporal, statistical = self.raw.temporal(sequence), self.raw.statistics(statistics)
        gate = self.raw.gate(torch.cat([temporal, statistical], dim=1))
        evidence = gate*temporal + (1-gate)*statistical
        raw_score = self.raw.classifier(evidence).squeeze(1)
        adjustment = self.adjust(torch.cat([evidence, self.context(context)], dim=1)).squeeze(1)
        score = raw_score + .5*adjustment
        return (score, raw_score) if return_raw else score
