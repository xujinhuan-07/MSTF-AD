"""Label-free observed telemetry descriptors; zeros remain measured values."""

import numpy as np
import pandas as pd


QUALITY_FEATURES = ["zero_fraction", "zero_run_fraction", "flat_pair_fraction", "flat_run_fraction",
                    "gap_time_fraction", "log_max_gap_ratio", "max_step_over_spread", "mean_step_over_spread",
                    "normalized_slope", "head_tail_shift", "lag1_correlation", "robust_outlier_fraction",
                    "peak_asymmetry", "relative_variation"]


def longest_run(flags, connected):
    longest = current = 0
    for index, flag in enumerate(flags):
        current = (current + 1 if index and connected[index - 1] else 1) if flag else 0
        longest = max(longest, current)
    return longest


def describe_signal(times, values, cadence):
    times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if not len(values) or len(values) != len(times) or not np.isfinite(values).all():
        raise ValueError("Provide finite observed values with matching timestamps")
    if cadence <= 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Use a positive cadence and strictly increasing finite timestamps")
    n = len(values)
    delta = np.diff(times)
    duration = times[-1] - times[0] if n > 1 else 0.
    connected = delta <= 3 * cadence
    valid_steps = np.diff(values)[connected]
    spread = float(np.quantile(values,.9) - np.quantile(values,.1))
    if spread <= 0: spread = float(values.std()) or 1.
    median = float(np.median(values))
    zero = values == 0
    flat = np.r_[True, (np.diff(values) == 0) & connected]
    flat_longest = 1
    current = 1
    for flag in flat[1:]:
        current = current + 1 if flag else 1
        flat_longest = max(flat_longest,current)
    first, last = values[:-1][connected], values[1:][connected]
    correlation = (float(np.corrcoef(first,last)[0,1])
                   if len(first) > 2 and first.std() > 0 and last.std() > 0 else 0.)
    mad = float(np.median(np.abs(values - median)))
    robust_scale = 1.4826 * mad if mad > 0 else float(values.std())
    outliers = float((np.abs(values - median) > 4 * robust_scale).mean()) if robust_scale > 0 else 0.
    edge = max(1,int(np.ceil(.2*n)))
    slope = float(np.polyfit((times-times[0])/duration,(values-median)/spread,1)[0]) if duration > 0 else 0.
    row = [float(zero.mean()),longest_run(zero,connected)/n,
           float((np.diff(values)[connected] == 0).mean()) if connected.any() else 0.,flat_longest/n,
           float(np.maximum(delta[~connected]-cadence,0).sum()/duration) if duration > 0 else 0.,
           float(np.log1p(delta.max()/cadence)) if len(delta) else 0.,
           float(np.abs(valid_steps).max()/spread) if len(valid_steps) else 0.,
           float(np.abs(valid_steps).mean()/spread) if len(valid_steps) else 0.,slope,
           float((values[-edge:].mean()-values[:edge].mean())/spread),correlation,outliers,
           float((values.max()+values.min()-2*median)/spread),float(values.std()/(abs(median)+spread))]
    result = np.asarray(row,dtype=np.float64)
    if not np.isfinite(result).all(): raise ValueError("Non-finite quality descriptor")
    return result


def extract_quality(features, raw):
    rows, ids = [], []
    for segment,points in raw[raw.segment.isin(features.index)].groupby("segment",sort=True):
        times = (points.timestamp-points.timestamp.iloc[0]).dt.total_seconds().to_numpy()
        rows.append(describe_signal(times,points.value.to_numpy(),float(features.loc[segment,"sampling"])))
        ids.append(segment)
    return pd.DataFrame(rows,index=pd.Index(ids,name="segment"),columns=QUALITY_FEATURES).loc[features.index]
