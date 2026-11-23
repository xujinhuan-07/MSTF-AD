"""Gap-aware fixed-length representations for complete telemetry segments."""

import numpy as np


def channel_scales(raw, fit_ids):
    """Estimate per-channel location and scale from fitting points only."""
    fit_points = raw[raw["segment"].isin(fit_ids)]
    scales = {}
    for channel, group in fit_points.groupby("channel"):
        values = group["value"].to_numpy()
        values = values[np.isfinite(values)]
        q1, median, q3 = np.quantile(values, [.25, .5, .75])
        scale = q3 - q1
        if scale == 0:
            scale = values.std() or 1.0
        scales[channel] = (median, scale)
    return scales


def resample(times, values, cadence, length, center, scale, gap_factor=3):
    """Encode amplitude, local shape, original peaks, and a validity mask."""
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    output = np.zeros((4, length), dtype=np.float32)
    observed = np.isfinite(values)
    if not observed.any():
        return output
    grid = np.linspace(times[0], times[-1], length)
    values, times = values[observed], times[observed]
    local_center = np.median(values)
    levels = np.interp(grid, times, values)

    # A grid location is covered by a nearby pair or by a measured point.
    right = np.searchsorted(times, grid).clip(0, times.size - 1)
    left = (right - 1).clip(0)
    exact = np.isclose(grid, times[right], atol=1e-7, rtol=0)
    between = (grid >= times[0]) & (grid <= times[-1])
    supported = exact | (between & ((times[right] - times[left]) <= gap_factor * cadence))
    covered = supported.copy()

    # Keep the largest measured deviation in each bin, including spikes narrower
    # than one grid step. An empty valid bin inherits the interpolated shape.
    delta = grid[-1] - grid[0]
    bins = (np.rint((times - grid[0]) * (length - 1) / delta).astype(int)
            if delta > 0 else np.zeros(len(times), dtype=int))
    deviation = values - local_center
    order = np.lexsort((-np.abs(deviation), bins))
    occupied, first = np.unique(bins[order], return_index=True)
    strongest = order[first]
    peak = levels - local_center
    peak[occupied] = deviation[strongest]
    covered[occupied] = True
    # Use the actual observed value where a bin straddles a long gap.
    near_gap = occupied[~supported[occupied]]
    levels[near_gap] = peak[near_gap] + local_center

    for index, signal in enumerate([levels - center, levels - local_center, peak]):
        scaled = signal[covered] / scale
        output[index, covered] = np.sign(scaled) * np.log1p(np.abs(scaled))
    output[3] = covered
    return output


def encode_sequences(features, raw, fit_ids, length, scales=None):
    if scales is None:
        scales = channel_scales(raw, fit_ids)
    encoded = {}
    for segment, group in raw[raw["segment"].isin(features.index)].groupby("segment"):
        row = features.loc[segment]
        if row["channel"] not in scales:
            raise ValueError(f"Missing fitting data for channel {row['channel']}")
        times = (group["timestamp"] - group["timestamp"].iloc[0]).dt.total_seconds()
        center, scale = scales[row["channel"]]
        encoded[segment] = resample(times, group["value"], row["sampling"], length,
                                    center, scale)
    return np.stack([encoded[segment] for segment in features.index])
