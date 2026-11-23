"""Verified, label-free ESA observation grids and strictly causal context.

This module prepares data only. It does not fit a scaler or a model, fill gaps,
or inspect anomaly/rare labels. Current target-channel values and deviations
are deliberately absent from the conditional context output.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from opssat import ROOT


CHANNELS = tuple(f"channel_{number}" for number in range(41, 47))
CADENCE = pd.Timedelta(minutes=5)
WINDOWS = (("24h", 288), ("7d", 2016))
HISTORY_FIELDS = ("mean", "std", "slope_per_hour", "coverage", "valid",
                  "effective_scale", "scale_fallback")
CACHE_ROOT = ROOT / "outputs/esa_adaptation/replay"
OUTPUT = ROOT / "outputs/esa_context/data"
SOURCE_FILES = ("fitting_history.parquet", "calibration.parquet", "evaluation.parquet")
DEFAULT_CONTEXT = dict(min_coverage=.5, scale_floor=1e-8, fallback_scale=1.,
                       require_full_window=True, exclude_target_current=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_index(index, name):
    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC":
        raise ValueError(f"{name} must be a UTC DatetimeIndex")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError(f"{name} must be sorted without duplicate timestamps")
    if len(index) and not index.equals(index.floor(CADENCE)):
        raise ValueError(f"{name} must align to five-minute UTC endpoints")


def verify_cache(directory, expected_channel=None):
    """Verify every context input against its existing cache SHA manifest.

    Only the three observation parquets are read. Labels, model scores and
    event tables are neither loaded nor used to select observations here.
    """
    directory = Path(directory)
    manifest_path = directory / "scores_complete.json"
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected_channel is not None and metadata["channel"] != expected_channel:
        raise ValueError(f"Channel mismatch in {directory}")
    if metadata.get("development") is not False:
        raise ValueError("Context grid requires complete official-period replay caches")
    provenance = dict(channel=metadata["channel"], cache_manifest=str(manifest_path.resolve()),
                      cache_manifest_sha256=sha256(manifest_path), artifacts=[])
    expected = metadata["artifacts_sha256"]
    for filename in SOURCE_FILES:
        if filename not in expected:
            raise ValueError(f"Missing source digest: {directory}/{filename}")
        path = directory / filename
        actual = sha256(path)
        if actual != expected[filename]:
            raise ValueError(f"Context input checksum mismatch: {path}")
        provenance["artifacts"].append(dict(path=str(path.resolve()), sha256=actual,
                                              selected_columns=["last"]))
    return metadata, provenance


def load_context_grid(cache_root=CACHE_ROOT, channels=CHANNELS):
    """Return complete five-minute raw-last grid plus provenance; never fill.

    The cache already applies the original benchmark validity/warm-up mask.
    Therefore observed=False denotes unavailable *cached valid-window last*,
    not necessarily the absence of every original telemetry measurement.
    """
    channels = tuple(channels)
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Provide distinct channel names")
    series, provenance = [], []
    for channel in channels:
        directory = Path(cache_root) / channel
        metadata, record = verify_cache(directory, channel)
        pieces = []
        for filename in SOURCE_FILES:
            part = pd.read_parquet(directory / filename, columns=["last"])
            _utc_index(part.index, f"{channel}/{filename}")
            if not len(part) or part["last"].isna().any() or not np.isfinite(part["last"]).all():
                raise ValueError(f"Expected finite cached valid-window last: {directory}/{filename}")
            pieces.append(part["last"])
        fit_end, calibration_end = pd.Timestamp(metadata["fit_end"]), pd.Timestamp(metadata["calibration_end"])
        if (pieces[0].index >= fit_end).any() or (pieces[1].index < fit_end).any() or (pieces[1].index >= calibration_end).any() or (pieces[2].index < calibration_end).any():
            raise ValueError(f"Cached partition crosses its declared boundary: {directory}")
        combined = pd.concat(pieces)
        _utc_index(combined.index, f"{channel}/combined")
        record["partition_rows"] = {name: len(part) for name, part in zip(SOURCE_FILES, pieces)}
        provenance.append(record)
        series.append(combined.rename(channel))
    first = min(part.index[0] for part in series)
    last = max(part.index[-1] for part in series)
    complete = pd.date_range(first, last, freq=CADENCE, name="timestamp")
    grid = pd.concat(series, axis=1).reindex(complete)
    for channel in channels:
        grid[f"{channel}__observed"] = grid[channel].notna()
    return grid, provenance


def feature_groups(target_channel, channels=CHANNELS, exclude_target_current=True):
    """Two disjoint column lists, in the exact order returned by make_context."""
    channels = tuple(channels)
    if target_channel not in channels or len(set(channels)) != len(channels):
        raise ValueError("Target must belong to distinct supplied channels")
    if not exclude_target_current:
        raise ValueError("Conditional context must exclude the target current value and deviation")
    long_history = [f"{target_channel}__{window}__{field}"
                    for window, _ in WINDOWS for field in HISTORY_FIELDS]
    cross_channel = []
    for channel in channels:
        if channel == target_channel:
            continue
        cross_channel.extend([f"{channel}__current", f"{channel}__current_observed"])
        for window, _ in WINDOWS:
            cross_channel.extend(f"{channel}__{window}__{field}" for field in HISTORY_FIELDS)
            cross_channel.append(f"{channel}__{window}__deviation")
    return dict(long_history=long_history, cross_channel=cross_channel)


def _validate_grid(grid, channels):
    _utc_index(grid.index, "grid")
    if not len(grid) or not grid.index.equals(pd.date_range(grid.index[0], grid.index[-1], freq=CADENCE)):
        raise ValueError("Provide a complete five-minute grid, with explicit NaN gaps")
    for channel in channels:
        if channel not in grid or f"{channel}__observed" not in grid:
            raise ValueError(f"Missing observation or mask for {channel}")
        mask = grid[f"{channel}__observed"]
        if mask.dtype != bool or mask.isna().any():
            raise ValueError("Observation masks must be nonmissing booleans")
        values = grid[channel].to_numpy(dtype=float)
        if np.isinf(values).any() or np.any(mask.to_numpy() & ~np.isfinite(values)):
            raise ValueError("Observed values must be finite; missing values remain NaN")


def _history(values, width, min_coverage, scale_floor, fallback_scale, require_full_window):
    values = values.astype(np.float64)
    # Shift BEFORE rolling. At endpoint t the newest admitted value is t-5min.
    past = values.shift(1)
    rolling = past.rolling(width, min_periods=1)
    count = rolling.count()
    coverage = count / width
    valid = count.ge(max(2, int(np.ceil(width * min_coverage))))
    if require_full_window:
        valid &= np.arange(len(values)) >= width
    mean = rolling.mean()
    # Float64 compensated rolling moments use fixed origin=0, independent of
    # every data point. A data-derived origin can itself be an expired extreme
    # and destroy precision. Incremental Welford variance can also retain an
    # expired extreme. Fixed-origin sums avoid both in the telemetry range.
    second_moment = (past * past).rolling(width, min_periods=1).mean()
    squared_mean = mean * mean
    variance = second_moment - squared_mean
    roundoff = 8 * np.finfo(np.float64).eps * (second_moment.abs() + squared_mean.abs())
    variance = variance.where(variance.abs() > roundoff, 0.)
    std = np.sqrt(variance.clip(lower=0.))
    # OLS x is elapsed hours, not epoch nanoseconds, to limit cancellation.
    time_axis = pd.Series(np.arange(len(values), dtype=float) / 12., index=values.index)
    past_time = time_axis.shift(1).where(past.notna())
    time_sum = past_time.rolling(width, min_periods=1).sum()
    time2_sum = (past_time * past_time).rolling(width, min_periods=1).sum()
    xy_sum = (past * past_time).rolling(width, min_periods=1).sum()
    total = rolling.sum()
    denominator = time2_sum - time_sum * time_sum / count
    numerator = xy_sum - total * time_sum / count
    slope = numerator / denominator.where(denominator > 1e-12)
    fallback = valid & std.le(scale_floor)
    effective = std.where(~fallback, fallback_scale)
    return pd.DataFrame(dict(mean=mean.where(valid), std=std.where(valid),
        slope_per_hour=slope.where(valid), coverage=coverage, valid=valid,
        effective_scale=effective.where(valid), scale_fallback=fallback), index=values.index)


def make_context(grid, targets, target_channel, channels=CHANNELS, *, min_coverage=.5,
                 scale_floor=1e-8, fallback_scale=1., require_full_window=True,
                 exclude_target_current=True):
    """Generate unscaled causal context for sorted unique target endpoints.

    For W=288/2016 the historical interval is [t-W*5min, t-5min]. Coverage
    always divides by W, including gaps. The default requires the entire
    calendar interval to fall within the grid and at least 50% valid slots.
    Mean, population std and OLS slope stay in raw units. Near-zero historical
    std is retained as std and replaced only in effective_scale, explicitly
    flagged. No label columns are consulted and no imputation is performed.
    """
    channels = tuple(channels)
    groups = feature_groups(target_channel, channels, exclude_target_current)
    if not 0 < min_coverage <= 1 or not np.isfinite([scale_floor, fallback_scale]).all() or scale_floor < 0 or fallback_scale <= scale_floor:
        raise ValueError("Use coverage in (0,1], nonnegative floor and larger positive fixed fallback")
    _validate_grid(grid, channels)
    _utc_index(targets, "targets")
    locations = grid.index.get_indexer(targets)
    if (locations < 0).any():
        raise ValueError("Every target must be an endpoint in the source grid")
    pieces = {}
    for channel in channels:
        values = grid[channel].where(grid[f"{channel}__observed"])
        if channel != target_channel:
            pieces[f"{channel}__current"] = values.iloc[locations].to_numpy()
            pieces[f"{channel}__current_observed"] = grid[f"{channel}__observed"].iloc[locations].to_numpy()
        for window, width in WINDOWS:
            history = _history(values, width, min_coverage, scale_floor, fallback_scale, require_full_window).iloc[locations]
            for field in HISTORY_FIELDS:
                pieces[f"{channel}__{window}__{field}"] = history[field].to_numpy()
            if channel != target_channel:
                current = values.iloc[locations].to_numpy()
                pieces[f"{channel}__{window}__deviation"] = (current-history["mean"].to_numpy())/history["effective_scale"].to_numpy()
    return pd.DataFrame(pieces, index=targets).reindex(columns=groups["long_history"]+groups["cross_channel"])


def column_manifest(target_channel, channels=CHANNELS):
    groups = feature_groups(target_channel, channels)
    rows = []
    for group, columns in groups.items():
        for column in columns:
            current = column.endswith("__current") or column.endswith("__current_observed")
            deviation = column.endswith("__deviation")
            rows.append(dict(column=column, group=group,
                source_channel=column.split("__", 1)[0],
                available_at="t (bin endpoint)" if current or deviation else "at most t-5min",
                history_interval="[t-24h,t-5min]" if "__24h__" in column else ("[t-7d,t-5min]" if "__7d__" in column else None),
                source="Verified cached valid-window last, never labels",
                target_current_excluded=True))
    return rows


def save_context_grid(cache_root=CACHE_ROOT, output=OUTPUT):
    output = Path(output)
    grid, provenance = load_context_grid(cache_root)
    source_digest = sha256(Path(__file__))
    path = output / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["source_sha256"] != source_digest or previous["source_caches"] != provenance:
            raise ValueError("Context source changed; write to a new output directory")
        if sha256(output / "observations.parquet") != previous["grid_sha256"]:
            raise ValueError("Saved context grid checksum mismatch")
        return grid, previous
    output.mkdir(parents=True, exist_ok=True)
    grid_path = output / "observations.parquet"
    grid.to_parquet(grid_path)
    columns = {}
    for channel in CHANNELS:
        columns[channel] = dict(groups=feature_groups(channel), columns=column_manifest(channel))
    column_path = output / "context_columns.json"
    column_path.write_text(json.dumps(columns, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = dict(schema=1, created_utc=datetime.now(timezone.utc).isoformat(),
        source_script=str(Path(__file__).resolve()), source_sha256=source_digest,
        source_caches=provenance, grid_sha256=sha256(grid_path), context_columns_sha256=sha256(column_path),
        channels=CHANNELS, cadence="5min", timezone="UTC", endpoint="right-labelled source bin end",
        first=grid.index[0].isoformat(), last=grid.index[-1].isoformat(), rows=len(grid),
        grid_columns=[dict(column=channel,source="last",available_at="t (bin endpoint)",missing="NaN; never filled") for channel in CHANNELS]
          +[dict(column=f"{channel}__observed",source="finite cached valid-window last availability",available_at="t (bin endpoint)") for channel in CHANNELS],
        missing_by_channel={channel:int(grid[channel].isna().sum()) for channel in CHANNELS},
        all_channels_missing_slots=int(grid[list(CHANNELS)].isna().all(axis=1).sum()),
        default_context=DEFAULT_CONTEXT, history_fields=HISTORY_FIELDS,
        historical_scale="population std (ddof=0), float64 compensated second moments with data-independent origin=0; variance within 8*eps*(abs(E[x^2])+abs(E[x])^2) set to zero, negative roundoff clipped; constant fixed effective-scale fallback, explicit flag",
        slope="OLS using observed historical endpoints and elapsed hours; no interpolation",
        labels_read=False, imputation="none", scaling_fit="none; consumer must fit preprocessing using fitting rows only",
        caveat="Cached last is available only on original valid-window endpoints; communication/warm-up masks are inherited from the previous benchmark cache.")
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return grid, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    grid, manifest = save_context_grid(args.cache_root, args.out)
    print(json.dumps({key:manifest[key] for key in ("rows","first","last","missing_by_channel","all_channels_missing_slots")}, indent=2))


if __name__ == "__main__":
    main()
