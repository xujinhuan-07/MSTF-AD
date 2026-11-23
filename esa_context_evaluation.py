"""Frozen-policy event evaluation with a predeclared background-alarm diagnostic."""

import numpy as np
import pandas as pd

from esa_experiment import BUDGETS, CADENCE, event_evaluation, positions
from esa_rolling import daily_thresholds


def event_background(frame, alerts, events):
    """Diagnostic only: a detected interval needs <=1% prior normal alarm duty.

    At least 144 ordinary-normal five-minute bins must exist in the preceding
    24 hours. Annotation masks are used for evaluation only, never inference.
    Standard event verdicts from event_evaluation are kept unchanged.
    """
    ordinary = (~frame.anomaly & ~frame.rare).to_numpy()
    index = frame.index
    records = []
    for event in events.itertuples(index=False):
        if event.Category not in {"Anomaly", "Rare Event"}:
            continue
        left = index.searchsorted(event.StartTime-pd.Timedelta(days=1))
        right = index.searchsorted(event.StartTime)
        clean = ordinary[left:right]
        available = int(clean.sum()) >= 144
        fraction = float(alerts[left:right][clean].mean()) if clean.any() else np.nan
        hit = bool(alerts[positions(index, event)].any())
        records.append(dict(event_id=event.ID, category=event.Category, interval_start=event.StartTime,
            prior_ordinary_windows=int(clean.sum()), background_available=available,
            prior_ordinary_alert_fraction=fraction, interval_detected=hit,
            low_background_detected=bool(available and fraction <= .01 and hit)))
    return pd.DataFrame(records)


def evaluate_run(directory, calibration, test, events, cal_scores, test_scores, model, seed):
    if len(cal_scores) != len(calibration) or len(test_scores) != len(test):
        raise ValueError("Score membership does not match evaluation partitions")
    if not np.isfinite(cal_scores).all() or not np.isfinite(test_scores).all():
        raise ValueError("Only finite scores can be evaluated")
    history = pd.Series(np.r_[cal_scores, test_scores], index=calibration.index.append(test.index))
    normal = ~calibration.anomaly.to_numpy()
    ordinary = (~test.anomaly & ~test.rare).to_numpy()
    records, matched, backgrounds, daily_rows = [], [], [], []
    for budget in BUDGETS:
        daily = daily_thresholds(history, test.index, cal_scores[normal], budget)
        daily_rows.append(daily.assign(budget=budget))
        for policy in ("fixed", "rolling_quantile", "rolling_median_shift"):
            alerts = test_scores > daily.loc[test.index.normalize(), policy].to_numpy()
            result, event_table = event_evaluation(test, alerts, events)
            tags = dict(model=model, seed=seed, policy=policy, budget=budget)
            alert_index = test.index[alerts]
            episode = pd.Series(alert_index).diff().ne(CADENCE).cumsum()
            lengths = pd.Series(np.ones(len(episode)), index=episode).groupby(level=0).sum()*5
            records.append(dict(**tags, calibration_fpr=float((cal_scores[normal] > daily.fixed.iloc[0]).mean()),
                alert_duty=float(alerts.mean()), ordinary_windows=int(ordinary.sum()),
                ordinary_alert_windows=int((alerts & ordinary).sum()),
                ordinary_alert_hours=float((alerts & ordinary).sum()/12),
                maximum_alert_episode_minutes=float(lengths.max()) if len(lengths) else 0., **result))
            matched.append(event_table.assign(**tags))
            if budget == .001:
                backgrounds.append(event_background(test, alerts, events).assign(**tags))
    pd.DataFrame(records).to_csv(directory / "policy_metrics.csv", index=False)
    pd.concat(matched).to_csv(directory / "event_predictions.csv", index=False)
    pd.concat(backgrounds).to_csv(directory / "event_background.csv", index=False)
    pd.concat(daily_rows).to_parquet(directory / "daily_thresholds.parquet")
    return pd.DataFrame(records)


def summarize(metrics, events, backgrounds):
    keys = ["model", "seed", "policy", "budget"]
    unique = events.groupby(keys+["category", "event_id"]).agg(
        detected=("detected", "any"), has_valid_window=("has_valid_window", "any")).reset_index()
    total = metrics.groupby(keys).agg(valid_windows=("valid_windows", "sum"), normal_windows=("normal_windows", "sum"),
        false_positive_windows=("false_positive_windows", "sum"), false_alert_episodes=("false_alert_episodes", "sum"),
        ordinary_windows=("ordinary_windows", "sum"), ordinary_alert_windows=("ordinary_alert_windows", "sum"),
        maximum_alert_episode_minutes=("maximum_alert_episode_minutes", "max")).reset_index()
    total["window_fpr"] = total.false_positive_windows/total.normal_windows
    total["ordinary_fpr"] = total.ordinary_alert_windows/total.ordinary_windows
    total["ordinary_alert_hours"] = total.ordinary_alert_windows/12
    total["false_episodes_per_channel_day"] = total.false_alert_episodes/(total.valid_windows/288)
    for category, prefix in (("Anomaly", "anomaly"), ("Rare Event", "rare")):
        counts = unique[unique.category.eq(category)].groupby(keys).agg(**{
            prefix+"_events": ("event_id", "size"), prefix+"_hit": ("detected", "sum")}).reset_index()
        total = total.merge(counts, on=keys, validate="one_to_one")
    bg = backgrounds.groupby(keys+["category", "event_id"]).agg(
        background_available=("background_available", "any"),
        low_background_detected=("low_background_detected", "any")).reset_index()
    counts = bg[bg.category.eq("Anomaly")].groupby(keys).agg(
        anomaly_background_available=("background_available", "sum"),
        anomaly_low_background_hit=("low_background_detected", "sum")).reset_index()
    total = total.merge(counts, on=keys, how="left", validate="one_to_one")
    return total, unique, bg
