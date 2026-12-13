"""Evaluate classical baselines on the OPSSAT-AD official training partition."""
"""	定义并评价逻辑回归、RBF-SVM、随机森林、Isolation Forest；还提供共享的数据划分、阈值选择和指标计算函数"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from opssat import DATA, FEATURES, ROOT, load_features


def split_development(train, seed):
    fit, holdout = train_test_split(
        train, test_size=.4, stratify=train["anomaly"], random_state=seed
    )
    calibration, validation = train_test_split(
        holdout, test_size=.5, stratify=holdout["anomaly"], random_state=seed
    )
    return fit, calibration, validation


def threshold_for_fpr(labels, scores, budget):
    """Maximize calibration F0.5 subject to an FPR budget; alarm if score > t."""
    is_anomaly = np.asarray(labels) == 1
    nominal_count = (~is_anomaly).sum()
    anomaly_count = is_anomaly.sum()
    if min(nominal_count, anomaly_count) == 0:
        raise ValueError("Threshold calibration requires both classes")
    best = (-1.0, -1, -1.0)
    selected = None
    for threshold in np.unique(scores):
        alerts = scores > threshold
        fp = int((alerts & ~is_anomaly).sum())
        if fp / nominal_count > budget:
            continue
        tp = int((alerts & is_anomaly).sum())
        f0_5 = 1.25 * tp / (0.25 * anomaly_count + tp + fp)
        candidate = (f0_5, tp, -fp)
        if candidate > best:
            best, selected = candidate, float(threshold)
    return selected


def metrics(labels, scores, threshold):
    alerts = scores > threshold
    tn, fp, fn, tp = confusion_matrix(labels, alerts, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "n_segments": len(labels),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fpr": fp / (fp + tn),
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "accuracy": (tp + tn) / len(labels),
        "f1": fbeta_score(labels, alerts, beta=1, zero_division=0),
        "f0_5": fbeta_score(labels, alerts, beta=.5, zero_division=0),
        "mcc": matthews_corrcoef(labels, alerts),
        "average_precision": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
    }


def models(seed):
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
        "rbf_svm": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), SVC()
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"), RandomForestClassifier(
                n_estimators=200, random_state=seed, n_jobs=2
            ),
        ),
        "isolation_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            IsolationForest(n_estimators=200, random_state=seed, n_jobs=2),
        ),
    }


def anomaly_scores(model, name, data):
    if name == "isolation_forest":
        return -model.decision_function(data)
    if name == "rbf_svm":
        return model.decision_function(data)
    return model.predict_proba(data)[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "baselines")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fpr-budget", type=float, default=.05)
    args = parser.parse_args()
    if not 0 <= args.fpr_budget < 1:
        parser.error("--fpr-budget must be in [0, 1)")

    data = load_features(args.data)
    fit, calibration, validation = split_development(data[data["train"].eq(1)], args.seed)
    labels = validation["anomaly"]
    predictions = validation[["channel", "anomaly"]].copy()
    results = []
    for name, model in models(args.seed).items():
        train = fit[fit["anomaly"].eq(0)] if name == "isolation_forest" else fit
        model.fit(train[FEATURES].replace([np.inf, -np.inf], np.nan), train["anomaly"])
        calibration_scores = anomaly_scores(
            model, name, calibration[FEATURES].replace([np.inf, -np.inf], np.nan)
        )
        scores = anomaly_scores(
            model, name, validation[FEATURES].replace([np.inf, -np.inf], np.nan)
        )
        negatives = calibration["anomaly"].eq(0).to_numpy()
        for policy, threshold in [
            ("default", 0.5 if hasattr(model, "predict_proba") else 0.0),
            ("calibrated", threshold_for_fpr(calibration["anomaly"], calibration_scores,
                                             args.fpr_budget)),
        ]:
            results.append({
                "model": name, "policy": policy, "seed": args.seed,
                "fpr_budget": args.fpr_budget,
                "calibration_fpr": float((calibration_scores[negatives] > threshold).mean()),
                **metrics(labels, scores, threshold),
            })
            predictions[f"{name}_{policy}_alert"] = (scores > threshold).astype(int)
        predictions[f"{name}_score"] = scores

    args.out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(results)
    results.to_csv(args.out / "validation_metrics.csv", index=False)
    predictions.to_csv(args.out / "validation_predictions.csv")
    assignment = pd.concat([
        frame[["channel", "anomaly"]].assign(split=name)
        for name, frame in [("fit", fit), ("calibration", calibration), ("validation", validation)]
    ]).sort_index()
    assignment.to_csv(args.out / "development_split.csv")
    print(results[["model", "policy", "fpr", "recall", "average_precision"]].to_string(index=False))


if __name__ == "__main__":
    main()
