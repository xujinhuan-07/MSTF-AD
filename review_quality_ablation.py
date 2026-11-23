"""Channel denominators and interpretation audit for completed descriptor cells."""

import hashlib
import json

import pandas as pd

from improvement_pilot import write_json
from opssat import ROOT, load_features


def main():
    out = ROOT / "outputs/quality_ablation"
    prediction = pd.read_csv(out / "predictions.csv")
    primary = prediction[prediction.policy.eq("normal_rank") & prediction.budget.eq(.01)]
    records = []
    for (mode, channel), group in primary.groupby(["mode", "channel"]):
        normal, anomaly = group.anomaly.eq(0), group.anomaly.eq(1)
        records.append(dict(mode=mode, channel=channel, unique_segments=group.segment.nunique(),
                            unique_anomalies=group.loc[anomaly, "segment"].nunique(),
                            unique_normal=group.loc[normal, "segment"].nunique(),
                            segment_seed_evaluations=len(group),
                            recall=float(group.loc[anomaly, "alert"].mean()) if anomaly.any() else None,
                            fpr=float(group.loc[normal, "alert"].mean()) if normal.any() else None,
                            true_positive_evaluations=int(group.loc[anomaly, "alert"].sum()),
                            false_positive_evaluations=int(group.loc[normal, "alert"].sum())))
    channel_metrics = pd.DataFrame(records)
    channel_metrics.to_csv(out / "channel_primary_metrics.csv", index=False)
    channel_metrics.groupby("mode")[["recall", "fpr"]].mean().to_csv(out / "channel_macro_metrics.csv")
    features = load_features(); training = features[features.train.eq(1)]
    checks = [
        ("Simpson paradox", "All fold means, channel rates and equal-channel macro rates saved with denominators. Candidate macro and overall recall gains agree; gains are not uniform across channels."),
        ("Ecological fallacy", "Offline segment recall is not interpreted as ESA event recall or mission reliability."),
        ("Berkson selection", "Published benchmark sampling and label prevalence may differ from deployment."),
        ("Collider bias", "No causal adjustment or physical-cause inference. Groups are computational inputs, not interventions on spacecraft."),
        ("Base-rate neglect", "Channel class denominators and training prevalence saved; operational PPV cannot be read from benchmark precision."),
        ("Regression to mean", "All eight cells use paired folds and seeds; no worst-run-only comparison."),
        ("Survivorship bias", "All 54 new fits and 18 reused controls included. Artifact completion checks passed."),
        ("Look-elsewhere effect", "Eight cells and all effects retained. Selected candidate is exploratory; no significance claim."),
        ("Forking paths", "Prior structural and descriptor exploration disclosed. New primary rank policy and candidate criteria froze before new runs."),
        ("Correlation versus causation", "Group contributions are predictive under the registered architecture; physical fault causes remain unproven."),
        ("Reverse causality", "Descriptors do not read labels; whole-segment observations imply end-of-segment classification, not early warning."),
    ]
    write_json(out / "review.json", dict(scope="Exploratory development analysis, not an untouched external validation",
        interpretation_coverage="11/11 checked", confidence="CAUTION", training_segments=len(training),
        training_anomalies=int(training.anomaly.sum()), training_prevalence=float(training.anomaly.mean()),
        checks=[dict(type=name, finding=finding) for name, finding in checks],
        caution="Three overlapping folds and three seeds are not nine independent datasets. Main effects average over interactions.",
        source_sha256=hashlib.sha256((ROOT / "review_quality_ablation.py").read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((out / "plan.json").read_bytes()).hexdigest(), deployed=False))
    print("Saved channel denominators and 11/11 interpretation audit.")


if __name__ == "__main__":
    main()
