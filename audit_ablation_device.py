"""Re-evaluate the nominated descriptor candidate on CPU without retraining.

CUDA TF32 and CPU float32 scores can differ. The CPU operating threshold is
therefore independently recomputed from CPU calibration scores only.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from assess_improvements import rank_threshold
from baselines import metrics
from improvement_pilot import scores, write_json
from mstf import MSTF
from opssat import ROOT, load_opssat
from preprocessing import SegmentPreprocessor
from quality_ablation import MODES, mask_features
from quality_features import extract_quality


def main():
    out = ROOT / "outputs/quality_ablation"
    decision = json.loads((out / "assessment.json").read_text(encoding="utf-8"))
    nominated = [row["mode"] for row in decision["decisions"] if row["eligible_for_followup"]]
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True)
    features, raw = load_opssat(); features = features[features.train.eq(1)]
    raw = raw[raw.segment.isin(features.index)]; quality = extract_quality(features, raw)
    assignment = pd.read_csv(out / "fold_assignments.csv")
    records, predictions = [], []
    for fold in range(3):
        selected = assignment[assignment.fold.eq(fold)]
        # Original transforms depend on membership, not on row order; retain
        # the stored fitting order as well to make the reconstruction explicit.
        fit = features.loc[selected[selected.split.eq("fit")].segment]
        cal = features.loc[selected[selected.split.eq("calibration")].segment]
        val = features.loc[selected[selected.split.eq("validation")].segment]
        sequence, statistics = SegmentPreprocessor(128).fit(fit, raw).transform(features, raw)
        transform = QuantileTransformer(n_quantiles=min(256, len(fit)), output_distribution="normal", random_state=42)
        transform.fit(quality.loc[fit.index].to_numpy())
        extra = transform.transform(quality.to_numpy()).astype(np.float32)
        for mode in nominated:
            inputs = (sequence, np.concatenate([statistics, mask_features(extra, MODES[mode])], axis=1))
            for seed in (42, 43, 44):
                directory = out / "runs" / f"fold{fold}_{mode}_{seed}"
                model = MSTF(32, "mstf").eval()
                model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu"))
                cal_score = scores(model, inputs, features.index.get_indexer(cal.index), "cpu")
                val_score = scores(model, inputs, features.index.get_indexer(val.index), "cpu")
                cal_gpu = pd.read_csv(directory / "calibration_scores.csv").set_index("segment").loc[cal.index]
                val_gpu = pd.read_csv(directory / "predictions.csv")
                val_gpu = val_gpu[val_gpu.policy.eq("normal_rank") & val_gpu.budget.eq(.01)].set_index("segment").loc[val.index]
                threshold = rank_threshold(cal.anomaly, cal_score, .01)
                records.append(dict(mode=mode, fold=fold, seed=seed, device="cpu", budget=.01, policy="normal_rank",
                                    max_logit_difference=float(np.max(np.abs(val_score-val_gpu.score))),
                                    changed_validation_decisions=int(np.sum((val_score>threshold) != val_gpu.alert)),
                                    calibration_fpr=float((cal_score[cal.anomaly.eq(0)]>threshold).mean()),
                                    pauc_01=roc_auc_score(val.anomaly, val_score, max_fpr=.01),
                                    **metrics(val.anomaly.to_numpy(), val_score, threshold)))
                for split, part, values in (("calibration", cal, cal_score), ("validation", val, val_score)):
                    predictions.append(part[["channel", "anomaly"]].assign(mode=mode, fold=fold, seed=seed,
                                        split=split, score=values, threshold=threshold, alert=(values>threshold).astype(int)))
    frame = pd.DataFrame(records)
    frame.to_csv(out / "cpu_candidate_metrics.csv", index=False)
    if predictions:
        pd.concat(predictions).to_csv(out / "cpu_candidate_predictions.csv", index_label="segment")
    write_json(out / "device_audit.json", dict(scope="Post-selection deployment-device diagnostic, official training only",
        source_sha256=hashlib.sha256((ROOT / "audit_ablation_device.py").read_bytes()).hexdigest(),
        nominated_modes=nominated, retrained=False, deployed=False,
        calibration="Threshold recomputed from CPU calibration only; original CUDA assessment remains unchanged",
        mean_cpu_metrics=frame.groupby("mode")[["recall", "fpr", "pauc_01", "average_precision"]].mean().to_dict("index") if len(frame) else {},
        changed_validation_decisions=int(frame.changed_validation_decisions.sum()) if len(frame) else 0,
        note="Do not apply a CUDA-calibrated threshold blindly to CPU scores. This is not new external validation."))
    print(frame.groupby("mode")[["recall", "fpr", "pauc_01", "average_precision", "changed_validation_decisions"]].mean().to_string())


if __name__ == "__main__":
    main()
