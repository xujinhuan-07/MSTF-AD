"""Equal-cost three-seed ensembles on saved development-only pilot scores."""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from baselines import metrics, threshold_for_fpr
from improvement_pilot import MODES, BUDGETS, nominal_threshold, write_json
from opssat import ROOT


def register():
    out=ROOT / "outputs/improvement_pilot"
    path=out / "ensemble_plan.json"
    plan={"modes":MODES,"members":[42,43,44],"folds":[0,1,2],
          "normalization":"Per member: median and IQR of calibration normal scores; fall back to SD, then 1.",
          "combination":"Equal-weight mean of normalized logits; calibrate ensemble thresholds on the same calibration set.",
          "scope":"Exploratory, all five families, equal three-model inference cost. No official test and no selected subset of members.",
          "script_sha256":hashlib.sha256((ROOT / "improvement_ensembles.py").read_bytes()).hexdigest()}
    if path.exists():
        prior=json.loads(path.read_text(encoding="utf-8"));prior.pop("created_utc",None)
        if prior != json.loads(json.dumps(plan)): raise ValueError("Ensemble analysis plan changed")
    else: write_json(path,dict(plan,created_utc=datetime.now(timezone.utc).isoformat()))
    return out


def main():
    out=register()
    if json.loads((out / "progress.json").read_text(encoding="utf-8")).get("status") != "complete":
        raise ValueError("Finish the individual-model pilot before evaluating ensembles")
    rows,predictions,normalizers=[],[],[]
    for fold in range(3):
        for mode in MODES:
            cal_frames,val_frames=[],[]
            for seed in (42,43,44):
                directory=out / "runs" / f"fold{fold}_{mode}_{seed}"
                calibration=pd.read_csv(directory / "calibration_scores.csv").set_index("segment").sort_index()
                validation=pd.read_csv(directory / "predictions.csv")
                validation=validation[validation.policy.eq("nominal_quantile") & validation.budget.eq(.01)].set_index("segment").sort_index()
                normal=calibration.loc[calibration.anomaly.eq(0),"score"].to_numpy()
                center=float(np.median(normal));scale=float(np.quantile(normal,.75)-np.quantile(normal,.25))
                if scale <= 1e-8: scale=float(np.std(normal)) or 1.
                normalizers.append(dict(fold=fold,mode=mode,seed=seed,center=center,scale=scale))
                calibration["normalized"]=(calibration.score-center)/scale
                validation["normalized"]=(validation.score-center)/scale
                if cal_frames:
                    if not calibration.index.equals(cal_frames[0].index) or not validation.index.equals(val_frames[0].index):
                        raise ValueError("Ensemble members do not have identical sample membership")
                cal_frames.append(calibration);val_frames.append(validation)
            cal_scores=np.stack([frame.normalized.to_numpy() for frame in cal_frames]).mean(0)
            val_scores=np.stack([frame.normalized.to_numpy() for frame in val_frames]).mean(0)
            cal_labels=cal_frames[0].anomaly.to_numpy();val_labels=val_frames[0].anomaly.to_numpy()
            for budget in BUDGETS:
                for policy,function in (("f05_constrained",threshold_for_fpr),("nominal_quantile",nominal_threshold)):
                    threshold=function(cal_labels,cal_scores,budget)
                    rows.append(dict(mode=mode,fold=fold,budget=budget,policy=policy,members=3,
                                     calibration_fpr=float((cal_scores[cal_labels==0]>threshold).mean()),
                                     pauc_01=roc_auc_score(val_labels,val_scores,max_fpr=.01),
                                     **metrics(val_labels,val_scores,threshold)))
                    predictions.append(val_frames[0][["channel","anomaly"]].assign(mode=mode,fold=fold,
                                       budget=budget,policy=policy,score=val_scores,alert=(val_scores>threshold).astype(int)))
    frame=pd.DataFrame(rows);frame.to_csv(out / "ensemble_metrics.csv",index=False)
    pd.concat(predictions).to_csv(out / "ensemble_predictions.csv",index_label="segment")
    pd.DataFrame(normalizers).to_csv(out / "ensemble_normalizers.csv",index=False)
    selected=frame[frame.policy.eq("nominal_quantile") & frame.budget.eq(.01)]
    summary=selected.groupby("mode")[["recall","fpr","average_precision","pauc_01","f0_5"]].mean()
    summary.to_csv(out / "ensemble_summary.csv")
    individual=pd.read_csv(out / "metrics.csv")
    individual=individual[individual.policy.eq("nominal_quantile") & individual.budget.eq(.01)]
    control=individual[individual["mode"].eq("gate")][["recall","fpr","average_precision","pauc_01"]].mean()
    gains=[]
    for mode,row in summary.iterrows():
        gains.append(dict(mode=mode,**{field+"_gain_vs_single_gate_mean":float(row[field]-control[field])
                                      for field in ("recall","fpr","average_precision","pauc_01")}))
    pd.DataFrame(gains).to_csv(out / "ensemble_gains.csv",index=False)
    print("Three-member ensembles (three-fold mean, 1% normal calibration budget):")
    print(summary.round(4).to_string())
    print("Single gate reference:",control.round(4).to_dict())


if __name__=="__main__": main()
