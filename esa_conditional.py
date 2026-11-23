"""Sequential exploratory normal-relation Ridge controls on frozen ESA context.

No target current value/deviation enters prediction. A normal-only Ridge model
predicts physical last; min/max residuals retain short peaks at scoring time.
"""

import os
for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"

import argparse
import hashlib
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from esa_context_data import load_context_grid, make_context, feature_groups, sha256
from esa_context_model import ContextTransform, context_mask
from esa_context_evaluation import evaluate_run, summarize
from opssat import ROOT


OUT = ROOT/"outputs/esa_conditional"
PARENT = ROOT/"outputs/esa_input_adaptation"
MODES = ("ridge_history","ridge_full")
ENABLED = {"ridge_history":("long_history",),"ridge_full":("long_history","cross_channel")}
REQUIRED = ("fitting_examples.parquet","calibration.parquet","evaluation.parquet","events.parquet")


def save_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str),encoding="utf-8")


def verify_parent(directory,channel):
    directory=Path(directory)
    manifest=json.loads((directory/"complete.json").read_text(encoding="utf-8"))
    if manifest["channel"]!=channel:raise ValueError("Conditional source channel mismatch")
    for filename in REQUIRED:
        if sha256(directory/filename)!=manifest["sha256"][filename]:
            raise ValueError(f"Changed conditional source: {directory}/{filename}")
    return manifest


def residual_score(frame,prediction,target_scale):
    prediction=np.asarray(prediction,dtype=float)
    if prediction.shape!=(len(frame),) or not np.isfinite(prediction).all() or not np.isfinite(target_scale) or target_scale<=0:
        raise ValueError("Use aligned finite predictions and positive fitting scale")
    score=np.maximum(abs(frame["min"].to_numpy(dtype=float)-prediction),
                     abs(frame["max"].to_numpy(dtype=float)-prediction))/target_scale
    if not np.isfinite(score).all():raise ValueError("Non-finite physical residual score")
    return score


def event_changes(candidate,reference):
    keys=["category","event_id"]
    if candidate.duplicated(keys).any() or reference.duplicated(keys).any():raise ValueError("Repeated conditional event verdict")
    paired=candidate[keys+["detected"]].merge(reference[keys+["detected"]],on=keys,how="outer",
        suffixes=("_candidate","_control"),indicator=True,validate="one_to_one")
    if not paired["_merge"].eq("both").all():raise ValueError("Conditional event opportunities differ")
    if paired.detected_candidate.dtype!=bool or paired.detected_control.dtype!=bool:raise ValueError("Event detections must be boolean")
    paired["transition"]=np.select([paired.detected_control & ~paired.detected_candidate,
        ~paired.detected_control & paired.detected_candidate,paired.detected_control & paired.detected_candidate],
        ["lost","gained","retained"],default="neither")
    return paired.drop(columns="_merge")


def fit_bundle(context,training,channel,mode):
    ordinary=~training.anomaly & ~training.rare
    fit=training[ordinary]
    if not len(fit):raise ValueError("Ordinary-normal fitting rows are required")
    columns=list(context.columns);groups=feature_groups(channel)
    transform=ContextTransform().fit(context.loc[fit.index].to_numpy())
    mask=context_mask(np.ones((1,2*len(columns)),dtype=np.float32),columns,groups,ENABLED[mode])[0]
    x=transform.transform(context.loc[fit.index].to_numpy())*mask
    values=fit["last"].to_numpy(dtype=float)
    center=float(np.median(values));scale=float(np.quantile(values,.75)-np.quantile(values,.25))
    scale_source="ordinary-fitting IQR"
    if scale<=1e-12:
        scale=float(np.std(values)) or 1.;scale_source="ordinary-fitting SD fallback, then fixed1"
    model=Ridge(alpha=10.,solver="cholesky",fit_intercept=True)
    started=time.perf_counter()
    with threadpool_limits(limits=2):model.fit(x.astype(np.float64),(values-center)/scale)
    bundle=dict(model=model,context_transform=transform,context_columns=columns,feature_groups=groups,
        mask=mask,mode=mode,target_channel=channel,target_center=center,target_scale=scale,
        target_scale_source=scale_source,normal_fit_count=len(fit),
        normal_fit_index_sha256=hashlib.sha256(pd.util.hash_pandas_object(fit.index).to_numpy().tobytes()).hexdigest())
    return bundle,time.perf_counter()-started


def predict_bundle(bundle,context):
    if list(context.columns)!=bundle["context_columns"]:raise ValueError("Conditional context schema changed")
    x=bundle["context_transform"].transform(context.to_numpy())*bundle["mask"]
    with threadpool_limits(limits=2):normalized=bundle["model"].predict(x.astype(np.float64))
    return normalized*bundle["target_scale"]+bundle["target_center"]


def score_partition(bundle,context,frame):
    predictions=[];started=time.perf_counter()
    for start in range(0,len(frame),8192):
        targets=frame.index[start:start+8192]
        predictions.append(predict_bundle(bundle,context.loc[targets]))
    predicted=np.concatenate(predictions)
    return predicted,residual_score(frame,predicted,bundle["target_scale"]),time.perf_counter()-started


def register(grid):
    OUT.mkdir(parents=True,exist_ok=True)
    names=["esa_conditional.py","esa_context_data.py","esa_context_model.py","esa_context_evaluation.py","esa_rolling.py","esa_experiment.py"]
    parents=[PARENT/"development/channel_41"]+[PARENT/f"replay/channel_{number}" for number in range(41,47)]
    plan=dict(models=MODES,alpha=10.,solver="cholesky",fits_per_channel=2,stochastic_seed_replicates=0,cpu_threads=2,
        scope="Sequential exploratory control registered after observing neural development and early channel41 high FPR. Not confirmatory or untouched testing.",
        fitting="Reuse post365d fitting timestamps, then retain only non-anomaly AND non-rare rows; fit context transform and target median/IQR on those rows only.",
        information="History group vs full104 context; target current and target deviation absent. Same208 transformed values/missing-mask dimensions; disabled peer values and masks zeroed.",
        target="Ridge predicts standardized last, restored to physical value; score=max(abs(min-pred),abs(max-pred))/normal-fitting target IQR. No online model/scaler refitting.",
        scale_fallback="If ordinary-fit target IQR<=1e-12, ordinary-fit SD then fixed1; explicitly recorded.",
        calibration="Non-anomalous calibration windows, including rare normals, matching the original protocol.",
        primary=dict(model="ridge_full",policy="fixed",budget=.001),
        secondary=dict(policies=["fixed","rolling_quantile","rolling_median_shift"],budgets=[.001,.005,.01]),
        engineering_references="Historical std rolling and logistic-regression fixed; different preprocessing/training information, not paired seed controls.",
        gate="Full-fixed primary must retain history-fixed anomaly IDs and lower FPR/false episodes without more rare hits; separately compare strong std rolling reference, no test-time parameter search.",
        development=dict(channel=41,fit_end="2005-01-01",calibration_end="2005-05-01",evaluation_end="2006-10-01"),
        replay=dict(channels=list(range(41,47)),fit_end="2006-10-01",calibration_end="2007-01-01"),
        source_sha256={name:sha256(ROOT/name) for name in names},
        parent_manifests={str(path.relative_to(ROOT)):sha256(path/"complete.json") for path in parents},
        context_data_manifest_sha256=sha256(ROOT/"outputs/esa_context/data/manifest.json"),
        grid_fingerprint=hashlib.sha256(pd.util.hash_pandas_object(grid,index=True).to_numpy().tobytes()).hexdigest())
    path=OUT/"plan.json"
    if path.exists():
        prior=json.loads(path.read_text(encoding="utf-8"));prior.pop("created_utc",None)
        if prior!=json.loads(json.dumps(plan)):raise ValueError("Conditional protocol changed; use a new output directory")
    else:save_json(path,dict(plan,created_utc=datetime.now(timezone.utc).isoformat()))


def valid_run(directory):
    marker=directory/"complete.json"
    if not marker.exists():return False
    manifest=json.loads(marker.read_text(encoding="utf-8"))
    for filename,expected in manifest["sha256"].items():
        if sha256(directory/filename)!=expected:raise ValueError("Conditional output checksum mismatch")
    return True


def run_stage(stage,channel,grid):
    base=OUT/stage/channel;base.mkdir(parents=True,exist_ok=True)
    if all(valid_run(base/mode) for mode in MODES):return
    source=PARENT/stage/channel;metadata=verify_parent(source,channel)
    training,calibration,test,events=[pd.read_parquet(source/name) for name in REQUIRED]
    targets=training.index.append(calibration.index).append(test.index)
    started=time.perf_counter();context=make_context(grid,targets,channel).astype(np.float32)
    preparation=time.perf_counter()-started
    save_json(base/"membership.json",dict(source=str(source.relative_to(ROOT)),source_manifest_sha256=sha256(source/"complete.json"),
        fit_count=len(training),ordinary_normal_fit_count=int((~training.anomaly & ~training.rare).sum()),
        calibration_count=len(calibration),evaluation_count=len(test),context_preparation_seconds=preparation,
        target_current_excluded=True,context_computed_once=True))
    for mode in MODES:
        directory=base/mode
        if valid_run(directory):continue
        directory.mkdir(parents=True,exist_ok=True)
        save_json(OUT/"progress.json",dict(stage=stage,channel=channel,model=mode,status="fitting",heartbeat_utc=datetime.now(timezone.utc).isoformat()))
        bundle,fit_seconds=fit_bundle(context,training,channel,mode)
        (directory/"bundle.pkl").write_bytes(pickle.dumps(bundle))
        cal_pred,cal_score,cal_seconds=score_partition(bundle,context,calibration)
        test_pred,test_score,test_seconds=score_partition(bundle,context,test)
        np.savez_compressed(directory/"scores.npz",calibration=cal_score,evaluation=test_score,
                            calibration_prediction=cal_pred,evaluation_prediction=test_pred)
        metrics=evaluate_run(directory,calibration,test,events,cal_score,test_score,mode,42)
        save_json(directory/"cost.json",dict(fit_seconds=fit_seconds,calibration_inference_seconds=cal_seconds,
            evaluation_inference_seconds=test_seconds,parameters=int(bundle["model"].coef_.size+1),
            active_transformed_features=int(bundle["mask"].sum()),device="cpu",cpu_threads=2,
            target_center=bundle["target_center"],target_scale=bundle["target_scale"],target_scale_source=bundle["target_scale_source"],
            ordinary_normal_fit_count=bundle["normal_fit_count"],normal_fit_index_sha256=bundle["normal_fit_index_sha256"]))
        files=[path.name for path in directory.iterdir() if path.is_file()]
        save_json(directory/"complete.json",dict(stage=stage,channel=channel,model=mode,
            sha256={name:sha256(directory/name) for name in files}))
        row=metrics[metrics.policy.eq("fixed")&metrics.budget.eq(.001)].iloc[0]
        print(f"{stage}/{channel}/{mode}: hit={row.anomaly_hit}/{row.anomaly_events} FPR={row.window_fpr:.6f} false/day={row.false_episodes_per_valid_day:.5f}",flush=True)


def aggregate():
    metrics=[];events=[];backgrounds=[];costs=[]
    for number in range(41,47):
        channel=f"channel_{number}"
        for mode in MODES:
            directory=OUT/"replay"/channel/mode
            if not valid_run(directory):raise ValueError("Incomplete conditional replay")
            metrics.append(pd.read_csv(directory/"policy_metrics.csv").assign(channel=channel))
            events.append(pd.read_csv(directory/"event_predictions.csv").assign(channel=channel))
            backgrounds.append(pd.read_csv(directory/"event_background.csv").assign(channel=channel))
            costs.append(dict(channel=channel,model=mode,**json.loads((directory/"cost.json").read_text(encoding="utf-8"))))
    frame=pd.concat(metrics);matched=pd.concat(events);background=pd.concat(backgrounds)
    mission,unique,unique_bg=summarize(frame,matched,background)
    frame.to_csv(OUT/"channel_metrics.csv",index=False);mission.to_csv(OUT/"mission_metrics.csv",index=False)
    unique.to_csv(OUT/"unique_events.csv",index=False);unique_bg.to_csv(OUT/"unique_background_events.csv",index=False)
    pd.DataFrame(costs).to_csv(OUT/"costs.csv",index=False)
    current=mission[mission.budget.eq(.001)&mission.policy.eq("fixed")]
    current.to_csv(OUT/"primary_summary.csv",index=False)
    historical=pd.read_csv(ROOT/"outputs/esa_adaptation/group_metrics_reviewed.csv")
    historical_events=pd.read_csv(ROOT/"outputs/esa_adaptation/unique_events.csv")
    historical_events["detected"]=historical_events.detected.astype(bool)
    strong=historical[historical.model.eq("global_std")&historical.policy.eq("rolling_quantile")&historical.budget.eq(.001)].iloc[0]
    strong_events=historical_events[historical_events.model.eq("global_std")&historical_events.policy.eq("rolling_quantile")&historical_events.budget.eq(.001)]
    logistic=historical[historical.model.eq("logistic_regression")&historical.policy.eq("fixed")&historical.budget.eq(.001)].iloc[0]
    logistic_events=historical_events[historical_events.model.eq("logistic_regression")&historical_events.policy.eq("fixed")&historical_events.budget.eq(.001)]
    checks=[];changes=[]
    for row in mission.itertuples():
        candidate=unique[unique.model.eq(row.model)&unique.policy.eq(row.policy)&unique.budget.eq(row.budget)]
        controls=[("ridge_history_fixed",mission[mission.model.eq("ridge_history")&mission.policy.eq("fixed")&mission.budget.eq(row.budget)].iloc[0],
            unique[unique.model.eq("ridge_history")&unique.policy.eq("fixed")&unique.budget.eq(row.budget)])]
        if row.budget==.001:controls.extend([("strong_std_rolling",strong,strong_events),("historical_logistic_fixed",logistic,logistic_events)])
        for name,reference,reference_events in controls:
            paired=event_changes(candidate,reference_events)
            tags=dict(model=row.model,policy=row.policy,budget=row.budget,control=name)
            for key,value in tags.items():paired[key]=value
            changes.append(paired)
            lost=paired[paired.category.eq("Anomaly")&paired.transition.eq("lost")].event_id.tolist()
            gained=paired[paired.category.eq("Anomaly")&paired.transition.eq("gained")].event_id.tolist()
            passed=bool(not lost and row.window_fpr<=reference.window_fpr and
                row.false_episodes_per_channel_day<=reference.false_episodes_per_channel_day and row.rare_hit<=reference.rare_hit)
            if name=="ridge_history_fixed":passed=bool(passed and row.window_fpr<reference.window_fpr and row.false_episodes_per_channel_day<reference.false_episodes_per_channel_day)
            checks.append(dict(**tags,lost_count=len(lost),gained_count=len(gained),lost_events=";".join(lost),gained_events=";".join(gained),
                fpr_change=float(row.window_fpr-reference.window_fpr),false_episode_change=float(row.false_episodes_per_channel_day-reference.false_episodes_per_channel_day),
                rare_hit_change=int(row.rare_hit-reference.rare_hit),joint_gate=passed))
    pd.DataFrame(checks).to_csv(OUT/"candidate_checks.csv",index=False)
    pd.concat(changes).to_csv(OUT/"event_changes.csv",index=False)
    save_json(OUT/"assessment.json",dict(status="completed",deployed=False,primary="ridge_full fixed .001",
        scope="Sequential exploratory normal-relation control after observing neural pilot behavior; deterministic single fit per channel, no seed SD or confirmatory claim.",
        completed_fits=14,all_working_points=126,primary_checks=[row for row in checks if row["model"]=="ridge_full" and row["policy"]=="fixed" and row["budget"]==.001],
        source_sha256=sha256(Path(__file__)),strong_reference=dict(model="global_std",policy="rolling_quantile",budget=.001,
            anomaly_hit=int(strong.anomaly_hit),rare_hit=int(strong.rare_hit),window_fpr=float(strong.window_fpr),false_episodes_per_channel_day=float(strong.false_episodes_per_channel_day)),
        audit_coverage="11/11 checked",interpretation_checks=[
            "Simpson: per-channel metrics and task union are separately retained.","Ecological: event recall and window/episode workload remain distinct.",
            "Berkson: selected channels from one mission do not imply general spacecraft transfer.","Collider: no causal adjustment or fault-causation claim.",
            "Base rate: rare-normal triggers and ordinary burden retained; no operational precision extrapolation.",
            "Regression to mean: fixed history/full pair retained, no worst-only selection.","Survivorship: both models on all seven stages required.",
            "Look elsewhere: one alpha, both models and all policies/budgets retained.","Forking paths: sequence after neural observations is explicitly exploratory.",
            "Correlation: conditional predictions model observed relations, not physical causes.","Reverse causality: target current/deviation excluded; past histories and peer current values only."]))
    print("CONDITIONAL MISSION:",flush=True);print(current.round(6).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--stage",choices=("all","development","replay"),default="all")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        grid,_=load_context_grid();register(grid)
        if args.stage in ("all","development"):
            run_stage("development","channel_41",grid)
            save_json(OUT/"development_decision.json",dict(primary="ridge_full fixed .001",parameters_changed=False,
                scope="Both deterministic normal-relation models retained regardless of development outcome"))
        if args.stage in ("all","replay"):
            if not (OUT/"development_decision.json").exists():raise ValueError("Complete development first")
            for number in range(41,47):run_stage("replay",f"channel_{number}",grid)
            aggregate()
    save_json(OUT/"progress.json",dict(status="complete",stage=args.stage,heartbeat_utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":main()
