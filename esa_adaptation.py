"""Past-only guarded raw references and explicitly labelled hybrid ESA systems.

Development uses channel 41 before the official calibration period. All official
test replays are exploratory additions to previously inspected mission data.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from esa_audit import CALIBRATION_START, TEST_START, ESA_DATA, load_events
from esa_experiment import (BUDGETS, CADENCE, FEATURES, calculate_scores, event_evaluation,
                            load_channel, threshold_for_nominal_budget, window_features,
                            window_tensors)
from esa_rolling import daily_thresholds
from esa_compare import summarize_group
from mstf import MSTF
from opssat import ROOT


OUT = ROOT / "outputs/esa_adaptation"
SETTINGS = dict(history_days=30, lag_days=1, min_history_windows=2016,
                guard_width_iqr=6., max_center_step_iqr=.25,
                scale_ratio_lower=.95, scale_ratio_upper=1.05,
                scale_floor_training_iqr=.1, scale_ceiling_training_iqr=10.)
REFERENCE_MODES = ("unfiltered", "guarded")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def past_reference(history, target_index, center, scale, mode="guarded", settings=None):
    """Daily reference never uses targets, labels, or observations from the last day.

    The only external inputs are fitting-period reference parameters and an
    ordered unlabelled last-value history. High residuals are quarantined from
    guarded updates; missing history retains the previous accepted reference.
    """
    settings = SETTINGS if settings is None else settings
    if mode not in REFERENCE_MODES or scale <= 0 or not np.isfinite([center, scale]).all():
        raise ValueError("Invalid reference initialization")
    if not history.index.is_monotonic_increasing or history.index.has_duplicates:
        raise ValueError("Reference observations must have unique sorted timestamps")
    if not np.isfinite(history.to_numpy()).all():
        raise ValueError("Reference observations must be finite")
    days = target_index.normalize().unique().sort_values()
    lower = history.index.searchsorted(days-pd.Timedelta(days=settings["lag_days"]+settings["history_days"]))
    upper = history.index.searchsorted(days-pd.Timedelta(days=settings["lag_days"]))
    values = history.to_numpy()
    current_center, current_scale = float(center), float(scale)
    records = []
    for day, left, right in zip(days, lower, upper):
        past = values[left:right]
        accepted = np.ones(len(past), dtype=bool)
        if mode == "guarded":
            accepted = abs(past-current_center) <= settings["guard_width_iqr"]*current_scale
        clean = past[accepted]
        enough = len(clean) >= settings["min_history_windows"]
        if enough:
            proposal_center = float(np.median(clean))
            proposal_scale = float(np.quantile(clean,.75)-np.quantile(clean,.25))
            proposal_scale = np.clip(proposal_scale, scale*settings["scale_floor_training_iqr"],
                                     scale*settings["scale_ceiling_training_iqr"])
            if mode == "guarded":
                bound = settings["max_center_step_iqr"]*current_scale
                current_center += float(np.clip(proposal_center-current_center,-bound,bound))
                current_scale = float(np.clip(proposal_scale,
                    current_scale*settings["scale_ratio_lower"],current_scale*settings["scale_ratio_upper"]))
            else:
                current_center, current_scale = proposal_center, float(proposal_scale)
        records.append(dict(day=day, center=current_center, scale=current_scale,
                            history_windows=len(past), accepted_windows=len(clean), fallback=not enough,
                            history_end_exclusive=day-pd.Timedelta(days=settings["lag_days"])))
    return pd.DataFrame(records).set_index("day")


def residual_scores(frame, reference):
    daily = reference.loc[frame.index.normalize()]
    center, scale = daily.center.to_numpy(), daily.scale.to_numpy()
    return np.maximum(abs(frame["max"].to_numpy()-center),abs(frame["min"].to_numpy()-center))/scale


def fusion_cached(training, calibration, test, bins, seed, device, directory):
    """Original ESA training recipe, with full artifacts and bounded CPU threads."""
    torch.use_deterministic_algorithms(True); torch.manual_seed(seed); torch.set_num_threads(3)
    nominal = training.loc[~training.anomaly,"last"]
    scale = float(nominal.quantile(.75)-nominal.quantile(.25)) or float(nominal.std())
    scaling = (float(nominal.median()),scale)
    transform = QuantileTransformer(n_quantiles=min(256,len(training)),output_distribution="normal",random_state=seed)
    transform.fit(training[FEATURES].fillna(0))
    x, stat = window_tensors(training,bins[0],scaling,transform)
    target = torch.tensor(training.anomaly.to_numpy(),dtype=torch.float32)
    loader = DataLoader(TensorDataset(x,stat,target),batch_size=256,shuffle=True)
    model = MSTF(len(FEATURES),"mstf").to(device)
    weight = min(20.,float((len(target)-target.sum())/target.sum()))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight],dtype=torch.float32,device=device))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    losses = []; started = time.perf_counter()
    for epoch in range(12):
        model.train(); total = 0.
        for sequence,features,y in loader:
            if time.perf_counter()-started > 1800: raise TimeoutError("ESA neural fitting exceeded 30 minutes")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(sequence.to(device),features.to(device)),y.to(device))
            if not torch.isfinite(loss): raise ValueError("Non-finite ESA training loss")
            loss.backward(); optimizer.step(); total += float(loss.detach())*len(y)
        losses.append(dict(epoch=epoch+1,loss=total/len(target)))
        save_json(OUT/"progress.json",dict(stage="neural_training",run=str(directory),epoch=epoch+1,
                   heartbeat_utc=datetime.now(timezone.utc).isoformat()))
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},directory/"mstf_weights.pt")
    pd.DataFrame(losses).to_csv(directory/"mstf_training_loss.csv",index=False)
    import pickle
    (directory/"mstf_preprocessing.pkl").write_bytes(pickle.dumps(dict(scaling=scaling,statistics=transform)))
    model.eval(); arrays=[]
    with torch.no_grad():
        for frame,partition in [(calibration,bins[1]),(test,bins[2])]:
            chunks=[]
            for start in range(0,len(frame),4096):
                a,b = window_tensors(frame.iloc[start:start+4096],partition,scaling,transform)
                chunks.append(model(a.to(device),b.to(device)).cpu().numpy())
            arrays.append(np.concatenate(chunks))
    return arrays


def build_cache(channel, development, device):
    directory = OUT/("development" if development else "replay")/channel
    if (directory/"scores_complete.json").exists():
        metadata=json.loads((directory/"scores_complete.json").read_text(encoding="utf-8"))
        for filename,expected in metadata["artifacts_sha256"].items():
            if hashlib.sha256((directory/filename).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Changed score cache {directory}/{filename}")
        return directory
    directory.mkdir(parents=True,exist_ok=True)
    fit_end = pd.Timestamp("2005-01-01",tz="UTC") if development else CALIBRATION_START
    cal_end = pd.Timestamp("2005-05-01",tz="UTC") if development else TEST_START
    end = CALIBRATION_START if development else pd.Timestamp.max.tz_localize("UTC")
    events = load_events(ESA_DATA); events=events[events.Channel.eq(channel)]
    raw=load_channel(ESA_DATA,channel)
    pieces=[raw[raw.index<fit_end],raw[(raw.index>=fit_end)&(raw.index<cal_end)],raw[(raw.index>=cal_end)&(raw.index<end)]]
    frames=[]; bins=[]
    for values,boundary in zip(pieces,[fit_end,cal_end,end]):
        frame,partition=window_features(values,events)
        frames.append(frame[frame.index<boundary]); bins.append(partition)
    del raw,pieces
    fit,calibration,test=frames
    scores,training=calculate_scores(fit,calibration,test,events,42)
    scores["mstf"]=fusion_cached(training,calibration,test,bins,42,device,directory)
    normal=training.loc[~training.anomaly,"last"]
    reference=dict(center=float(normal.median()),scale=float(normal.quantile(.75)-normal.quantile(.25)))
    if reference["scale"]<=0: reference["scale"]=float(normal.std())
    # Unlabelled fitting-period history supplies warm-up to calibration; only past rows are queried.
    fit[["last"]].to_parquet(directory/"fitting_history.parquet")
    calibration.to_parquet(directory/"calibration.parquet"); test.to_parquet(directory/"evaluation.parquet")
    training.to_parquet(directory/"fitting_examples.parquet")
    retained=events[events.StartTime.ge(cal_end)&events.StartTime.lt(end)].copy()
    # Exclude annotations with onset before this evaluation partition, preserving existing test convention.
    retained.to_parquet(directory/"events.parquet")
    np.savez_compressed(directory/"scores.npz",**{f"{model}_{part}":array for model,pair in scores.items()
                        for part,array in zip(("calibration","evaluation"),pair)})
    files=["fitting_history.parquet","calibration.parquet","evaluation.parquet","fitting_examples.parquet",
           "events.parquet","scores.npz","mstf_weights.pt","mstf_preprocessing.pkl","mstf_training_loss.csv"]
    save_json(directory/"scores_complete.json",dict(channel=channel,development=development,device=device,
              fit_end=fit_end,calibration_end=cal_end,evaluation_end=end,
              fit_windows=len(fit),calibration_windows=len(calibration),test_windows=len(test),reference=reference,
              artifacts_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in files}))
    print(f"Cached {'development' if development else 'replay'} {channel}: {len(test):,} evaluation windows",flush=True)
    return directory


def evaluate(directory, reference_modes):
    calibration=pd.read_parquet(directory/"calibration.parquet"); test=pd.read_parquet(directory/"evaluation.parquet")
    events=pd.read_parquet(directory/"events.parquet"); fit_history=pd.read_parquet(directory/"fitting_history.parquet")
    metadata=json.loads((directory/"scores_complete.json").read_text(encoding="utf-8"))
    arrays=np.load(directory/"scores.npz")
    normal=~calibration.anomaly.to_numpy()
    history_index=calibration.index.append(test.index)
    refs={}; references=[]; records=[]; event_rows=[]; monthly=[]
    last_history=pd.concat([fit_history["last"],calibration["last"],test["last"]])
    for mode in reference_modes:
        daily=past_reference(last_history,history_index,**metadata["reference"],mode=mode)
        refs[mode]=(residual_scores(calibration,daily),residual_scores(test,daily))
        references.append(daily.assign(reference_mode=mode))
    daily_rows=[]
    for budget in BUDGETS:
        predictions=[]
        for model in ("global_std","logistic_regression","random_forest","mstf"):
            cal_scores=arrays[f"{model}_calibration"]; test_scores=arrays[f"{model}_evaluation"]
            history=pd.Series(np.r_[cal_scores,test_scores],index=history_index)
            daily=daily_thresholds(history,test.index,cal_scores[normal],budget)
            daily_rows.append(daily.assign(model=model,budget=budget))
            for policy in ("fixed","rolling_quantile","rolling_median_shift"):
                threshold=daily.loc[test.index.normalize(),policy].to_numpy()
                predictions.append((model,policy,test_scores>threshold,cal_scores>daily.fixed.iloc[0]))
        std_cal=arrays["global_std_calibration"]; std_test=arrays["global_std_evaluation"]
        std_daily=daily_thresholds(pd.Series(np.r_[std_cal,std_test],index=history_index),test.index,std_cal[normal],budget)
        std_t=threshold_for_nominal_budget(std_cal[normal],budget)
        mstf_cal=arrays["mstf_calibration"]; mstf_test=arrays["mstf_evaluation"]
        mstf_t=threshold_for_nominal_budget(mstf_cal[normal],budget)
        mstf_scale=float(np.quantile(mstf_cal[normal],.75)-np.quantile(mstf_cal[normal],.25)) or 1.
        for mode,(cal_residual,test_residual) in refs.items():
            residual_t=threshold_for_nominal_budget(cal_residual[normal],budget)
            if residual_t<=0: residual_t=1.
            support_cal=np.minimum(1+(mstf_cal-mstf_t)/mstf_scale,cal_residual/residual_t)
            support_test=np.minimum(1+(mstf_test-mstf_t)/mstf_scale,test_residual/residual_t)
            combined_cal=np.maximum(std_cal/std_t,support_cal)
            combined_test=np.maximum(std_test/std_daily.loc[test.index.normalize(),"rolling_quantile"].to_numpy(),support_test)
            for name,cal_score,test_score in (("local_residual",cal_residual,test_residual),
                    ("mstf_supported",support_cal,support_test),("hybrid_std_mstf",combined_cal,combined_test)):
                threshold=threshold_for_nominal_budget(cal_score[normal],budget)
                predictions.append((name,mode,test_score>threshold,cal_score>threshold))
        for model,policy,alerts,cal_alerts in predictions:
            result,matched=event_evaluation(test,alerts,events)
            tags=dict(model=model,policy=policy,budget=budget)
            alert_index=test.index[alerts]
            episode_ids=pd.Series(alert_index).diff().ne(CADENCE).cumsum()
            lengths=pd.Series(np.ones(len(alert_index)),index=episode_ids).groupby(level=0).sum()*5
            ordinary=(~test.anomaly & ~test.rare).to_numpy()
            burden=dict(alert_duty=float(alerts.mean()),ordinary_window_fpr=float(alerts[ordinary].mean()),
                        ordinary_alert_hours=float((alerts & ordinary).sum()/12),
                        maximum_alert_episode_minutes=float(lengths.max()) if len(lengths) else 0.,
                        median_alert_episode_minutes=float(lengths.median()) if len(lengths) else 0.)
            records.append(dict(**tags,calibration_fpr=float(cal_alerts[normal].mean()),**result,**burden))
            event_rows.append(matched.assign(**tags))
            ordinary_alerts=pd.Series(alerts[ordinary],index=test.index[ordinary])
            month=ordinary_alerts.resample("MS").agg(ordinary_windows="size",ordinary_fpr="mean")
            monthly.append(month.assign(**tags))
    pd.DataFrame(records).to_csv(directory/"policy_metrics.csv",index=False)
    pd.concat(event_rows).to_csv(directory/"event_predictions.csv",index=False)
    pd.concat(references).to_parquet(directory/"daily_references.parquet")
    pd.concat(daily_rows).to_parquet(directory/"daily_thresholds.parquet")
    pd.concat(monthly).to_csv(directory/"monthly_fpr.csv",index_label="month")
    save_json(directory/"evaluation_complete.json",dict(reference_modes=reference_modes,rows=len(records),
               evaluated_utc=datetime.now(timezone.utc).isoformat()))
    print(pd.DataFrame(records).query("budget == .001")[["model","policy","anomaly_hit","rare_hit","window_fpr","false_episodes_per_valid_day"]].round(5).to_string(index=False),flush=True)


def group_results():
    metrics=[]; matches=[]
    for channel in [f"channel_{number}" for number in range(41,47)]:
        directory=OUT/"replay"/channel
        metrics.append(pd.read_csv(directory/"policy_metrics.csv").assign(channel=channel))
        matches.append(pd.read_csv(directory/"event_predictions.csv").assign(channel=channel))
    scores=pd.concat(metrics); events=pd.concat(matches)
    # Generic mission summarizer requires a fixed verdict for every model. The
    # adaptive-only new systems have no meaningful fixed equivalent, so keep
    # unique-event aggregation explicit and avoid invented fixed comparisons.
    keys=["model","policy","budget"]
    unique=events.groupby(keys+["category","event_id"]).agg(detected=("detected","any"),
        covered=("has_valid_window","any"),annotated_channels=("channel","nunique")).reset_index()
    scores["alert_windows"]=scores.alert_duty*scores.valid_windows
    summary=scores.groupby(keys).agg(valid_windows=("valid_windows","sum"),normal_windows=("normal_windows","sum"),
        false_positive_windows=("false_positive_windows","sum"),false_alert_episodes=("false_alert_episodes","sum"),
        ordinary_alert_hours=("ordinary_alert_hours","sum"),alert_windows=("alert_windows","sum"),
        maximum_alert_episode_minutes=("maximum_alert_episode_minutes","max")).reset_index()
    summary["alert_duty"]=summary.alert_windows/summary.valid_windows
    summary["window_fpr"]=summary.false_positive_windows/summary.normal_windows
    summary["false_episodes_per_channel_day"]=summary.false_alert_episodes/(summary.valid_windows/288)
    for category,prefix in (("Anomaly","anomaly"),("Rare Event","rare")):
        rows=unique[unique.category.eq(category)].groupby(keys).agg(**{prefix+"events":("event_id","size"),prefix+"hit":("detected","sum")}).reset_index()
        summary=summary.merge(rows,on=keys,validate="one_to_one")
    summary.to_csv(OUT/"group_metrics.csv",index=False); unique.to_csv(OUT/"unique_events.csv",index=False)
    scores.to_csv(OUT/"channel_metrics.csv",index=False)
    baseline=unique[unique.model.eq("mstf")&unique.policy.eq("fixed")][["budget","category","event_id","detected"]].rename(columns={"detected":"mstf_fixed_detected"})
    transitions=unique.merge(baseline,on=["budget","category","event_id"],validate="many_to_one")
    transitions["lost_vs_mstf_fixed"]=transitions.mstf_fixed_detected & ~transitions.detected
    transitions["gained_vs_mstf_fixed"]=~transitions.mstf_fixed_detected & transitions.detected
    transitions.to_csv(OUT/"event_transitions.csv",index=False)
    print("MISSION RESULTS:",flush=True)
    print(summary.query("budget==.001").round(6).to_string(index=False),flush=True)


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    names=["esa_adaptation.py","esa_experiment.py","esa_rolling.py","esa_audit.py","mstf.py"]
    plan=dict(seed=42,settings=SETTINGS,reference_modes=REFERENCE_MODES,budgets=BUDGETS,
              development=dict(channel="channel_41",fit_end="2005-01-01",calibration_end="2005-05-01",evaluation_end="2006-10-01"),
              replay=dict(channels=[41,42,43,44,45,46],fit_end="2006-10-01",calibration_end="2007-01-01"),
              calibration="Each complete system re-calibrated to the same normal-window budget, including hybrid maxima.",
              selection="Both reference candidates retained. Primary is guarded, regardless of development outcome; no official-test tuning.",
              success="Retain every MSTF-fixed unique anomaly, reduce false episodes and window FPR. Also compare to stronger global_std rolling; do not attribute hybrid success to MSTF alone.",
              scope="Exploratory additional chronological replay on previously inspected ESA data; one seed, not an untouched external test.",
              source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names})
    path=OUT/"plan.json"
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8")); old.pop("created_utc",None)
        if old!=json.loads(json.dumps(plan)): raise ValueError("Frozen ESA adaptation protocol changed")
    else: save_json(path,dict(plan,created_utc=datetime.now(timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--stage",choices=("development","replay","all"),default="all")
    args=parser.parse_args(); register()
    if args.stage in ("development","all"):
        directory=build_cache("channel_41",True,args.device); evaluate(directory,REFERENCE_MODES)
        save_json(OUT/"development_decision.json",dict(primary="guarded",selected_from_official_test=False,
                  decision="Keep both predeclared references; no parameter tuning after development.",
                  metrics_sha256=hashlib.sha256((directory/"policy_metrics.csv").read_bytes()).hexdigest()))
    if args.stage in ("replay","all"):
        if not (OUT/"development_decision.json").exists(): raise ValueError("Complete training-period development before replay")
        for number in range(41,47):
            channel=f"channel_{number}"
            directory=build_cache(channel,False,args.device)
            if not (directory/"evaluation_complete.json").exists(): evaluate(directory,REFERENCE_MODES)
        group_results()
    save_json(OUT/"progress.json",dict(status="complete",stage=args.stage,heartbeat_utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__": main()
