"""Matched raw / past-reference-normalized MSTF inputs on ESA telemetry.

One reference per target window transforms all 12 historical bins, avoiding
artificial changes inside windows crossing a daily reference update.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import hashlib
import json
import pickle
import time
from datetime import datetime,timezone

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from esa_audit import CALIBRATION_START,TEST_START,ESA_DATA,load_events
from esa_experiment import (BUDGETS,CADENCE,FEATURES,LOOKBACK,event_evaluation,fit_examples,
                           load_channel,window_features,window_tensors,threshold_for_nominal_budget)
from esa_rolling import daily_thresholds
from esa_adaptation import SETTINGS,past_reference,save_json
from mstf import MSTF
from opssat import ROOT


OUT=ROOT/"outputs/esa_input_adaptation"
MODES=("raw_matched","causal_normalized")


def normalize_statistics(frame,reference,anchor):
    daily=reference.loc[frame.index.normalize()]
    center,scale=daily.center.to_numpy(),daily.scale.to_numpy()
    ratio=anchor[1]/scale
    result=frame.copy()
    for name in ("last","min","max"):
        result[name]=(frame[name].to_numpy()-center)*ratio+anchor[0]
    for name in ("span","change","range_1h","change_1h"):
        result[name]=frame[name].to_numpy()*ratio
    return result


def normalized_tensors(frame,bins,scaling,statistics,reference,anchor):
    """Use the same target-day affine transform for every bin of a window."""
    positions=bins.index.get_indexer(frame.index)
    if (positions<LOOKBACK-1).any():raise ValueError("Incomplete historical window")
    windows=positions[:,None]-np.arange(LOOKBACK-1,-1,-1)
    last,low,high=(bins[name].to_numpy()[windows] for name in ("last","min","max"))
    valid=np.isfinite(last)
    daily=reference.loc[frame.index.normalize()]
    ratio=anchor[1]/daily.scale.to_numpy()[:,None]
    center=daily.center.to_numpy()[:,None]
    last=(last-center)*ratio+anchor[0]
    low=(low-center)*ratio+anchor[0]; high=(high-center)*ratio+anchor[0]
    oldest=last[np.arange(len(last)),valid.argmax(axis=1),None]
    peaks=np.where(abs(high-last)>abs(low-last),high-last,low-last)
    values=np.stack([last-scaling[0],last-oldest,peaks],axis=1)/scaling[1]
    values=np.where(valid[:,None,:],values,0)
    signal=np.concatenate([np.sign(values)*np.log1p(abs(values)),valid[:,None]],axis=1)
    stat=statistics.transform(frame[FEATURES].fillna(0))
    return torch.tensor(signal,dtype=torch.float32),torch.tensor(stat,dtype=torch.float32)


def encode(frame,bins,pre,reference,mode):
    if mode=="raw_matched":return window_tensors(frame,bins,pre["scaling"],pre["statistics"])
    return normalized_tensors(frame,bins,pre["scaling"],pre["statistics"],reference,pre["anchor"])


def fit_and_score(training,calibration,test,bins,reference,anchor,mode,directory,device):
    torch.use_deterministic_algorithms(True);torch.set_num_threads(3);torch.manual_seed(42)
    nominal=training.loc[~training.anomaly,"last"]
    scale=float(nominal.quantile(.75)-nominal.quantile(.25)) or float(nominal.std())
    if not np.isfinite(scale) or scale<=0:raise ValueError("Degenerate fitting scale")
    transform=QuantileTransformer(n_quantiles=min(256,len(training)),output_distribution="normal",random_state=42)
    transform.fit(training[FEATURES].fillna(0))
    pre=dict(scaling=(float(nominal.median()),scale),statistics=transform,anchor=anchor,mode=mode)
    sequence,stat=encode(training,bins[0],pre,reference,mode)
    target=torch.tensor(training.anomaly.to_numpy(),dtype=torch.float32)
    loader=DataLoader(TensorDataset(sequence,stat,target),batch_size=256,shuffle=True)
    model=MSTF(len(FEATURES),"mstf").to(device)
    weight=min(20.,float((len(target)-target.sum())/target.sum()))
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight],dtype=torch.float32,device=device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    losses=[];started=time.perf_counter()
    for epoch in range(12):
        model.train();total=0.
        for x,s,y in loader:
            if time.perf_counter()-started>1800:raise TimeoutError("ESA input fit exceeded 30 minutes")
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x.to(device),s.to(device)),y.to(device))
            if not torch.isfinite(loss):raise ValueError("Non-finite input-adaptation loss")
            loss.backward();optimizer.step();total+=float(loss.detach())*len(y)
        losses.append(dict(epoch=epoch+1,loss=total/len(target)))
        save_json(OUT/"progress.json",dict(run=str(directory),mode=mode,epoch=epoch+1,
                    heartbeat_utc=datetime.now(timezone.utc).isoformat()))
    model.eval();scores=[]
    with torch.no_grad():
        for frame,partition in ((calibration,bins[1]),(test,bins[2])):
            chunks=[]
            for start in range(0,len(frame),4096):
                x,s=encode(frame.iloc[start:start+4096],partition,pre,reference,mode)
                chunks.append(model(x.to(device),s.to(device)).cpu().numpy())
            output=np.concatenate(chunks)
            if not np.isfinite(output).all():raise ValueError("Non-finite adapted scores")
            scores.append(output)
    torch.save({key:value.detach().cpu() for key,value in model.state_dict().items()},directory/f"{mode}_weights.pt")
    (directory/f"{mode}_preprocessing.pkl").write_bytes(pickle.dumps(pre))
    pd.DataFrame(losses).to_csv(directory/f"{mode}_loss.csv",index=False)
    return scores


def run_channel(channel,development,device):
    directory=OUT/("development" if development else "replay")/channel
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/"complete.json").exists():
        manifest=json.loads((directory/"complete.json").read_text(encoding="utf-8"))
        for filename,expected in manifest["sha256"].items():
            if hashlib.sha256((directory/filename).read_bytes()).hexdigest()!=expected:raise ValueError("Changed input-adaptation artifact")
        return directory
    fit_end=pd.Timestamp("2005-01-01",tz="UTC") if development else CALIBRATION_START
    cal_end=pd.Timestamp("2005-05-01",tz="UTC") if development else TEST_START
    end=CALIBRATION_START if development else pd.Timestamp.max.tz_localize("UTC")
    events=load_events(ESA_DATA);events=events[events.Channel.eq(channel)]
    raw=load_channel(ESA_DATA,channel)
    frames=[];bins=[]
    for values,boundary in ((raw[raw.index<fit_end],fit_end),
        (raw[(raw.index>=fit_end)&(raw.index<cal_end)],cal_end),(raw[(raw.index>=cal_end)&(raw.index<end)],end)):
        frame,partition=window_features(values,events);frames.append(frame[frame.index<boundary]);bins.append(partition)
    del raw
    fit,calibration,test=frames
    warmup_end=fit.index.min().normalize()+pd.Timedelta(days=365)
    prefix=fit.loc[fit.index<warmup_end,"last"]
    anchor=(float(prefix.median()),float(prefix.quantile(.75)-prefix.quantile(.25)))
    if anchor[1]<=0:raise ValueError("Warm-up prefix has no scale")
    training=fit_examples(fit[fit.index>=warmup_end+LOOKBACK*CADENCE],events,42)
    history=pd.concat([frame["last"] for frame in frames])
    target_index=pd.DatetimeIndex(sorted(set(training.index.normalize())|set(calibration.index.normalize())|set(test.index.normalize())))
    reference=past_reference(history,target_index,anchor[0],anchor[1],mode="unfiltered",settings=SETTINGS)
    reference.to_parquet(directory/"daily_references.parquet")
    arrays={}
    for mode in MODES:
        adjusted=[frame if mode=="raw_matched" else normalize_statistics(frame,reference,anchor)
                  for frame in (training,calibration,test)]
        pair=fit_and_score(*adjusted,bins,reference,anchor,mode,directory,device)
        arrays.update({f"{mode}_{part}":array for part,array in zip(("calibration","evaluation"),pair)})
    np.savez_compressed(directory/"scores.npz",**arrays)
    training.to_parquet(directory/"fitting_examples.parquet"); calibration.to_parquet(directory/"calibration.parquet")
    test.to_parquet(directory/"evaluation.parquet")
    evaluated_events=events[events.StartTime.ge(cal_end)&events.StartTime.lt(end)]
    evaluated_events.to_parquet(directory/"events.parquet")
    evaluate(directory,arrays,calibration,test,evaluated_events)
    files=[path.name for path in directory.iterdir() if path.is_file()]
    save_json(directory/"complete.json",dict(channel=channel,development=development,device=device,
        warmup_end=warmup_end,anchor=anchor,training_examples=len(training),positive_examples=int(training.anomaly.sum()),
        fit_end=fit_end,calibration_end=cal_end,evaluation_end=end,
        sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in files}))
    print(f"Completed {'development' if development else 'replay'} {channel}",flush=True)
    return directory


def evaluate(directory,arrays,calibration,test,events):
    records=[];matched=[];monthly=[]
    normal=~calibration.anomaly.to_numpy()
    for mode in MODES:
        cal_score=arrays[f"{mode}_calibration"];test_score=arrays[f"{mode}_evaluation"]
        history=pd.Series(np.r_[cal_score,test_score],index=calibration.index.append(test.index))
        for budget in BUDGETS:
            thresholds=daily_thresholds(history,test.index,cal_score[normal],budget)
            for policy in ("fixed","rolling_quantile","rolling_median_shift"):
                alerts=test_score>thresholds.loc[test.index.normalize(),policy].to_numpy()
                result,events_table=event_evaluation(test,alerts,events)
                tags=dict(model=mode,policy=policy,budget=budget)
                alert_index=test.index[alerts]
                ids=pd.Series(alert_index).diff().ne(CADENCE).cumsum()
                lengths=pd.Series(np.ones(len(ids)),index=ids).groupby(level=0).sum()*5
                ordinary=(~test.anomaly & ~test.rare).to_numpy()
                records.append(dict(**tags,calibration_fpr=float((cal_score[normal]>thresholds.fixed.iloc[0]).mean()),
                    alert_duty=float(alerts.mean()),ordinary_window_fpr=float(alerts[ordinary].mean()),
                    ordinary_alert_hours=float((alerts & ordinary).sum()/12),
                    maximum_alert_episode_minutes=float(lengths.max()) if len(lengths) else 0.,**result))
                matched.append(events_table.assign(**tags))
                group=pd.Series(alerts[ordinary],index=test.index[ordinary]).resample("MS").agg(ordinary_windows="size",ordinary_fpr="mean")
                monthly.append(group.assign(**tags))
    pd.DataFrame(records).to_csv(directory/"policy_metrics.csv",index=False)
    pd.concat(matched).to_csv(directory/"event_predictions.csv",index=False)
    pd.concat(monthly).to_csv(directory/"monthly_fpr.csv",index_label="month")
    print(pd.DataFrame(records).query("budget==.001")[["model","policy","anomaly_hit","rare_hit","window_fpr","false_episodes_per_valid_day"]].round(6).to_string(index=False),flush=True)


def aggregate():
    metrics=[];events=[]
    for number in range(41,47):
        directory=OUT/f"replay/channel_{number}"
        metrics.append(pd.read_csv(directory/"policy_metrics.csv").assign(channel=f"channel_{number}"))
        events.append(pd.read_csv(directory/"event_predictions.csv").assign(channel=f"channel_{number}"))
    rows=pd.concat(metrics);matches=pd.concat(events);keys=["model","policy","budget"]
    unique=matches.groupby(keys+["category","event_id"]).agg(detected=("detected","any"),covered=("has_valid_window","any")).reset_index()
    rows["alert_windows"]=rows.alert_duty*rows.valid_windows
    summary=rows.groupby(keys).agg(valid_windows=("valid_windows","sum"),normal_windows=("normal_windows","sum"),
        false_positive_windows=("false_positive_windows","sum"),false_alert_episodes=("false_alert_episodes","sum"),
        ordinary_alert_hours=("ordinary_alert_hours","sum"),alert_windows=("alert_windows","sum"),
        maximum_alert_episode_minutes=("maximum_alert_episode_minutes","max")).reset_index()
    summary["window_fpr"]=summary.false_positive_windows/summary.normal_windows
    summary["alert_duty"]=summary.alert_windows/summary.valid_windows
    summary["false_episodes_per_channel_day"]=summary.false_alert_episodes/(summary.valid_windows/288)
    for category,prefix in (("Anomaly","anomaly"),("Rare Event","rare")):
        subset=unique[unique.category.eq(category)].groupby(keys).agg(**{prefix+"_events":("event_id","size"),prefix+"_hit":("detected","sum")}).reset_index()
        summary=summary.merge(subset,on=keys,validate="one_to_one")
    rows.to_csv(OUT/"channel_metrics.csv",index=False);unique.to_csv(OUT/"unique_events.csv",index=False)
    summary.to_csv(OUT/"group_metrics.csv",index=False)
    print("MISSION INPUT NORMALIZATION:",flush=True)
    print(summary.query("budget==.001").round(6).to_string(index=False),flush=True)


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    names=["esa_input_adaptation.py","esa_adaptation.py","esa_experiment.py","esa_rolling.py","mstf.py"]
    plan=dict(reference_mode="unfiltered",reference_settings=SETTINGS,warmup_days=365,
        target_coordinate="Unlabelled prefix median/IQR; no post-prefix fitting data used to initialize references.",
        window_transform="One target-day reference for all 12 bins; amplitude/peaks/changes/statistics transformed consistently; count/coverage unchanged.",
        modes=MODES,seed=42,device="cpu",epochs=12,model="Unmodified original ESA MSTF",
        paired_control="Same selected fitting timestamps after warm-up; original raw inputs vs normalized inputs; separate fitting-only quantile transforms.",
        primary="causal_normalized fixed threshold at .001; all budgets and original rolling policies reported",
        development=dict(channel=41,fit_end="2005-01-01",calibration_end="2005-05-01",evaluation_end="2006-10-01"),
        replay=dict(channels=[41,42,43,44,45,46],fit_end="2006-10-01",calibration_end="2007-01-01"),
        promotion="No lost raw-matched fixed unique anomaly; lower window FPR and false episodes, no extra rare-event hits; separately compare full-period original and stronger std rolling.",
        scope="Follow-up exploratory replay after earlier adaptation failed, not untouched official testing. One seed.",
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names})
    path=OUT/"plan.json"
    if path.exists():
        previous=json.loads(path.read_text(encoding="utf-8"));previous.pop("created_utc",None)
        if previous!=json.loads(json.dumps(plan)):raise ValueError("Input-adaptation frozen protocol changed")
    else:save_json(path,dict(plan,created_utc=datetime.now(timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--stage",choices=("all","development","replay"),default="all")
    args=parser.parse_args();register()
    if args.stage in ("all","development"):
        directory=run_channel("channel_41",True,"cpu")
        save_json(OUT/"development_decision.json",dict(candidate="causal_normalized",changed_parameters=False,
                  metrics_sha256=hashlib.sha256((directory/"policy_metrics.csv").read_bytes()).hexdigest()))
    if args.stage in ("all","replay"):
        if not (OUT/"development_decision.json").exists():raise ValueError("Develop before replay")
        for number in range(41,47):run_channel(f"channel_{number}",False,"cpu")
        aggregate()
    save_json(OUT/"progress.json",dict(status="complete",stage=args.stage,heartbeat_utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":main()
