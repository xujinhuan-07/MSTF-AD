"""Review the predeclared causal input-normalization candidate and all controls."""

import hashlib
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from esa_audit import CALIBRATION_START,TEST_START,ESA_DATA,load_events
from esa_experiment import FEATURES,load_channel,window_features,positions,threshold_for_nominal_budget
from esa_adaptation import save_json
from esa_input_adaptation import OUT,MODES,encode,normalize_statistics
from mstf import MSTF
from opssat import ROOT


def reproduce():
    directory=OUT/"replay/channel_41"
    cal=pd.read_parquet(directory/"calibration.parquet")
    raw=load_channel(ESA_DATA,"channel_41")
    events=load_events(ESA_DATA);events=events[events.Channel.eq("channel_41")]
    _,bins=window_features(raw[(raw.index>=CALIBRATION_START)&(raw.index<TEST_START)],events)
    del raw
    ref=pd.read_parquet(directory/"daily_references.parquet")
    scores=np.load(directory/"scores.npz");rows=np.unique(np.linspace(0,len(cal)-1,64,dtype=int))
    checks=[];torch.set_num_threads(3)
    for mode in MODES:
        pre=pickle.loads((directory/f"{mode}_preprocessing.pkl").read_bytes())
        frame=cal.iloc[rows] if mode=="raw_matched" else normalize_statistics(cal.iloc[rows],ref,pre["anchor"])
        a,b=encode(frame,bins,pre,ref,mode)
        model=MSTF(len(FEATURES),"mstf");model.load_state_dict(torch.load(directory/f"{mode}_weights.pt",map_location="cpu"));model.eval()
        with torch.no_grad():actual=model(a,b).numpy()
        expected=scores[f"{mode}_calibration"][rows]
        np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-5)
        checks.append(dict(mode=mode,samples=len(rows),maximum_absolute_error=float(np.max(abs(actual-expected)))))
    return checks


def main():
    group=pd.read_csv(OUT/"group_metrics.csv");unique=pd.read_csv(OUT/"unique_events.csv")
    primary=group[group.budget.eq(.001)]
    old_group=pd.read_csv(OUT.parent/"esa_adaptation/group_metrics_reviewed.csv")
    old_unique=pd.read_csv(OUT.parent/"esa_adaptation/unique_events.csv")
    controls=[("raw_matched_fixed",primary[primary.model.eq("raw_matched")&primary.policy.eq("fixed")].iloc[0],unique),
              ("full_period_cpu_mstf_fixed",old_group[old_group.model.eq("mstf")&old_group.policy.eq("fixed")&old_group.budget.eq(.001)].iloc[0],old_unique),
              ("strong_std_rolling",old_group[old_group.model.eq("global_std")&old_group.policy.eq("rolling_quantile")&old_group.budget.eq(.001)].iloc[0],old_unique)]
    comparisons=[]
    for row in primary.itertuples():
        hits=set(unique.loc[unique.model.eq(row.model)&unique.policy.eq(row.policy)&unique.budget.eq(.001)&unique.category.eq("Anomaly")&unique.detected,"event_id"])
        for name,control,event_table in controls:
            base_hits=set(event_table.loc[event_table.model.eq(control.model)&event_table.policy.eq(control.policy)&event_table.budget.eq(.001)&event_table.category.eq("Anomaly")&event_table.detected,"event_id"])
            lost=sorted(base_hits-hits);gained=sorted(hits-base_hits)
            passes=bool(not lost and row.window_fpr<control.window_fpr and
                row.false_episodes_per_channel_day<control.false_episodes_per_channel_day and row.rare_hit<=control.rare_hit)
            comparisons.append(dict(model=row.model,policy=row.policy,control=name,lost_count=len(lost),gained_count=len(gained),
                lost_events=";".join(lost),gained_events=";".join(gained),
                fpr_change=float(row.window_fpr-control.window_fpr),
                false_episodes_per_channel_day_change=float(row.false_episodes_per_channel_day-control.false_episodes_per_channel_day),
                rare_hit_change=int(row.rare_hit-control.rare_hit),alert_duty_change=float(row.alert_duty-control.alert_duty),passes_joint_gate=passes))
    pd.DataFrame(comparisons).to_csv(OUT/"candidate_checks.csv",index=False)
    plan=json.loads((OUT/"plan.json").read_text(encoding="utf-8"))
    source_checks=[]
    for filename,expected in plan["source_sha256"].items():
        actual=hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
        if actual!=expected:raise ValueError(f"Frozen source changed: {filename}")
        source_checks.append(dict(source=filename,matches=True))
    artifact_checks=[]
    for directory in [OUT/"development/channel_41"]+[OUT/f"replay/channel_{number}" for number in range(41,47)]:
        manifest=json.loads((directory/"complete.json").read_text(encoding="utf-8"))
        for filename,expected in manifest["sha256"].items():
            if hashlib.sha256((directory/filename).read_bytes()).hexdigest()!=expected:raise ValueError(f"Changed artifact {directory}/{filename}")
        metrics=pd.read_csv(directory/"policy_metrics.csv")
        if not metrics.calibration_fpr.le(metrics.budget+1e-12).all():raise ValueError("Empirical calibration budget failed")
        artifact_checks.append(dict(run=str(directory),verified_files=len(manifest["sha256"]),calibration_budgets=True))
    reproduced=reproduce()
    background=event_background_diagnostics()
    background.to_csv(OUT/"event_background_diagnostics.csv",index=False)
    plot(primary,controls[2][1])
    gate=[row for row in comparisons if row["model"]=="causal_normalized" and row["policy"]=="fixed"]
    std_events=old_unique[old_unique.model.eq("global_std")&old_unique.budget.eq(.001)&old_unique.category.eq("Anomaly")]
    std_fixed=set(std_events.loc[std_events.policy.eq("fixed")&std_events.detected,"event_id"])
    std_rolling=set(std_events.loc[std_events.policy.eq("rolling_quantile")&std_events.detected,"event_id"])
    all_anomalies=set(std_events.event_id)
    std_fixed_row=old_group[old_group.model.eq("global_std")&old_group.policy.eq("fixed")&old_group.budget.eq(.001)].iloc[0]
    strong=controls[2][1]
    recommendation=dict(model="global_std",policy="rolling_quantile",calibration_budget=.001,
        detected_events=len(std_rolling),total_events=len(all_anomalies),
        retains_same_events_as_own_fixed=std_fixed==std_rolling,
        lost_vs_own_fixed=sorted(std_fixed-std_rolling),gained_vs_own_fixed=sorted(std_rolling-std_fixed),
        missed_event_ids=sorted(all_anomalies-std_rolling),
        false_episodes_per_channel_day=float(strong.false_episodes_per_channel_day),
        window_fpr=float(strong.window_fpr),rare_events_alerted=int(strong.rare_hit),
        false_episode_reduction_vs_own_fixed=float(1-strong.false_episodes_per_channel_day/std_fixed_row.false_episodes_per_channel_day),
        scope="Best established engineering operating point among evaluated approaches; additional single-mission evidence, no neural-method attribution or future-error guarantee.")
    save_json(OUT/"assessment.json",dict(status="completed",deployed=False,
        scope=plan["scope"],primary_candidate="causal_normalized / fixed / .001",candidate_checks=gate,
        all_comparisons="candidate_checks.csv",source_checks=source_checks,artifact_checks=artifact_checks,
        recommended_engineering_operating_point=recommendation,
        saved_weight_reproduction=reproduced,
        audit_coverage="11/11 checked",interpretation_checks=[
            "Simpson: per-channel metrics retained; mission union is not uniform channel improvement.",
            "Ecological: event recall, window false alarms and workload reported as different quantities.",
            "Berkson: six selected channels from one mission do not establish arbitrary spacecraft transfer.",
            "Collider: no causal-covariate adjustment; no causal fault diagnosis claimed.",
            "Base rate: rare normals separately counted, ordinary hours and alert duty retained.",
            "Regression to mean: raw and normalized models share fitting timestamps and CPU seed; no worst-only selection.",
            "Survivorship: all seven runs and both input modes required; no failed run suppression.",
            "Look elsewhere: only one normalization candidate; original three policies all retained; no p-values.",
            "Forking paths: this is a disclosed follow-up after failed adaptation; official data previously inspected.",
            "Correlation: deterministic input intervention compares implementations, not causes of physical failures.",
            "Reverse causality: references use unlabelled history; no current/future test labels used for adaptation."
        ]))
    print(pd.DataFrame(comparisons).to_string(index=False));print("Reproduction:",reproduced)


def event_background_diagnostics():
    """Describe whether event hits occurred amid already-active normal alarms.

    This is evaluation-only; it does not alter hits or nominate a new rule.
    """
    rows=[]
    for number in range(41,47):
        directory=OUT/f"replay/channel_{number}"
        old=OUT.parent/f"esa_adaptation/replay/channel_{number}"
        frame=pd.read_parquet(directory/"evaluation.parquet")
        calibration=pd.read_parquet(directory/"calibration.parquet")
        events=pd.read_parquet(directory/"events.parquet")
        arrays=np.load(directory/"scores.npz");original=np.load(old/"scores.npz")
        normal=~calibration.anomaly.to_numpy()
        decisions={}
        for mode in MODES:
            threshold=threshold_for_nominal_budget(arrays[f"{mode}_calibration"][normal],.001)
            decisions[mode+"_fixed"]=arrays[f"{mode}_evaluation"]>threshold
        threshold=threshold_for_nominal_budget(original["mstf_calibration"][normal],.001)
        decisions["full_period_cpu_mstf_fixed"]=original["mstf_evaluation"]>threshold
        daily=pd.read_parquet(old/"daily_thresholds.parquet")
        daily=daily[daily.model.eq("global_std")&daily.budget.eq(.001)]
        decisions["strong_std_rolling"]=original["global_std_evaluation"]>daily.loc[frame.index.normalize(),"rolling_quantile"].to_numpy()
        ordinary=(~frame.anomaly & ~frame.rare).to_numpy()
        for event_id,intervals in events[events.Category.eq("Anomaly")].groupby("ID"):
            onset=intervals.StartTime.min()
            before=((frame.index>=onset-pd.Timedelta(hours=24))&(frame.index<onset))&ordinary
            event_bins=np.zeros(len(frame),dtype=bool)
            for interval in intervals.itertuples(index=False):event_bins[positions(frame.index,interval)]=True
            for model,alerts in decisions.items():
                rows.append(dict(channel=f"channel_{number}",event_id=event_id,model=model,
                    event_detected=bool(alerts[event_bins].any()),event_valid_windows=int(event_bins.sum()),
                    pre24h_ordinary_windows=int(before.sum()),
                    pre24h_ordinary_alert_fraction=float(alerts[before].mean()) if before.any() else None))
    return pd.DataFrame(rows)


def plot(primary,strong):
    rows=pd.concat([primary,pd.DataFrame([strong])],ignore_index=True)
    labels=[f"{row.model} / {row.policy}" for row in rows.itertuples()]
    fig,axes=plt.subplots(1,3,figsize=(14,5),sharey=True,constrained_layout=True)
    colors=["#64748b" if name.startswith("raw") else "#087f8c" for name in rows.model];colors[-1]="#b27648"
    for ax,field,title,factor in zip(axes,["anomaly_hit","window_fpr","false_episodes_per_channel_day"],
        ["Unique anomaly events (of 29)","Normal-window FPR (%)","False episodes / valid channel-day"],[1,100,1]):
        values=rows[field]*factor;bars=ax.barh(np.arange(len(rows)),values,color=colors)
        ax.bar_label(bars,fmt="%.3f" if field!="anomaly_hit" else "%.0f",padding=3,fontsize=8)
        ax.set(xlabel=title,xlim=(0,values.max()*1.2));ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_yticks(range(len(rows)),labels=labels);axes[0].invert_yaxis()
    fig.suptitle("Past-only input normalization: matched CPU controls and strong conventional baseline",fontsize=12)
    fig.savefig(OUT/"input_adaptation_comparison.png",dpi=180);plt.close(fig)


if __name__=="__main__":main()
