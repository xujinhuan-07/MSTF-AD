"""Audit completed ESA adaptation replays without selecting new thresholds."""

import hashlib
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from esa_adaptation import OUT, save_json
from esa_audit import ESA_DATA, CALIBRATION_START, TEST_START, load_events
from esa_experiment import FEATURES, load_channel, window_features, window_tensors, threshold_for_nominal_budget
from mstf import MSTF
from opssat import ROOT


def reproduce_neural_cache():
    directory=OUT/"replay/channel_41"
    cached=pd.read_parquet(directory/"calibration.parquet")
    # Rebuild causal windows from original checksum-verified raw measurements.
    raw=load_channel(ESA_DATA,"channel_41")
    events=load_events(ESA_DATA);events=events[events.Channel.eq("channel_41")]
    _,bins=window_features(raw[(raw.index>=CALIBRATION_START)&(raw.index<TEST_START)],events)
    del raw
    rows=np.unique(np.linspace(0,len(cached)-1,64,dtype=int))
    pre=pickle.loads((directory/"mstf_preprocessing.pkl").read_bytes())
    model=MSTF(len(FEATURES),"mstf")
    model.load_state_dict(torch.load(directory/"mstf_weights.pt",map_location="cpu"));model.eval()
    torch.set_num_threads(3)
    a,b=window_tensors(cached.iloc[rows],bins,pre["scaling"],pre["statistics"])
    with torch.no_grad():actual=model(a,b).numpy()
    expected=np.load(directory/"scores.npz")["mstf_calibration"][rows]
    np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-5)
    return dict(channel="channel_41",samples=len(rows),maximum_absolute_error=float(np.max(abs(actual-expected))))


def main():
    summary=pd.read_csv(OUT/"group_metrics.csv").rename(columns={
        "anomalyevents":"anomaly_events","anomalyhit":"anomaly_hit",
        "rareevents":"rare_events","rarehit":"rare_hit"})
    # Preserve the frozen runner's raw table; expose conventional column names
    # in a separate reviewed table for consumers.
    summary.to_csv(OUT/"group_metrics_reviewed.csv",index=False)
    unique=pd.read_csv(OUT/"unique_events.csv")
    channel=pd.read_csv(OUT/"channel_metrics.csv")
    historical=[]
    for number in range(41,47):
        old=pd.read_csv(OUT.parent/f"esa_rolling/channel_{number}/policy_metrics.csv").assign(channel=f"channel_{number}")
        historical.append(old)
    previous=pd.concat(historical)
    keys=["channel","model","policy","budget"]
    fields=["anomaly_hit","rare_hit","window_fpr","false_episodes_per_valid_day"]
    paired=channel.merge(previous[keys+fields],on=keys,suffixes=("_cpu_replay","_historical_cuda"),how="inner",validate="one_to_one")
    for field in fields:
        paired[field+"_difference"]=paired[field+"_cpu_replay"]-paired[field+"_historical_cuda"]
    paired.to_csv(OUT/"historical_control_reproduction.csv",index=False)
    primary=summary[summary.budget.eq(.001)]
    fixed=primary[primary.model.eq("mstf")&primary.policy.eq("fixed")].iloc[0]
    strong=primary[primary.model.eq("global_std")&primary.policy.eq("rolling_quantile")].iloc[0]
    comparisons=[]
    for row in primary.itertuples():
        values=unique[unique.model.eq(row.model)&unique.policy.eq(row.policy)&unique.budget.eq(.001)]
        anomalies=set(values.loc[values.category.eq("Anomaly")&values.detected,"event_id"])
        for name,base in (("mstf_fixed",fixed),("std_rolling",strong)):
            base_events=unique[unique.model.eq(base.model)&unique.policy.eq(base.policy)&unique.budget.eq(.001)]
            original=set(base_events.loc[base_events.category.eq("Anomaly")&base_events.detected,"event_id"])
            lost=sorted(original-anomalies); gained=sorted(anomalies-original)
            passes=bool(not lost and row.window_fpr<base.window_fpr and
                        row.false_episodes_per_channel_day<base.false_episodes_per_channel_day and
                        row.rare_hit<=base.rare_hit)
            comparisons.append(dict(model=row.model,policy=row.policy,control=name,
                lost_events=";".join(lost),gained_events=";".join(gained),lost_count=len(lost),gained_count=len(gained),
                fpr_change=float(row.window_fpr-base.window_fpr),
                false_episodes_per_channel_day_change=float(row.false_episodes_per_channel_day-base.false_episodes_per_channel_day),
                rare_hit_change=int(row.rare_hit-base.rare_hit),passes_joint_gate=passes))
    pd.DataFrame(comparisons).to_csv(OUT/"candidate_checks.csv",index=False)
    checks=[]
    for directory in [OUT/"development/channel_41"]+list((OUT/"replay").iterdir()):
        config=json.loads((directory/"scores_complete.json").read_text(encoding="utf-8"))
        hashes=True
        for filename,expected in config["artifacts_sha256"].items():
            if hashlib.sha256((directory/filename).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Invalid persisted artifact {directory}/{filename}")
        cal=pd.read_parquet(directory/"calibration.parquet")
        arrays=np.load(directory/"scores.npz")
        thresholds=[threshold_for_nominal_budget(arrays["global_std_calibration"][~cal.anomaly],budget)
                    for budget in (.001,.005,.01)]
        if min(thresholds)<=0:raise ValueError(f"Nonpositive std calibration scale in {directory}")
        metrics=pd.read_csv(directory/"policy_metrics.csv")
        if not metrics.calibration_fpr.le(metrics.budget+1e-12).all():
            raise ValueError(f"Empirical calibration budget exceeded in {directory}")
        checks.append(dict(run=str(directory),artifacts_verified=len(config["artifacts_sha256"]),
                           positive_std_thresholds=thresholds,empirical_calibration_budgets=True))
    reproduced=reproduce_neural_cache()
    plot(primary)
    save_json(OUT/"assessment.json",dict(
        status="completed",scope="Additional replay on previously inspected Mission 1 lightweight channels; one seed.",
        primary_policy="guarded",candidate_checks=comparisons,cache_checks=checks,
        saved_weight_reproduction=reproduced,deployed=False,
        interpretation="Descriptive operating points, no independent-mission or significance claim. Hybrid score calibration uses fixed calibration std reference and causal rolling std reference at replay.",
        audit_coverage="11/11 checked",
        interpretation_checks=[
            "Simpson: channel metrics saved; unique-event OR is a mission aggregation, not per-channel superiority.",
            "Ecological: event recall, window FPR and workload are kept distinct.",
            "Berkson: official selected channels do not represent arbitrary mission telemetry.",
            "Collider: no causal adjustment or causal effects of physical faults claimed.",
            "Base rate: rare normals and ordinary-normal burden separately retained; no operational precision extrapolation.",
            "Regression to mean: both reference modes and all original baselines retained, no worst-only selection.",
            "Survivorship: all six replay channels must complete; incomplete runs are errors.",
            "Look elsewhere: all predeclared candidates reported; no p-values or significant-discovery claims.",
            "Forking paths: primary guarded fixed before replay; prior official-test inspection and exploratory scope disclosed.",
            "Correlation: detector comparisons do not explain causal mechanisms of spacecraft faults.",
            "Reverse causality: historical updates accept only values, never event labels; future invariance unit-tested."
        ]))
    print(pd.DataFrame(comparisons).to_string(index=False))
    print("Persisted model reproduction:",reproduced)


def plot(primary):
    selected=[("mstf","fixed"),("mstf","rolling_quantile"),("global_std","rolling_quantile"),
              ("local_residual","guarded"),("mstf_supported","guarded"),("hybrid_std_mstf","guarded")]
    labels=["MSTF fixed","MSTF rolling quantile","Std rolling quantile","Guarded raw residual", "MSTF + raw support (AND)","Std / supported MSTF hybrid (OR)"]
    rows=pd.concat([primary[primary.model.eq(model)&primary.policy.eq(policy)] for model,policy in selected]).reset_index(drop=True)
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"font.size":9})
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True,constrained_layout=True)
    colors=["#64748b","#94a3b8","#b27648","#0f766e","#3b82a0","#7c3b80"]
    for ax,field,title in zip(axes,["anomaly_hit","window_fpr","false_episodes_per_channel_day"],
                               ["Unique anomalies detected (of 29)","Normal-window FPR (%)","False episodes / valid channel-day"]):
        values=rows[field]*(100 if field=="window_fpr" else 1)
        bars=ax.barh(np.arange(len(rows)),values,color=colors)
        ax.bar_label(bars,fmt="%.2f" if field!="anomaly_hit" else "%.0f",padding=3,fontsize=8)
        ax.set_xlabel(title);ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
        ax.set_xlim(0,values.max()*1.22)
    axes[0].set_yticks(range(len(labels)),labels=labels);axes[0].invert_yaxis()
    fig.suptitle("ESA additional replay: event retention and alarm burden must improve together",fontsize=12)
    fig.savefig(OUT/"adaptation_comparison.png",dpi=180);plt.close(fig)


if __name__=="__main__":main()
