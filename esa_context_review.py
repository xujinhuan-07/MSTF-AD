"""Independent descriptive review of the frozen ESA context experiment.

Final outputs are written only after every planned development/replay fit and
its checksummed artifacts have completed. No operating threshold is chosen
here, and diagnostic background criteria never replace standard event recall.
"""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opssat import ROOT


OUT = ROOT / "outputs/esa_context"
NEURAL = ("none", "long_history", "cross_channel", "full")
LINEAR = ("linear_none", "linear_full")
SEEDS = (42, 43, 44)
KEYS = ["model", "seed", "policy", "budget"]
EVENT_KEYS = KEYS + ["category", "event_id"]
METRICS = ("anomaly_hit", "anomaly_recall", "rare_hit", "rare_trigger_rate", "window_fpr",
           "false_episodes_per_channel_day", "ordinary_fpr", "ordinary_alert_hours", "alert_duty",
           "maximum_alert_episode_minutes", "anomaly_low_background_hit", "anomaly_background_available")


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def as_bool(values):
    if values.dtype == bool:
        return values
    result = values.map({"True":True, "False":False, True:True, False:False})
    if result.isna().any():
        raise ValueError("Event verdicts must be explicit booleans")
    return result.astype(bool)


def require_complete(output=OUT, project=ROOT):
    """Reject partial stages and altered source/results before final analysis."""
    output, project = Path(output), Path(project)
    progress = json.loads((output/"progress.json").read_text(encoding="utf-8"))
    if progress.get("status") != "complete" or progress.get("stage") not in ("all", "replay"):
        raise ValueError("Context experiment is still running or only development is complete")
    plan_path = output/"plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    for filename, expected in plan["source_sha256"].items():
        if digest(project/filename) != expected:
            raise ValueError(f"Frozen source changed: {filename}")
    for directory, expected in plan["parent_manifests"].items():
        if digest(project/Path(directory)/"complete.json") != expected:
            raise ValueError(f"Parent cache manifest changed: {directory}")
    expected_runs = []
    stages = [("development", "channel_41")]+[("replay",f"channel_{number}") for number in range(41,47)]
    for stage, channel in stages:
        for mode, seeds in [(mode,SEEDS) for mode in NEURAL]+[(mode,(42,)) for mode in LINEAR]:
            for seed in seeds:
                directory = output/stage/channel/f"{mode}_{seed}"
                manifest = json.loads((directory/"complete.json").read_text(encoding="utf-8"))
                if (manifest["model"], manifest["seed"], manifest["stage"], manifest["channel"]) != (mode,seed,stage,channel):
                    raise ValueError(f"Run identity mismatch: {directory}")
                for filename, expected in manifest["sha256"].items():
                    if digest(directory/filename) != expected:
                        raise ValueError(f"Context artifact changed: {directory}/{filename}")
                scores = np.load(directory/"scores.npz")
                if set(scores.files) != {"calibration", "evaluation"} or not all(np.isfinite(scores[name]).all() for name in scores.files):
                    raise ValueError(f"Invalid archived scores: {directory}")
                metrics = pd.read_csv(directory/"policy_metrics.csv")
                if len(metrics) != 9 or metrics.duplicated(["policy","budget"]).any() or not metrics.calibration_fpr.le(metrics.budget+1e-12).all():
                    raise ValueError(f"Invalid registered policies/budgets: {directory}")
                expected_runs.append(str(directory.relative_to(output)))
    actual = {str(path.parent.relative_to(output)) for stage,_ in stages for path in (output/stage).glob("channel_*/*/complete.json")}
    if set(expected_runs) != actual or len(expected_runs) != 98:
        raise ValueError("Expected exactly 84 neural and 14 linear completed fits")
    shared = []
    for stage,channel in stages:
        path = output/stage/channel/"preprocessing.pkl"
        shared.append(dict(path=str(path.relative_to(output)), sha256=digest(path)))
    return dict(plan_sha256=digest(plan_path), completed_runs=98, neural_fits=84, linear_fits=14,
                run_ids=expected_runs, shared_preprocessing=shared)


def verified_mission_tables(output=OUT):
    output = Path(output)
    mission = pd.read_csv(output/"mission_metrics.csv")
    channels = pd.read_csv(output/"channel_metrics.csv")
    events = pd.read_csv(output/"channel_event_predictions.csv")
    unique = pd.read_csv(output/"unique_events.csv")
    backgrounds = pd.read_csv(output/"unique_background_events.csv")
    # Aggregate CSV files are written after per-run completion manifests; they
    # are not themselves pinned there. Compare them to the pinned run tables.
    run_metrics,run_events = [],[]
    for number in range(41,47):
        channel = f"channel_{number}"
        for manifest in sorted((output/"replay"/channel).glob("*/complete.json")):
            run_metrics.append(pd.read_csv(manifest.parent/"policy_metrics.csv").assign(channel=channel))
            run_events.append(pd.read_csv(manifest.parent/"event_predictions.csv").assign(channel=channel))
    metric_order = KEYS+["channel"]
    event_order = EVENT_KEYS+["channel"]
    pd.testing.assert_frame_equal(channels.sort_values(metric_order).reset_index(drop=True),
        pd.concat(run_metrics,ignore_index=True).sort_values(metric_order).reset_index(drop=True))
    pd.testing.assert_frame_equal(events.sort_values(event_order).reset_index(drop=True),
        pd.concat(run_events,ignore_index=True).sort_values(event_order).reset_index(drop=True))
    for frame in (events,unique):frame["detected"] = as_bool(frame.detected)
    for column in ("background_available", "low_background_detected"):
        backgrounds[column] = as_bool(backgrounds[column])
    if mission.duplicated(KEYS).any() or unique.duplicated(EVENT_KEYS).any():
        raise ValueError("Duplicated mission working points or unique event verdicts")
    if len(mission) != 126 or not mission.anomaly_events.eq(29).all() or not mission.rare_events.eq(36).all():
        raise ValueError("Unexpected mission working points or event denominators")
    if not channels.groupby(KEYS).channel.nunique().eq(6).all():
        raise ValueError("Every working point requires all six channels")
    sums = channels.groupby(KEYS).agg(valid_windows=("valid_windows","sum"),normal_windows=("normal_windows","sum"),
        false_positive_windows=("false_positive_windows","sum"),false_alert_episodes=("false_alert_episodes","sum"),
        ordinary_windows=("ordinary_windows","sum"),ordinary_alert_windows=("ordinary_alert_windows","sum"))
    indexed = mission.set_index(KEYS).sort_index();sums = sums.sort_index()
    for field in sums:
        np.testing.assert_array_equal(indexed[field],sums[field])
    np.testing.assert_allclose(indexed.window_fpr,sums.false_positive_windows/sums.normal_windows,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(indexed.false_episodes_per_channel_day,sums.false_alert_episodes/(sums.valid_windows/288),atol=1e-12,rtol=1e-12)
    rebuilt = events.groupby(EVENT_KEYS).detected.any().sort_index()
    pd.testing.assert_series_equal(unique.set_index(EVENT_KEYS).detected.sort_index(),rebuilt)
    for category,prefix in (("Anomaly","anomaly"),("Rare Event","rare")):
        counts = unique[unique.category.eq(category)].groupby(KEYS).detected.sum().sort_index()
        np.testing.assert_array_equal(indexed[prefix+"_hit"],counts)
    # Frozen mission aggregation does not carry total duty; derive the weighted
    # value rather than averaging channel rates with unequal denominators.
    channels["alert_windows_derived"] = channels.alert_duty*channels.valid_windows
    duties = channels.groupby(KEYS).alert_windows_derived.sum()/sums.valid_windows
    mission = mission.merge(duties.rename("alert_duty").reset_index(),on=KEYS,validate="one_to_one")
    mission["anomaly_recall"] = mission.anomaly_hit/mission.anomaly_events
    mission["rare_trigger_rate"] = mission.rare_hit/mission.rare_events
    return mission, unique, backgrounds, channels


def summarize_seeds(mission):
    """Descriptive dispersion; a single-fit control has missing SD, not zero."""
    rows = []
    for (model,policy,budget),group in mission.groupby(["model","policy","budget"]):
        expected = set(SEEDS) if model in NEURAL else {42}
        if set(group.seed) != expected or group.seed.duplicated().any():
            raise ValueError(f"Incomplete or repeated seed membership: {model}/{policy}/{budget}")
        row = dict(model=model,policy=policy,budget=budget,
                   family="neural" if model in NEURAL else "linear_single_fit",seed_count=len(group),
                   variability_scope="Different initializations on the same mission; not independent mission replications")
        for field in METRICS:
            if field in group:
                row[field+"_mean"] = float(group[field].mean()) if group[field].notna().any() else np.nan
                row[field+"_std"] = float(group[field].std(ddof=1)) if len(group)>1 and group[field].notna().sum()>1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compare_event_sets(candidate,control):
    """Equal detection counts do not imply retention of the same event IDs."""
    if candidate.duplicated(["category","event_id"]).any() or control.duplicated(["category","event_id"]).any():
        raise ValueError("Each event needs exactly one verdict per detector")
    left = candidate[["category","event_id","detected"]].copy()
    right = control[["category","event_id","detected"]].copy()
    left["detected"] = as_bool(left.detected);right["detected"] = as_bool(right.detected)
    merged = left.merge(right,on=["category","event_id"],how="outer",suffixes=("_candidate","_control"),indicator=True,validate="one_to_one")
    if not merged["_merge"].eq("both").all():
        raise ValueError("Compared detectors have different event opportunities")
    merged["transition"] = np.select([
        merged.detected_control & ~merged.detected_candidate,
        ~merged.detected_control & merged.detected_candidate,
        merged.detected_control & merged.detected_candidate], ["lost","gained","retained"], default="neither")
    return merged.drop(columns="_merge")


def all_event_changes(unique,strong_events,logistic_events=None):
    rows = []
    for identity,group in unique.groupby(KEYS):
        model,seed,policy,budget = identity
        controls = [("paired_none_fixed_same_seed",unique[unique.model.eq("none") & unique.seed.eq(seed) & unique.policy.eq("fixed") & unique.budget.eq(budget)])]
        if budget == .001:
            controls.append(("historical_std_rolling_engineering",strong_events))
            if logistic_events is not None:controls.append(("historical_logistic_fixed_engineering",logistic_events))
        for name,control in controls:
            changed = compare_event_sets(group,control)
            for key,value in zip(KEYS,identity):changed[key] = value
            changed["control"] = name; rows.append(changed)
    return pd.concat(rows,ignore_index=True)


def candidate_checks(mission,unique,strong_row,strong_events):
    """Apply registered retention and burden gates to the fixed primary budget."""
    primary = mission[mission.policy.eq("fixed") & mission.budget.eq(.001)]
    control = primary[primary.model.eq("none")]
    if set(control.seed) != set(SEEDS) or len(control)!=3:
        raise ValueError("Primary paired control needs all three seeds")
    rows = []
    for model in NEURAL:
        selected = primary[primary.model.eq(model)]
        if set(selected.seed)!=set(SEEDS) or len(selected)!=3:
            raise ValueError("Every neural candidate needs all three seeds")
        losses = [];strong_losses = []
        for seed in SEEDS:
            candidate = unique[unique.model.eq(model)&unique.seed.eq(seed)&unique.policy.eq("fixed")&unique.budget.eq(.001)]
            paired = unique[unique.model.eq("none")&unique.seed.eq(seed)&unique.policy.eq("fixed")&unique.budget.eq(.001)]
            changes = compare_event_sets(candidate,paired)
            losses.append(int((changes.category.eq("Anomaly")&changes.transition.eq("lost")).sum()))
            changes = compare_event_sets(candidate,strong_events)
            strong_losses.append(int((changes.category.eq("Anomaly")&changes.transition.eq("lost")).sum()))
        delta_fpr = float(selected.window_fpr.mean()-control.window_fpr.mean())
        delta_episodes = float(selected.false_episodes_per_channel_day.mean()-control.false_episodes_per_channel_day.mean())
        delta_rare = float(selected.rare_hit.mean()-control.rare_hit.mean())
        research = not any(losses) and delta_fpr<0 and delta_episodes<0 and delta_rare<=0
        engineering = (not any(strong_losses) and selected.window_fpr.mean()<=strong_row.window_fpr and
            selected.false_episodes_per_channel_day.mean()<=strong_row.false_episodes_per_channel_day and
            selected.rare_hit.mean()<=strong_row.rare_hit)
        rows.append(dict(model=model,registered_primary=model=="full",seed_count=3,
            paired_lost_events_seed42=losses[0],paired_lost_events_seed43=losses[1],paired_lost_events_seed44=losses[2],
            all_seeds_retain_paired_events=not any(losses),mean_fpr_change=delta_fpr,
            mean_false_episodes_per_channel_day_change=delta_episodes,mean_rare_hit_change=delta_rare,
            research_joint_gate=bool(research),strong_lost_events_seed42=strong_losses[0],
            strong_lost_events_seed43=strong_losses[1],strong_lost_events_seed44=strong_losses[2],
            engineering_reference_gate=bool(engineering),engineering_joint_gate=bool(research and engineering),
            eligible_for_registered_followup=bool(model=="full" and research)))
    return pd.DataFrame(rows)


def factorial_effects(mission):
    fields = ["anomaly_hit","rare_hit","window_fpr","false_episodes_per_channel_day","anomaly_low_background_hit"]
    rows = []
    current = mission[mission.model.isin(NEURAL)]
    for (seed,policy,budget),group in current.groupby(["seed","policy","budget"]):
        indexed = group.set_index("model")
        if set(indexed.index)!=set(NEURAL):raise ValueError("2x2 factorial cells are incomplete")
        for field in fields:
            if field not in indexed:continue
            n,l,c,f = [indexed.loc[mode,field] for mode in NEURAL]
            for effect,value in (("long_history_main",.5*((l-n)+(f-c))),
                ("cross_channel_main",.5*((c-n)+(f-l))),("interaction",f-l-c+n)):
                rows.append(dict(seed=seed,policy=policy,budget=budget,metric=field,effect=effect,value=value))
    return pd.DataFrame(rows)


def summarize_costs(costs,channels):
    evaluation = channels[channels.policy.eq("fixed")&channels.budget.eq(.001)][["model","seed","channel","valid_windows"]]
    costs = costs.merge(evaluation,on=["model","seed","channel"],validate="one_to_one")
    if not costs.groupby(["model","seed"]).channel.nunique().eq(6).all():raise ValueError("Costs require six channels per seed")
    per_seed = costs.groupby(["model","seed"]).agg(parameters_per_channel=("parameters","mean"),
        resident_parameters_all_channels=("parameters","sum"),training_seconds=("training_seconds","sum"),
        calibration_inference_seconds=("calibration_inference_seconds","sum"),
        evaluation_inference_seconds=("evaluation_inference_seconds","sum"),valid_windows=("valid_windows","sum")).reset_index()
    per_seed["evaluation_ms_per_window"] = 1000*per_seed.evaluation_inference_seconds/per_seed.valid_windows
    rows = []
    for model,group in per_seed.groupby("model"):
        row = dict(model=model,seed_count=len(group),scope="Six replay channel models, excluding development and context-preparation runtime")
        for field in per_seed.columns.difference(["model","seed"]):
            row[field+"_mean"] = float(group[field].mean())
            row[field+"_std"] = float(group[field].std(ddof=1)) if len(group)>1 else np.nan
        rows.append(row)
    return per_seed,pd.DataFrame(rows)


def engineering_reference(project=ROOT,model="global_std",policy="rolling_quantile",expected_hits=27):
    folder = Path(project)/"outputs/esa_adaptation"
    group = pd.read_csv(folder/"group_metrics_reviewed.csv")
    events = pd.read_csv(folder/"unique_events.csv")
    events["detected"] = as_bool(events.detected)
    row = group[group.model.eq(model)&group.policy.eq(policy)&group.budget.eq(.001)]
    if len(row)!=1:raise ValueError("Strong engineering reference missing")
    selected = events[events.model.eq(model)&events.policy.eq(policy)&events.budget.eq(.001)]
    if len(selected[selected.category.eq("Anomaly")])!=29 or int(selected.loc[selected.category.eq("Anomaly"),"detected"].sum())!=expected_hits:
        raise ValueError("Unexpected engineering reference event set")
    # Reconstruct the historical reference's standard/diagnostic event tables
    # from independently checksummed arrays, not just an unverified summary.
    from esa_context_evaluation import event_background
    from esa_rolling import daily_thresholds
    from esa_experiment import event_evaluation,threshold_for_nominal_budget
    metrics, backgrounds = [], []
    for number in range(41,47):
        directory = folder/f"replay/channel_{number}"
        manifest = json.loads((directory/"scores_complete.json").read_text(encoding="utf-8"))
        for name in ("calibration.parquet","evaluation.parquet","events.parquet","scores.npz"):
            if digest(directory/name)!=manifest["artifacts_sha256"][name]:raise ValueError("Altered engineering reference source")
        cal = pd.read_parquet(directory/"calibration.parquet");test = pd.read_parquet(directory/"evaluation.parquet")
        intervals = pd.read_parquet(directory/"events.parquet");arrays = np.load(directory/"scores.npz")
        a,b = arrays[model+"_calibration"],arrays[model+"_evaluation"]
        if policy=="fixed":
            alerts = b>threshold_for_nominal_budget(a[~cal.anomaly.to_numpy()],.001)
        else:
            history = pd.Series(np.r_[a,b],index=cal.index.append(test.index))
            daily = daily_thresholds(history,test.index,a[~cal.anomaly.to_numpy()],.001)
            alerts = b>daily.loc[test.index.normalize(),policy].to_numpy()
        metric,table = event_evaluation(test,alerts,intervals);metric["alert_windows"] = int(alerts.sum())
        ordinary = (~test.anomaly & ~test.rare).to_numpy()
        metric["ordinary_windows"] = int(ordinary.sum());metric["ordinary_alert_windows"] = int((alerts & ordinary).sum())
        metrics.append(metric);backgrounds.append(event_background(test,alerts,intervals))
    rebuilt_fpr = sum(item["false_positive_windows"] for item in metrics)/sum(item["normal_windows"] for item in metrics)
    rebuilt_false = sum(item["false_alert_episodes"] for item in metrics)/(sum(item["valid_windows"] for item in metrics)/288)
    np.testing.assert_allclose([row.iloc[0].window_fpr,row.iloc[0].false_episodes_per_channel_day],[rebuilt_fpr,rebuilt_false],atol=1e-12,rtol=1e-12)
    bg = pd.concat(backgrounds).groupby(["category","event_id"]).agg(background_available=("background_available","any"),
        low_background_detected=("low_background_detected","any")).reset_index()
    diagnostic = bg[bg.category.eq("Anomaly")]
    record = row.iloc[0].to_dict()
    record["anomaly_background_available"] = int(diagnostic.background_available.sum())
    record["anomaly_low_background_hit"] = int(diagnostic.low_background_detected.sum())
    record["anomaly_recall"] = record["anomaly_hit"]/record["anomaly_events"]
    record["rare_trigger_rate"] = record["rare_hit"]/record["rare_events"]
    record["alert_duty"] = sum(item["alert_windows"] for item in metrics)/sum(item["valid_windows"] for item in metrics)
    record["ordinary_fpr"] = sum(item["ordinary_alert_windows"] for item in metrics)/sum(item["ordinary_windows"] for item in metrics)
    return pd.Series(record),selected,bg


def reference_summary(row,name):
    result=dict(model=name,policy=row.policy,budget=.001,family="historical_engineering_reference",seed_count=1,
        variability_scope="Historical point with different fitting/preprocessing; not a paired neural-seed control")
    for field in METRICS:
        if field in row:result[field+"_mean"]=row[field];result[field+"_std"]=np.nan
    return result


def plot_summary(primary,strong,output,logistic=None):
    neural = primary[primary.model.isin(NEURAL)].set_index("model").loc[list(NEURAL)]
    labels = ["No context","Own 24h / 7d history","Other-channel context","Both context groups","Linear raw statistics (1 fit)","Linear full context (1 fit)","Historical std rolling reference"]
    if logistic is not None:labels.append("Historical LR fixed (RobustScaler)")
    order = list(NEURAL)+list(LINEAR)
    chosen = primary.set_index("model").loc[order]
    fig,axes = plt.subplots(1,3,figsize=(14,5.5),sharey=True,constrained_layout=True)
    colors = ["#64748b","#4d8793","#376e9a","#087f8c","#a0a8b4","#67a9a1","#b27648"]
    if logistic is not None:colors.append("#ad6a7b")
    for ax,field,title,factor in zip(axes,["anomaly_hit","window_fpr","false_episodes_per_channel_day"],
        ["Unique anomaly events (of 29)","Normal-window FPR (%)","False episodes / valid channel-day"],[1,100,1]):
        reference_values=[strong[field]]+([logistic[field]] if logistic is not None else [])
        values = np.r_[chosen[field+"_mean"].to_numpy(),reference_values]*factor
        errors = np.r_[chosen[field+"_std"].fillna(0).to_numpy(),np.zeros(len(reference_values))]*factor
        bars = ax.barh(np.arange(len(values)),values,xerr=errors,color=colors,error_kw=dict(capsize=3,lw=1))
        ax.bar_label(bars,fmt="%.2f" if field!="anomaly_hit" else "%.1f",padding=4,fontsize=8)
        ax.set_xlabel(title);ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
        ax.set_xlim(0,max(1,float(np.max(values+errors))*1.2));ax.spines[["right","top"]].set_visible(False)
    axes[0].set_yticks(range(len(labels)),labels=labels);axes[0].invert_yaxis()
    fig.suptitle("ESA context pilot: 0.1% calibration budget\nNeural bars: 3-seed mean ± SD; historical references have different preprocessing and are not paired seeds",fontsize=12)
    fig.savefig(output/"context_comparison.png",dpi=180);plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,4),constrained_layout=True)
    x = np.arange(4);width = .34
    ax.bar(x-width/2,neural.anomaly_hit_mean,width,label="Standard anomaly hits",color="#64748b")
    ax.bar(x+width/2,neural.anomaly_low_background_hit_mean,width,label="Low-background diagnostic hits",color="#087f8c")
    ax.set(xticks=x,xticklabels=labels[:4],ylabel="Unique anomaly events (of 29)",ylim=(0,30))
    ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=8)
    ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    fig.savefig(output/"context_background_diagnostic.png",dpi=180);plt.close(fig)


def main(output=OUT,project=ROOT):
    output,project = Path(output),Path(project)
    verified = require_complete(output,project)
    mission,unique,backgrounds,channels = verified_mission_tables(output)
    strong,strong_events,strong_background = engineering_reference(project)
    logistic,logistic_events,logistic_background = engineering_reference(project,"logistic_regression","fixed",25)
    summary = summarize_seeds(mission)
    primary = summary[summary.policy.eq("fixed")&summary.budget.eq(.001)]
    changes = all_event_changes(unique,strong_events,logistic_events)
    checks = candidate_checks(mission,unique,strong,strong_events)
    effects = factorial_effects(mission)
    cost_seed,cost_summary = summarize_costs(pd.read_csv(output/"costs.csv"),channels)
    primary_with_references=pd.concat([primary,pd.DataFrame([reference_summary(strong,"historical_std_rolling"),
        reference_summary(logistic,"historical_logistic_fixed")])],ignore_index=True)
    primary_with_references.to_csv(output/"primary_summary.csv",index=False)
    summary.to_csv(output/"all_operating_points_summary.csv",index=False)
    mission.to_csv(output/"mission_metrics_reviewed.csv",index=False)
    changes.to_csv(output/"per_seed_event_changes.csv",index=False)
    changes.groupby(KEYS+["control","category","transition"]).size().rename("events").to_csv(output/"per_seed_change_counts.csv")
    checks.to_csv(output/"candidate_checks.csv",index=False)
    effects.to_csv(output/"factorial_effects.csv",index=False)
    effect_summary = effects.groupby(["policy","budget","metric","effect"]).value.agg(["mean","std","count"])
    effect_summary.to_csv(output/"factorial_effect_summary.csv")
    cost_seed.to_csv(output/"costs_per_seed.csv",index=False);cost_summary.to_csv(output/"cost_summary.csv",index=False)
    strong_background.to_csv(output/"engineering_reference_background.csv",index=False)
    logistic_background.to_csv(output/"historical_logistic_background.csv",index=False)
    plot_summary(primary,strong,output,logistic)
    selected = checks[checks.registered_primary].iloc[0].to_dict()
    write_json(output/"assessment.json",dict(
        status="completed",registered_primary=dict(model="full",policy="fixed",budget=.001),
        primary_candidate_checks=selected,deployed=False,verification=verified,
        review_source_sha256=digest(Path(__file__)),
        scope="Exploratory single-mission replay on previously inspected ESA data; three seeds describe initialization variability, not independent missions.",
        operating_points="All 126 per-seed mission points retained, including all policies and budgets. Linear controls use a single seed42 fit per channel.",
        linear_control_scope="Identical raw7 statistics and enabled context columns; linear controls do not contain the neural model's additional learned raw-sequence representation.",
        engineering_reference=dict(**strong.to_dict(),scope="Historical traditional reference; not a paired neural seed control"),
        historical_logistic_reference=dict(**logistic.to_dict(),scope="Original RobustScaler + LogisticRegression balanced/C1/full fitting period; not a paired control of new QT/context linear baselines"),
        linear_baseline_limit="The new linear controls use raw7 QuantileTransformer, context transform, C=.1 and capped positive weighting after warm-up. Original LR uses RobustScaler, balanced weighting and the complete fitting period; weak new controls do not establish superiority over linear methods as a class.",
        missing_engineering_anomaly_ids=sorted(strong_events.loc[strong_events.category.eq("Anomaly")&~strong_events.detected,"event_id"].tolist()),
        background_diagnostic="Predeclared: >=144 ordinary-normal bins in preceding24h and alert fraction<=.01 on the same detected interval/channel. Separate from unchanged standard event verdicts.",
        cost_scope="Six replay channel models per seed; preparation and development costs excluded; single-fit linear SD is missing, not zero.",
        shared_preprocessing_caveat="Base preprocessing SHA was not in original per-run complete manifests; current hashes recorded here. Saved-weight re-inference is a separate chain check, not implied by score-file hashes alone.",
        audit_coverage="11/11 checked",interpretation_checks=[
            "Simpson: channel-level points retained; task unique-event union is not a claim of uniform channel superiority.",
            "Ecological: event recall, normal-window FPR and alarm workload are distinct measures.",
            "Berkson: six selected mission channels do not establish transfer to arbitrary spacecraft.",
            "Collider: no causal adjustment or causal explanation of physical faults.",
            "Base rate: rare normals, ordinary-normal burden and total alert duty remain explicit.",
            "Regression to mean: all four cells use paired samples/seeds; no selection of only worst controls.",
            "Survivorship: all98 registered runs required; incomplete or altered runs stop final analysis.",
            "Look elsewhere: all budgets/policies and both linear controls reported; no significance testing or hidden best-run selection.",
            "Forking paths: full/fixed/.001 was fixed before development; this follow-up after earlier failures is disclosed as exploratory.",
            "Correlation: context information comparisons do not prove physical causal mechanisms.",
            "Reverse causality: only peer current values and prior target/peer histories enter context; target current/deviation excluded and future-invariance tested."
        ]))
    print(primary[["model","seed_count","anomaly_hit_mean","window_fpr_mean","false_episodes_per_channel_day_mean","anomaly_low_background_hit_mean"]].round(6).to_string(index=False))
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
