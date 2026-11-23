"""Interactive course demonstration using verified telemetry and recorded experiments."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from opssat import ROOT, load_opssat
from predict import ARTIFACT, load_model, predict_segments
from ui import (BLUE, MODEL_COLORS, MUTED, ORANGE, TEAL, apply_theme, format_chart,
                metrics, page_header, panel_heading, sidebar, sidebar_datasets, verdict)


OUTPUT = ROOT / "outputs"
MODEL_NAMES = {
    "global_std": "全局标准差", "logistic_regression": "逻辑回归",
    "random_forest": "随机森林", "rbf_svm": "RBF-SVM", "isolation_forest": "Isolation Forest",
    "statistics": "仅统计分支", "temporal": "仅时序分支", "concat": "双分支拼接",
    "single_scale": "单尺度门控", "mstf": "MSTF-AD", "mstf_unweighted": "MSTF-AD · 普通 BCE",
}
POLICY_NAMES = {
    "fixed": "固定阈值", "rolling_quantile": "滚动分位数",
    "rolling_median_shift": "滚动中位数平移",
}
EVENT_NAMES = {"Anomaly": "真实异常", "Rare Event": "稀有正常事件"}
PAGES = ["项目总览", "片段检测", "OPSSAT 对比", "ESA 连续告警"]


@st.cache_data(show_spinner=False)
def read_csv(path, modified):
    return pd.read_csv(path)


def table(path):
    return read_csv(str(path), path.stat().st_mtime_ns)


@st.cache_data(show_spinner="正在核验遥测数据…")
def telemetry():
    return load_opssat()


@st.cache_resource(show_spinner="正在加载检测模型…")
def detector(modified):
    return load_model()


def csv_download(frame, name, key):
    st.download_button("下载当前数据", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=name, mime="text/csv", key=key)


def display_table(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def overview():
    page_header("实验总览", "观察真实卫星遥测，追踪异常识别与低误报告警的实验表现。")
    audit = json.loads((OUTPUT / "audit/summary.json").read_text(encoding="utf-8"))
    features, raw = telemetry()
    group = table(OUTPUT / "esa_rolling/group_policy_metrics.csv")
    current = group[group["budget"].eq(.001)]
    fixed = current[(current["model"] == "global_std") & (current["policy"] == "fixed")].iloc[0]
    rolling = current[
        (current["model"] == "global_std") & (current["policy"] == "rolling_quantile")
    ].iloc[0]
    reduction = 100 * (1 - rolling["false_episodes_per_channel_day"] /
                       fixed["false_episodes_per_channel_day"])
    metrics([
        ("标注遥测片段", f"{audit['segment_count']:,}", "OPSSAT-AD / 9 个通道"),
        ("连续遥测通道", str(int(rolling["channels"])), "ESA Mission 1 / 官方轻量组"),
        ("有效测试窗口", f"{int(rolling['valid_windows']):,}", "按时间切分 / 5 分钟步长"),
        ("唯一异常检出", f"{int(rolling['anomaly_hit_anywhere'])} / {int(rolling['anomaly_events'])}",
         "全局标准差 / 滚动分位数"),
    ])
    left, right = st.columns([2.15, 1], gap="medium")
    with left, st.container(key="overview_signal"):
        panel_heading("在轨遥测切片", "磁强计通道的实测波形", "CADC0872 / 片段 13")
        waveform(raw[raw["segment"].eq(13)], height=235)
        st.caption("230 个实测点。该片段已标注为异常，可在片段检测中进一步诊断。")
    with right, st.container(key="overview_research"):
        st.html(f"""
        <div class="research-title">滚动阈值的告警收益</div>
        <div class="research-number">{reduction:.1f}%</div>
        <div class="research-unit">每有效通道日误报告警下降</div>
        <p class="research-detail">保留原先检出的 27 个异常事件，同时减少稀有正常事件触发。</p>
        <div class="comparison-stat"><span>固定阈值</span><strong>{fixed['false_episodes_per_channel_day']:.3f} 次 / 日</strong></div>
        <div class="comparison-stat"><span>滚动分位数</span><strong>{rolling['false_episodes_per_channel_day']:.3f} 次 / 日</strong></div>
        <div class="method-note">全局标准差模型，0.1% 校准预算。告警按有效通道日统计。</div>
        """)
    left, right = st.columns([1.05, 1.6], gap="medium")
    with left, st.container(key="coverage_panel"):
        panel_heading("遥测通道分布", "OPSSAT-AD 全部标注片段")
        counts = features.groupby(["channel", "anomaly"]).size().rename("count").reset_index()
        counts["状态"] = counts["anomaly"].map({0: "正常", 1: "异常"})
        chart = alt.Chart(counts).mark_bar(size=13, cornerRadiusEnd=2).encode(
            y=alt.Y("channel:N", title=None, sort="ascending"),
            x=alt.X("count:Q", title="片段数量", stack="zero"),
            color=alt.Color("状态:N", scale=alt.Scale(domain=["正常", "异常"], range=[BLUE, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("channel:N", title="通道"), "状态",
                     alt.Tooltip("count:Q", title="片段数")],
        )
        st.altair_chart(format_chart(chart, 225), use_container_width=True)
    with right, st.container(key="operations_panel"):
        panel_heading("告警策略比较", "六通道的误报告警负担与事件检出", "0.1% 校准预算")
        comparison = current[current["model"].eq("global_std")].copy()
        comparison["策略"] = comparison["policy"].map(POLICY_NAMES)
        chart = alt.Chart(comparison).mark_bar(size=26, cornerRadiusEnd=3).encode(
            y=alt.Y("策略:N", title=None, sort=list(POLICY_NAMES.values())),
            x=alt.X("false_episodes_per_channel_day:Q", title="每有效通道日误报告警"),
            color=alt.Color("策略:N", scale=alt.Scale(range=[BLUE, TEAL, "#8DA9D9"]), legend=None),
            tooltip=["策略", alt.Tooltip("false_episodes_per_channel_day:Q", title="误报告警 / 日", format=".3f"),
                     alt.Tooltip("anomaly_hit_anywhere:Q", title="唯一异常检出"),
                     alt.Tooltip("rare_hit_anywhere:Q", title="稀有正常事件触发")],
        )
        st.altair_chart(format_chart(chart, 225), use_container_width=True)
    with st.expander("数据来源与实验设置"):
        st.write("OPSSAT-AD 保留官方训练与测试划分，训练内部另设拟合、校准和验证。"
                 "ESA Mission 1 使用官方轻量通道组 41–46，逐通道训练后按事件 ID 汇总。"
                 "滚动阈值每天更新，使用滞后一天的 30 天未标注分数。")
        st.link_button("OPSSAT-AD 官方数据", "https://zenodo.org/records/15108715")
        st.link_button("ESA Mission 1 官方数据", "https://zenodo.org/records/15237121")


def waveform(points, height=290):
    data = points[["timestamp", "value"]].copy()
    data["elapsed"] = (data["timestamp"] - data["timestamp"].iloc[0]).dt.total_seconds()
    chart = alt.Chart(data).mark_circle(size=13, color=BLUE, opacity=.8).encode(
        x=alt.X("elapsed:Q", title="相对时间 / 秒"),
        y=alt.Y("value:Q", title="遥测值", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("timestamp:T", title="UTC 时间"),
                 alt.Tooltip("value:Q", title="遥测值", format=".6g")],
    ).interactive()
    st.altair_chart(format_chart(chart, height), use_container_width=True)


def segment_detection():
    page_header("片段诊断", "选择测试片段，结合原始波形、模型分数和人工标注复盘检测结果。")
    if not (ARTIFACT / "manifest.json").exists():
        st.info("请先执行 python predict.py export --device cuda，生成演示模型。")
        return
    features, raw = telemetry()
    bundle = detector((ARTIFACT / "manifest.json").stat().st_mtime_ns)
    manifest = bundle[2]
    candidates = features[features["train"].eq(0)]
    with st.container(key="segment_controls"):
        controls = st.columns(3)
        channel = controls[0].selectbox("遥测通道", ["全部"] + sorted(candidates["channel"].unique()))
        category = controls[1].selectbox("样本类型", ["全部", "正常", "异常", "误报", "漏报"])
        budget = controls[2].selectbox("校准误报预算", [.01, .05, .10], index=1,
                                       format_func=lambda x: f"{x:.0%}")
        if channel != "全部":
            candidates = candidates[candidates["channel"].eq(channel)]
        if category in {"正常", "异常"}:
            candidates = candidates[candidates["anomaly"].eq(int(category == "异常"))]
        recorded = table(ARTIFACT / "test_predictions.csv").set_index("segment")
        threshold = manifest["thresholds"][str(budget)]
        if category in {"误报", "漏报"}:
            positive = recorded["score"].gt(threshold)
            wrong = positive & recorded["anomaly"].eq(0) if category == "误报" else (
                ~positive & recorded["anomaly"].eq(1)
            )
            candidates = candidates[candidates.index.isin(recorded.index[wrong])]
        if candidates.empty:
            st.info("这个通道与预算下没有符合条件的片段，请更换筛选条件。")
            return
        segment = st.selectbox("测试片段", candidates.index.tolist(), format_func=lambda i: (
            f"片段 {i} / {features.loc[i, 'channel']} / {int(features.loc[i, 'len'])} 个测点"
        ))
    points = raw[raw["segment"].eq(segment)]
    result = predict_segments(bundle, features.loc[[segment]], points, budget).iloc[0]
    truth = int(features.loc[segment, "anomaly"])
    alarm = int(result["alert"])
    left, right = st.columns([2.15, 1], gap="medium")
    with left, st.container(key="signal_panel"):
        panel_heading("原始遥测波形", "实测点按原始时间间隔展示", str(features.loc[segment, "channel"]))
        waveform(points, height=260)
    with right, st.container(key="diagnosis_panel"):
        verdict(alarm, truth, result["score"], result["threshold"])
        st.caption("完整片段推理 / seed 42 单模型")
    duration = (points["timestamp"].iloc[-1] - points["timestamp"].iloc[0]).total_seconds()
    metrics([
        ("实测点数", f"{len(points):,}", f"片段 {segment}"),
        ("片段时长", f"{duration:,.0f} s", "按首尾观测时间计算"),
        ("标称采样间隔", f"{features.loc[segment, 'sampling']:g} s", "保留缺口与实测零值"),
        ("样本划分", "官方测试", f"{len(candidates)} 个片段符合当前筛选"),
    ])
    with st.expander("片段统计特征与模型设置"):
        display_table(features.loc[[segment]].reset_index())
        st.json({key: manifest[key] for key in [
            "variant", "seed", "length", "epochs", "n_fit", "n_calibration", "score_type"
        ]})
    export = points.copy()
    export["predicted_alert"] = alarm
    export["model_score"] = float(result["score"])
    csv_download(export, f"segment_{segment}.csv", "segment_download")


def opssat_comparison():
    page_header("模型对比", "在相同划分和误报预算下，比较不同特征建模方式的检出能力。")
    with st.container(key="opssat_controls"):
        controls = st.columns(2)
        stage = controls[0].selectbox("评价划分", ["官方测试", "开发验证"])
        budget = controls[1].selectbox("校准误报预算", [.01, .05, .10], index=1,
                                       format_func=lambda x: f"{x:.0%}")
        directory = OUTPUT / ("mstf_test" if stage == "官方测试" else "mstf")
        data = table(directory / "metrics.csv")
        models = sorted(data["model"].unique())
        selected = st.multiselect("比较模型", models, default=[
            model for model in ["random_forest", "rbf_svm", "statistics", "temporal", "concat", "mstf"]
            if model in models
        ], format_func=lambda key: MODEL_NAMES.get(key, key))
    current = data[data["budget"].eq(budget) & data["model"].isin(selected)]
    if current.empty:
        st.info("请选择至少一个模型。")
        return
    average = current.groupby("model").agg(
        fpr=("fpr", "mean"), recall=("recall", "mean"),
        ap=("average_precision", "mean"), ap_std=("average_precision", "std"),
        f0_5=("f0_5", "mean"),
    ).reset_index()
    average["模型"] = average["model"].map(MODEL_NAMES)
    chart = alt.Chart(average).mark_circle(size=130, opacity=.9).encode(
        x=alt.X("fpr:Q", title="实测误报率", axis=alt.Axis(format=".1%")),
        y=alt.Y("recall:Q", title="异常召回率", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("模型:N", scale=alt.Scale(range=MODEL_COLORS),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["模型", alt.Tooltip("fpr:Q", title="误报率", format=".2%"),
                 alt.Tooltip("recall:Q", title="召回率", format=".2%"),
                 alt.Tooltip("ap:Q", title="AP", format=".4f")],
    ).interactive()
    view = average[["模型"]].copy()
    for column, label in [("fpr", "误报率"), ("recall", "召回率"), ("f0_5", "F0.5")]:
        view[label] = average[column].map(lambda x: f"{x:.2%}")
    view["AP 均值 ± 标准差"] = [
        f"{mean:.4f} ± {std:.4f}" for mean, std in zip(average["ap"], average["ap_std"])
    ]
    with st.container(key="model_chart"):
        panel_heading("误报与召回的工作点", "每个点表示三次训练的平均值", stage)
        st.altair_chart(format_chart(chart, 300), use_container_width=True)
    with st.container(key="model_table"):
        panel_heading("实验结果", "AP 汇报均值与标准差")
        display_table(view)
    st.caption("三个随机种子使用相同数据划分。表中汇报三次独立训练的平均值，"
               "校准预算约束校准集上的经验误报率。")
    with st.expander("各次实验的误报与漏报计数"):
        display_table(current[["model", "seed", "calibration_fpr", "tn", "fp", "fn", "tp"]]
                      .rename(columns={"model": "模型", "seed": "随机种子"}))
    csv_download(current, "opssat_comparison.csv", "opssat_download")


def esa_comparison():
    page_header("连续告警", "按时间顺序回放，核对误报负担、异常检出和稀有正常事件触发。")
    with st.container(key="esa_controls"):
        controls = st.columns(3)
        scope = controls[0].selectbox("评价范围", ["六通道汇总"] + [f"channel_{n}" for n in range(41, 47)])
        budget = controls[1].selectbox("校准误报预算", [.001, .005, .01],
                                       format_func=lambda x: f"{x:.1%}")
        selected_model = controls[2].selectbox("分析模型", [
            "global_std", "logistic_regression", "random_forest", "mstf"
        ], format_func=lambda key: MODEL_NAMES[key])
    directory = OUTPUT / "esa_rolling"
    if scope == "六通道汇总":
        data = table(directory / "group_policy_metrics.csv")
        events = table(directory / "unique_events.csv")
        current = data[data["budget"].eq(budget)].copy()
        current["异常检出"] = (current["anomaly_hit_anywhere"].astype(str) + "/" +
                               current["anomaly_events"].astype(str))
        current["稀有正常事件触发"] = (current["rare_hit_anywhere"].astype(str) + "/" +
                                      current["rare_events"].astype(str))
        episode_column = "false_episodes_per_channel_day"
        hit = "detected_anywhere"
        protocol_note = "唯一事件按 ID 去重，任一标注通道检出即计一次。"
        hit_column, anomaly_column, rare_column = (
            "anomaly_hit_anywhere", "anomaly_events", "rare_hit_anywhere"
        )
    else:
        data = table(directory / scope / "policy_metrics.csv")
        events = table(directory / scope / "event_predictions.csv")
        current = data[data["budget"].eq(budget)].copy()
        current["异常检出"] = (current["anomaly_hit"].astype(str) + "/" +
                               current["anomaly_events"].astype(str))
        current["稀有正常事件触发"] = (current["rare_hit"].astype(str) + "/" +
                                      current["rare_events"].astype(str))
        episode_column = "false_episodes_per_valid_day"
        hit = "detected"
        protocol_note = "当前通道独立训练，告警间隔为五分钟，阈值每天更新。"
        hit_column, anomaly_column, rare_column = "anomaly_hit", "anomaly_events", "rare_hit"
    current["模型"] = current["model"].map(MODEL_NAMES)
    current["阈值策略"] = current["policy"].map(POLICY_NAMES)
    current["窗口误报率"] = current["window_fpr"].map(lambda x: f"{x:.3%}")
    current["每有效通道日误报"] = current[episode_column].round(3)
    comparison = current[current["model"].eq(selected_model)]
    rolling = comparison[comparison["policy"].eq("rolling_quantile")].iloc[0]
    metrics([
        ("有效测试窗口", f"{int(rolling['valid_windows']):,}", scope.replace("channel_", "通道 ")),
        ("真实异常检出", f"{int(rolling[hit_column])} / {int(rolling[anomaly_column])}",
         "滚动分位数工作点"),
        ("稀有正常事件触发", f"{int(rolling[rare_column])} / {int(rolling['rare_events'])}",
         "滚动分位数工作点"),
        ("每有效通道日误报", f"{rolling[episode_column]:.3f}", "滚动分位数工作点"),
    ])
    with st.container(key="esa_chart"):
        panel_heading("三种阈值策略的运行表现", MODEL_NAMES[selected_model], f"{budget:.1%} 校准预算")
        left, right = st.columns([1.1, 1], gap="large")
        chart = alt.Chart(comparison).mark_bar(size=25, cornerRadiusEnd=3).encode(
            y=alt.Y("阈值策略:N", title=None, sort=list(POLICY_NAMES.values())),
            x=alt.X(f"{episode_column}:Q", title="每有效通道日误报告警"),
            color=alt.Color("阈值策略:N", scale=alt.Scale(range=[BLUE, TEAL, "#8DA9D9"]), legend=None),
            tooltip=["阈值策略", "异常检出", "稀有正常事件触发",
                     alt.Tooltip(f"{episode_column}:Q", title="误报 / 日", format=".3f")],
        )
        left.altair_chart(format_chart(chart, 210), use_container_width=True)
        event_chart = alt.Chart(comparison).mark_bar(size=25, color=BLUE, cornerRadiusEnd=3).encode(
            y=alt.Y("阈值策略:N", title=None, sort=list(POLICY_NAMES.values()), axis=None),
            x=alt.X(f"{hit_column}:Q", title="真实异常检出数",
                    scale=alt.Scale(domain=[0, int(rolling[anomaly_column])])),
            color=alt.Color("阈值策略:N", scale=alt.Scale(range=[BLUE, TEAL, "#8DA9D9"]), legend=None),
            tooltip=["阈值策略", "异常检出", "稀有正常事件触发"],
        )
        right.altair_chart(format_chart(event_chart, 210), use_container_width=True)
        st.caption(protocol_note + " 误报告警按有效通道日统计。")
    with st.expander("展开全部模型与策略的详细结果"):
        display_table(current[["模型", "阈值策略", "异常检出", "稀有正常事件触发",
                               "窗口误报率", "每有效通道日误报"]])
    selected_events = events[events["model"].eq(selected_model) & events["budget"].eq(budget)]
    pivot = selected_events.pivot(index=["category", "event_id"], columns="policy", values=hit)
    pivot = pivot.reindex(columns=list(POLICY_NAMES)).reset_index()
    pivot = pivot.sort_values(["category", "event_id"])
    pivot["category"] = pivot["category"].map(EVENT_NAMES)
    pivot = pivot.rename(columns={"category": "事件类别", "event_id": "事件 ID", **POLICY_NAMES})
    for column in POLICY_NAMES.values():
        pivot[column] = pivot[column].map({True: "触发", False: "未触发"})
    with st.container(key="events_panel"):
        panel_heading("逐事件核对", "真实异常触发对应检出，稀有正常事件触发对应待复查告警。",
                      f"{len(pivot)} 个唯一事件")
        display_table(pivot)
        st.caption("滚动策略使用滞后一天的 30 天分数历史，历史事件标签未用于更新阈值。")
        csv_download(selected_events, f"esa_{scope}_events.csv", "esa_download")


def main():
    st.set_page_config(page_title="遥测实验室", layout="wide")
    apply_theme()
    with st.sidebar:
        sidebar()
        page_names = dict(zip(PAGES, ["实验总览", "片段诊断", "模型对比", "连续告警"]))
        page = st.radio("查看模块", PAGES, format_func=page_names.get,
                        label_visibility="collapsed", key="workspace_nav", width="stretch")
        sidebar_datasets()
    try:
        if page == "项目总览":
            overview()
        elif page == "片段检测":
            segment_detection()
        elif page == "OPSSAT 对比":
            opssat_comparison()
        else:
            esa_comparison()
    except (FileNotFoundError, ValueError, KeyError) as error:
        st.error(f"数据或模型暂时无法加载。{error}")
        st.info("请按 README 中的命令生成对应实验结果或导出演示模型。")


if __name__ == "__main__":
    main()
