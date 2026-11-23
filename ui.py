"""Visual language shared by the telemetry demonstration pages."""

import base64
from html import escape

import altair as alt
import streamlit as st

from opssat import ROOT


BLUE = "#356DE8"
TEAL = "#188675"
ORANGE = "#D7783B"
RED = "#C95555"
INK = "#22324B"
MUTED = "#79879D"
MODEL_COLORS = ["#356DE8", "#188675", "#A47BC1", "#D7783B", "#7C92B5", "#C95555"]


def apply_theme():
    font = ROOT / "assets/Geist.ttf"
    face = ""
    if font.exists():
        encoded = base64.b64encode(font.read_bytes()).decode("ascii")
        face = ("@font-face{font-family:Geist;font-style:normal;font-weight:100 900;"
                f"src:url(data:font/ttf;base64,{encoded}) format('truetype');"
                "font-display:swap;}")
    st.html("<style>" + face + (ROOT / "assets/dashboard.css").read_text(encoding="utf-8") + "</style>")


def sidebar():
    st.html("""
    <div class="sidebar-brand">
      <span class="orbit-mark" aria-hidden="true"></span>
      <div><strong>遥测实验室</strong><span>卫星异常检测与告警</span></div>
    </div>
    """)


def sidebar_datasets():
    st.html("""
    <div class="sidebar-datasets">
      <div class="sidebar-section-name">实验数据</div>
      <div class="dataset-entry"><span class="dataset-dot"></span><div><b>OPSSAT-AD</b><small>9 个通道 / 2,123 个片段</small></div></div>
      <div class="dataset-entry"><span class="dataset-dot"></span><div><b>ESA Mission 1</b><small>6 个通道 / 连续遥测</small></div></div>
    </div>
    <div class="sidebar-footnote">智能算法设计实践<br>真实遥测数据驱动</div>
    """)


def page_header(title, subtitle):
    st.html(f"""
    <div class="workspace-topbar"><span>遥测实验室 / {escape(title)}</span>
      <span class="data-status"><i></i> 实验数据已就绪</span></div>
    <div class="page-heading"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>
    """)


def metrics(items):
    # Each item carries a factual label, a formatted value, and supporting context.
    content = []
    for label, value, detail in items:
        content.append(
            f'<div class="stat-cell"><span>{escape(label)}</span>'
            f'<strong>{escape(str(value))}</strong><small>{escape(detail)}</small></div>'
        )
    st.html('<div class="stat-strip">' + "".join(content) + "</div>")


def panel_heading(title, description="", trailing=""):
    st.html(
        '<div class="panel-heading"><div>'
        f'<h3>{escape(title)}</h3><p>{escape(description)}</p></div>'
        f'<span class="panel-note">{escape(trailing)}</span></div>'
    )


def verdict(alarm, truth, score, threshold):
    name = "异常片段" if alarm else "正常片段"
    agreement = "判定与标注一致" if alarm == truth else ("误报告警" if alarm else "异常漏报")
    tone = "alarm" if alarm else "normal"
    truth_name = "异常" if truth else "正常"
    st.html(f"""
    <div class="verdict {tone}"><span class="verdict-label">MSTF-AD 检测结果</span>
      <h2><i></i>{name}</h2><p>{agreement}</p>
      <dl><div><dt>异常分数</dt><dd>{score:.4f}</dd></div>
      <div><dt>告警阈值</dt><dd>{threshold:.4f}</dd></div>
      <div><dt>人工标注</dt><dd>{truth_name}</dd></div></dl>
    </div>
    """)


def format_chart(chart, height=270):
    return (chart.properties(height=height)
            .configure(font="Geist, Microsoft YaHei, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, labelFontSize=11,
                            titleFontSize=11, titleFontWeight=400, gridColor="#EBEFF5",
                            domain=False, tickSize=0, labelPadding=9, titlePadding=14)
            .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=11,
                              titleFontSize=11, symbolType="circle"))
