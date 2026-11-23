(() => {
  "use strict";
  const root = document.documentElement;
  const data = window.telemetryConcept;
  const canvas = document.getElementById("wave");
  const context = canvas.getContext("2d");
  const sampleControl = document.getElementById("sample");
  const motionButton = document.getElementById("motion");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let sample = data.samples["13"];
  let hover = -1;
  let frame = null;
  let motionEnabled = !reduceMotion.matches;

  function show(id, value) {
    document.getElementById(id).textContent = value;
  }

  function updateSample() {
    sample = data.samples[sampleControl.value];
    hover = -1;
    const alarm = sample.score > data.threshold;
    const agrees = Number(alarm) === sample.anomaly;
    show("verdict", alarm ? "异常片段" : "正常片段");
    show("agreement", agrees ? "判定与人工标注一致" : alarm ? "误报告警，建议复查" : "本片段出现漏报");
    show("score", sample.score.toFixed(4));
    show("threshold", data.threshold.toFixed(4));
    show("truth", sample.anomaly ? "异常" : "正常");
    show("points", sample.points.length.toLocaleString());
    show("duration", sample.duration.toFixed(0) + " s");
    show("cadence", sample.sampling + " s");
    show("sample-note", "片段 " + sampleControl.value + " / " + sample.channel + " / 实际观测时间轴");
    const color = alarm ? "#eeb58f" : "#80dfd1";
    const title = document.getElementById("verdict");
    title.style.color = color;
    document.getElementById("verdict-mark").style.background = color;
    document.getElementById("verdict-mark").style.boxShadow = "0 0 12px " + color + "45";
    const low = -8;
    const high = 12;
    const fraction = value => Math.max(0, Math.min(1, (value - low) / (high - low))) * 100;
    document.getElementById("score-fill").style.width = fraction(sample.score) + "%";
    document.getElementById("threshold-mark").style.left = fraction(data.threshold) + "%";
    drawWave();
  }

  function geometry() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const values = sample.points.map(point => point[1]);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const padding = (hi - lo || Math.max(Math.abs(hi), 1e-12)) * .14;
    const min = lo - padding;
    const max = hi + padding;
    const exponent = Math.floor(Math.log10(Math.max(Math.abs(lo), Math.abs(hi)) || 1));
    const left = width < 450 ? 47 : 54;
    const right = width - 13;
    const top = 32;
    const bottom = height - 30;
    return {width, height, left, right, top, bottom, min, max, exponent,
      x: time => left + time / (sample.duration || 1) * (right - left),
      y: value => bottom - (value - min) / (max - min) * (bottom - top)};
  }

  function paths(g) {
    const runs = [];
    let run = [];
    sample.points.forEach((point, index) => {
      if (index > 0 && point[0] - sample.points[index - 1][0] > 3 * sample.sampling) {
        if (run.length) runs.push(run);
        run = [];
      }
      run.push([g.x(point[0]), g.y(point[1])]);
    });
    if (run.length) runs.push(run);
    return runs;
  }

  function drawWave() {
    if (!canvas.clientWidth) return;
    const g = geometry();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(g.width * ratio);
    canvas.height = Math.round(g.height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, g.width, g.height);
    context.font = '10px Geist, "Microsoft YaHei", sans-serif';
    context.fillStyle = "#a7becc";
    context.lineWidth = 1;
    const divisor = 10 ** g.exponent;
    show("chart-unit", "遥测值 × 10" + superscript(g.exponent));
    for (let i = 0; i <= 4; i++) {
      const value = g.min + (g.max - g.min) * i / 4;
      const y = g.y(value);
      context.beginPath();
      context.strokeStyle = "#afdae00c";
      context.moveTo(g.left, y);
      context.lineTo(g.right, y);
      context.stroke();
      context.textAlign = "right";
      context.fillText((value / divisor).toFixed(1), g.left - 12, y + 4);
    }
    const ticks = g.width < 450 ? 4 : 6;
    for (let i = 0; i <= ticks; i++) {
      const time = sample.duration * i / ticks;
      const x = g.x(time);
      context.textAlign = "center";
      context.fillText(time.toFixed(0), x, g.height - 6);
    }
    const gradient = context.createLinearGradient(g.left, 0, g.right, 0);
    gradient.addColorStop(0, "#8bbcf0");
    gradient.addColorStop(.58, "#9ce9db");
    gradient.addColorStop(1, "#9dbbea");
    for (const run of paths(g)) {
      if (run.length < 2) {
        context.fillStyle = "#a5ebe1";
        context.beginPath();
        context.arc(run[0][0], run[0][1], 1.8, 0, Math.PI * 2);
        context.fill();
        continue;
      }
      context.beginPath();
      context.moveTo(run[0][0], run[0][1]);
      for (const point of run.slice(1)) context.lineTo(point[0], point[1]);
      context.lineCap = "round";
      context.lineJoin = "round";
      context.strokeStyle = gradient;
      context.lineWidth = 1.9;
      context.shadowColor = "#9ee7d35c";
      context.shadowBlur = 8;
      context.stroke();
      context.shadowBlur = 0;
      const fill = context.createLinearGradient(0, g.top, 0, g.bottom);
      fill.addColorStop(0, "#8ddfc917");
      fill.addColorStop(1, "#8ddfc900");
      context.lineTo(run[run.length - 1][0], g.bottom);
      context.lineTo(run[0][0], g.bottom);
      context.closePath();
      context.fillStyle = fill;
      context.fill();
    }
    if (hover >= 0) {
      const point = sample.points[hover];
      const x = g.x(point[0]);
      const y = g.y(point[1]);
      context.beginPath();
      context.moveTo(x, g.top);
      context.lineTo(x, g.bottom);
      context.strokeStyle = "#d5eced40";
      context.lineWidth = 1;
      context.setLineDash([3, 5]);
      context.stroke();
      context.setLineDash([]);
      context.beginPath();
      context.arc(x, y, 8, 0, Math.PI * 2);
      context.fillStyle = "#b8fff41a";
      context.fill();
      context.beginPath();
      context.arc(x, y, 3, 0, Math.PI * 2);
      context.fillStyle = "#d4fff7";
      context.fill();
      show("reading-time", point[0].toFixed(0) + " s");
      show("reading-value", point[1].toExponential(3));
    } else {
      show("reading-time", "");
      show("reading-value", "");
    }
  }

  function superscript(value) {
    return String(value).split("").map(char => ({"-":"⁻","0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵","6":"⁶","7":"⁷","8":"⁸","9":"⁹"})[char]).join("");
  }

  function hoverAt(event) {
    const g = geometry();
    const px = event.clientX - canvas.getBoundingClientRect().left;
    const time = (px - g.left) / (g.right - g.left) * sample.duration;
    if (px < g.left || px > g.right) {
      hover = -1;
    } else {
      let best = 0;
      sample.points.forEach((point, index) => {
        if (Math.abs(point[0] - time) < Math.abs(sample.points[best][0] - time)) best = index;
      });
      hover = best;
    }
    drawWave();
  }

  function moveLens() {
    const active = document.querySelector("nav button.active");
    const lens = document.querySelector(".nav-lens");
    lens.style.width = active.offsetWidth + "px";
    lens.style.height = active.offsetHeight + "px";
    lens.style.transform = "translateY(" + (active.offsetTop - 5) + "px)";
  }

  function selectView(button) {
    const view = button.dataset.view;
    show("current-view", button.textContent.trim());
    document.querySelectorAll("nav button").forEach(item => {
      const selected = item === button;
      item.classList.toggle("active", selected);
      item.setAttribute("aria-pressed", String(selected));
    });
    document.querySelectorAll(".view").forEach(section => {
      section.hidden = section.id !== view;
      section.classList.toggle("active", section.id === view);
    });
    moveLens();
    if (view === "diagnosis") drawWave();
  }

  function breathe(now) {
    if (!motionEnabled || document.hidden) return;
    root.style.setProperty("--breath", ((Math.sin(now / 7000 * Math.PI * 2 - Math.PI / 2) + 1) / 2).toFixed(4));
    frame = requestAnimationFrame(breathe);
  }

  function setMotion(enabled) {
    motionEnabled = enabled;
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    root.classList.toggle("paused", !enabled);
    motionButton.setAttribute("aria-pressed", String(enabled));
    motionButton.setAttribute("aria-label", enabled ? "暂停呼吸动态" : "开启呼吸动态");
    show("motion-label", enabled ? "动态开启" : "动态已暂停");
    if (enabled && !document.hidden) frame = requestAnimationFrame(breathe);
  }

  const modelNames = {random_forest:"随机森林",rbf_svm:"RBF-SVM",statistics:"仅统计分支",temporal:"仅时序分支",concat:"双分支拼接",mstf:"MSTF-AD"};
  const modelBars = document.getElementById("model-bars");
  data.models.forEach(model => {
    const row = document.createElement("div");
    row.className = "model-row";
    row.innerHTML = '<span class="model-name"></span><div class="model-track"><i></i></div><strong class="model-recall"></strong><span class="model-fpr"></span>';
    row.querySelector(".model-name").textContent = modelNames[model.model];
    row.querySelector(".model-track i").style.width = (model.recall * 100) + "%";
    row.querySelector(".model-recall").textContent = (model.recall * 100).toFixed(2) + "%";
    row.querySelector(".model-fpr").textContent = "误报率 " + (model.fpr * 100).toFixed(2) + "%";
    modelBars.append(row);
  });
  const policyNames = {fixed:"固定阈值",rolling_quantile:"滚动分位数",rolling_median_shift:"滚动中位数平移"};
  const fixedPolicy = data.alerts.find(row => row.policy === "fixed");
  const rollingPolicy = data.alerts.find(row => row.policy === "rolling_quantile");
  show("overview-segments", data.overview.segments.toLocaleString());
  show("overview-channels", data.overview.channels);
  show("overview-windows", data.overview.windows.toLocaleString());
  show("overview-events", rollingPolicy.anomaly_hit_anywhere + " / " + rollingPolicy.anomaly_events);
  show("overview-reduction", (100 * (1 - rollingPolicy.false_episodes_per_channel_day / fixedPolicy.false_episodes_per_channel_day)).toFixed(1) + "%");
  show("overview-fixed", fixedPolicy.false_episodes_per_channel_day.toFixed(3) + " 次 / 日");
  show("overview-rolling", rollingPolicy.false_episodes_per_channel_day.toFixed(3) + " 次 / 日");
  const overviewWave = document.getElementById("overview-wave");
  const svgNS = "http://www.w3.org/2000/svg";
  const svgNode = (tag, attributes, text) => {
    const node = document.createElementNS(svgNS, tag);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    overviewWave.append(node);
    return node;
  };
  const overviewSample = data.samples["13"];
  const rawValues = overviewSample.points.map(point => point[1]);
  const rawMin = Math.min(...rawValues), rawMax = Math.max(...rawValues);
  const overviewX = time => 49 + time / overviewSample.duration * 635;
  const overviewY = value => 183 - (value - rawMin) / (rawMax - rawMin) * 153;
  for (let index = 0; index <= 4; index++) {
    const value = rawMin + (rawMax - rawMin) * index / 4;
    const y = overviewY(value);
    svgNode("line", {x1:49,x2:684,y1:y,y2:y,stroke:"#afdae012"});
    svgNode("text", {x:36,y:y+4,"text-anchor":"end",fill:"#9db5c4","font-size":10}, (value * 1e5).toFixed(1));
  }
  for (let index = 0; index <= 5; index++) {
    const time = overviewSample.duration * index / 5;
    svgNode("text", {x:overviewX(time),y:209,"text-anchor":"middle",fill:"#9db5c4","font-size":10}, time.toFixed(0) + " s");
  }
  svgNode("text", {x:13,y:13,fill:"#9db5c4","font-size":10}, "遥测值 × 10⁻⁵");
  let waveformPath = "";
  overviewSample.points.forEach((point, index) => {
    const startsRun = index === 0 || point[0] - overviewSample.points[index - 1][0] > 3 * overviewSample.sampling;
    waveformPath += (startsRun ? "M" : "L") + overviewX(point[0]).toFixed(2) + "," + overviewY(point[1]).toFixed(2);
  });
  svgNode("path", {d:waveformPath,fill:"none",stroke:"#99dfd8","stroke-width":1.9,"stroke-linecap":"round","stroke-linejoin":"round",class:"overview-signal-line"});
  const coverageMax = Math.max(...data.overview.coverage.map(row => row.normal + row.anomaly));
  data.overview.coverage.forEach(channel => {
    const row = document.createElement("div");
    row.className = "coverage-row";
    row.innerHTML = '<span></span><div class="coverage-track"><i></i><b></b></div><small></small>';
    row.querySelector("span").textContent = channel.channel;
    row.querySelector("small").textContent = channel.normal + channel.anomaly;
    row.querySelector("i").style.width = channel.normal / coverageMax * 100 + "%";
    row.querySelector("b").style.width = channel.anomaly / coverageMax * 100 + "%";
    row.setAttribute("aria-label", channel.channel + "：正常 " + channel.normal + "，异常 " + channel.anomaly);
    document.getElementById("coverage-bars").append(row);
  });
  const maxAlerts = Math.max(...data.alerts.map(row => row.false_episodes_per_channel_day));
  data.alerts.forEach(policy => {
    const row = document.createElement("div");
    row.className = "alert-row";
    row.innerHTML = '<div class="alert-row-head"><span></span><strong></strong></div><div class="alert-track"><span></span></div><small></small>';
    row.querySelector(".alert-row-head span").textContent = policyNames[policy.policy];
    row.querySelector("strong").textContent = policy.false_episodes_per_channel_day.toFixed(3) + " 次 / 日";
    row.querySelector(".alert-track span").style.width = (policy.false_episodes_per_channel_day / maxAlerts * 100) + "%";
    row.querySelector("small").textContent = "异常检出 " + policy.anomaly_hit_anywhere + " / " + policy.anomaly_events +
      " · 稀有正常事件触发 " + policy.rare_hit_anywhere + " / " + policy.rare_events;
    document.getElementById("alert-bars").append(row);
    const overviewRow = row.cloneNode(true);
    overviewRow.querySelector("small").textContent = "稀有正常事件触发 " + policy.rare_hit_anywhere + " / " + policy.rare_events;
    document.getElementById("overview-policies").append(overviewRow);
  });
  canvas.tabIndex = 0;
  canvas.addEventListener("pointermove", hoverAt);
  canvas.addEventListener("pointerleave", () => { hover = -1; drawWave(); });
  canvas.addEventListener("keydown", event => {
    if (!["ArrowLeft","ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    hover = Math.max(0, Math.min(sample.points.length - 1, hover + (event.key === "ArrowRight" ? 1 : -1)));
    drawWave();
  });
  sampleControl.addEventListener("change", updateSample);
  document.querySelectorAll("nav button").forEach(button => button.addEventListener("click", () => selectView(button)));
  motionButton.addEventListener("click", () => setMotion(!motionEnabled));
  document.addEventListener("visibilitychange", () => setMotion(motionEnabled));
  reduceMotion.addEventListener("change", event => setMotion(!event.matches));
  document.querySelector(".identity").addEventListener("click", () => selectView(document.querySelector('button[data-view="overview"]')));
  document.querySelectorAll("button[data-open]").forEach(button => button.addEventListener("click", () => selectView(document.querySelector('nav button[data-view="' + button.dataset.open + '"]'))));
  new ResizeObserver(() => { moveLens(); if (!document.getElementById("diagnosis").hidden) drawWave(); }).observe(document.querySelector("main"));
  document.fonts.ready.then(() => { moveLens(); drawWave(); });
  updateSample();
  moveLens();
  setMotion(motionEnabled);
})();
