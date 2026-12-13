(async () => {
  "use strict";
  const root = document.documentElement;
  const $ = id => document.getElementById(id);
  const pct = value => (value * 100).toFixed(2) + "%";
  const downloadUrl = params => "/api/download?" + new URLSearchParams(params);
  function link(id, params) { $(id).href = downloadUrl(params); $(id).removeAttribute("aria-disabled"); }
  function disableLink(id) { $(id).removeAttribute("href"); $(id).setAttribute("aria-disabled", "true"); }
  async function request(path, params = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 20000);
    let response;
    try {
      response = await fetch(path + "?" + new URLSearchParams(params), {cache:"no-store", signal:controller.signal});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "数据读取失败，请重试。");
      return result;
    } catch (error) {
      if (!response || error.name === "AbortError") throw new Error("连接已中断或超时，请确认启动窗口仍在运行，然后重试。");
      throw error;
    } finally { clearTimeout(timeout); }
  }
  $("retry").addEventListener("click", () => location.reload());
  let data;
  try { data = await request("/api/bootstrap"); }
  catch (error) {
    $("app-error").hidden = false;
    $("app-error-text").textContent = error.message;
    $("system-status").textContent = "连接失败";
    $("app-main").setAttribute("aria-busy", "false");
    return;
  }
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
    hover = -1;
    const alarm = sample.score > sample.threshold;
    const agrees = Number(alarm) === sample.anomaly;
    show("verdict", alarm ? "异常片段" : "正常片段");
    show("agreement", agrees ? "判定与人工标注一致" : alarm ? "误报告警，建议复查" : "本片段出现漏报");
    show("score", sample.score.toFixed(4));
    show("threshold", sample.threshold.toFixed(4));
    show("truth", sample.anomaly ? "异常" : "正常");
    show("points", sample.points.length.toLocaleString());
    show("duration", sample.duration.toFixed(0) + " s");
    show("cadence", sample.sampling + " s");
    show("sample-note", "片段 " + sample.segment + " / " + sample.channel + " / 实际观测时间轴");
    show("source-channel", sample.channel);
    show("inference-protocol", "本次推理 " + sample.inference_ms.toFixed(1) + " ms / seed 42 / " + (sample.budget * 100).toFixed(0) + "% 校准预算");
    const color = alarm ? "#eeb58f" : "#80dfd1";
    const title = document.getElementById("verdict");
    title.style.color = color;
    document.getElementById("verdict-mark").style.background = color;
    document.getElementById("verdict-mark").style.boxShadow = "0 0 12px " + color + "45";
    const low = -8;
    const high = 12;
    const fraction = value => Math.max(0, Math.min(1, (value - low) / (high - low))) * 100;
    document.getElementById("score-fill").style.width = fraction(sample.score) + "%";
    document.getElementById("threshold-mark").style.left = fraction(sample.threshold) + "%";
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
    const left = width < 450 ? 58 : 68;
    const right = width - 24;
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
    context.font = '14px Geist, "Microsoft YaHei", sans-serif';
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
    window.scrollTo(0, 0);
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

  const modelNames = data.metadata.model_names;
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
  const overviewX = time => 72 + time / overviewSample.duration * 606;
  const overviewY = value => 183 - (value - rawMin) / (rawMax - rawMin) * 153;
  for (let index = 0; index <= 4; index++) {
    const value = rawMin + (rawMax - rawMin) * index / 4;
    const y = overviewY(value);
    svgNode("line", {x1:72,x2:678,y1:y,y2:y,stroke:"#afdae012"});
    svgNode("text", {x:60,y:y+4,"text-anchor":"end",fill:"#9db5c4","font-size":14}, (value * 1e5).toFixed(1));
  }
  for (let index = 0; index <= 5; index++) {
    const time = overviewSample.duration * index / 5;
    svgNode("text", {x:overviewX(time),y:209,"text-anchor":"middle",fill:"#9db5c4","font-size":14}, time.toFixed(0) + " s");
  }
  svgNode("text", {x:13,y:13,fill:"#9db5c4","font-size":14}, "遥测值 × 10⁻⁵");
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

  function table(target, headers, rows) {
    const container = $(target);
    container.replaceChildren();
    if (!rows.length) {
      const message = document.createElement("p");
      message.className = "empty-state";
      message.textContent = "当前条件下没有记录。";
      container.append(message);
      return;
    }
    const element = document.createElement("table");
    const head = element.createTHead().insertRow();
    headers.forEach(header => {
      const cell = document.createElement("th");
      cell.scope = "col"; cell.textContent = header; head.append(cell);
    });
    const body = element.createTBody();
    rows.forEach(values => {
      const row = body.insertRow();
      values.forEach(value => { row.insertCell().textContent = value == null ? "—" : value; });
    });
    container.append(element);
  }

  function selectOptions(id, options) {
    $(id).replaceChildren(...options.map(([value, name]) => {
      const option = document.createElement("option");
      option.value = value; option.textContent = name; return option;
    }));
  }

  let catalogVersion = 0, diagnosisVersion = 0, catalogCount = 0;
  let currentExplanation = null, allAttributions = false;
  const signedContribution = value => (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(3);
  function resetExplanation() {
    currentExplanation = null; allAttributions = false;
    $("explanation-result").hidden = true;
    $("explain").disabled = true;
    $("explain").textContent = "查看判定依据";
    show("explanation-status", "点击查看统计特征与波形位置的贡献。");
    disableLink("explanation-features-download"); disableLink("explanation-time-download");
  }
  function renderAttributionBars() {
    if (!currentExplanation) return;
    const rows = currentExplanation.features;
    const maximum = Math.max(...rows.map(row => Math.abs(row.contribution))) || 1;
    $("attribution-bars").replaceChildren();
    rows.slice(0, allAttributions ? 18 : 10).forEach(item => {
      const row = document.createElement("div"); row.className = "attribution-row";
      const name = document.createElement("span"); name.textContent = item.label;
      const track = document.createElement("div"); track.className = "attribution-track";
      const bar = document.createElement("i");
      const width = Math.abs(item.contribution) / maximum * 49;
      bar.style.width = width + "%";
      bar.style.left = (item.contribution >= 0 ? 50 : 50-width) + "%";
      if (item.contribution < 0) bar.className = "negative";
      track.append(bar);
      const value = document.createElement("strong"); value.textContent = signedContribution(item.contribution);
      value.className = item.contribution >= 0 ? "contribution-positive" : "contribution-negative";
      row.title = item.feature + " / 当前值 " + Number(item.value).toPrecision(5) + " / 参考值 " + Number(item.reference_value).toPrecision(5);
      row.append(name, track, value); $("attribution-bars").append(row);
    });
    $("toggle-attributions").textContent = allAttributions ? "收起为前 10 项" : "展开全部 18 项";
    $("toggle-attributions").setAttribute("aria-expanded", String(allAttributions));
  }
  function renderAttributionTime(result) {
    const svg = $("attribution-time"); svg.replaceChildren();
    const append = (tag, attributes, content) => {
      const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
      if (content !== undefined) element.textContent = content;
      svg.append(element); return element;
    };
    const rows = result.timeline, maximum = Math.max(...rows.map(row => Math.abs(row.contribution))) || 1;
    const left = 78, right = 605, middle = 120, height = 84;
    const duration = rows[rows.length-1].time || 1;
    for (const ratio of [-1, 0, 1]) {
      const y = middle-ratio*height;
      append("line", {x1:left, x2:right, y1:y, y2:y, stroke:ratio ? "#afdae015" : "#afdae04a"});
      append("text", {x:left-9, y:y+4, "text-anchor":"end", fill:"#9eb4c5", "font-size":14}, ratio ? (ratio*maximum).toFixed(2) : "0");
    }
    rows.forEach(row => {
      if (!row.observed) return;
      const y = row.contribution / maximum * height;
      const bar = append("rect", {x:left+row.time/duration*(right-left)-1.4, y:y >= 0 ? middle-y : middle,
        width:Math.max(1, (right-left)/rows.length-.9), height:Math.abs(y), rx:.7,
        fill:row.contribution >= 0 ? "#eeb58f" : "#80dfd1", opacity:.88});
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent = row.time.toFixed(2) + " 秒 / 编码位置 " + row.position + " / 贡献 " + signedContribution(row.contribution);
      bar.append(title);
    });
    for (let i=0; i<=4; i++) append("text", {x:left+i/4*(right-left), y:233, "text-anchor":"middle", fill:"#9eb4c5", "font-size":14}, (duration*i/4).toFixed(0)+" s");
  }
  async function loadExplanation() {
    const version = diagnosisVersion, id = sampleControl.value, budget = $("diagnosis-budget").value;
    if (!id || $("diagnosis-result").hidden) return;
    $("explain").disabled = true; $("explain").textContent = "正在计算…";
    show("explanation-status", "正在沿正常参考到当前输入的路径计算分数贡献…");
    try {
      const result = await request("/api/explanation", {id, budget});
      if (version !== diagnosisVersion || id !== sampleControl.value) return;
      currentExplanation = result; allAttributions = false;
      $("explanation-result").hidden = false;
      show("explanation-reference", "片段 " + result.reference.segment);
      for (const [name, value] of [["explanation-temporal", result.branches.sequence], ["explanation-statistical", result.branches.statistics]]) {
        show(name, signedContribution(value)); $(name).className = value >= 0 ? "positive" : "negative";
      }
      show("explanation-quality", result.converged ? "通过" : "误差偏大");
      $("explanation-quality").className = result.converged ? "negative" : "positive";
      show("explanation-status", "片段 " + result.segment + " / " + result.channel + " / 参考仅取拟合集正常片段 / " + result.elapsed_ms.toFixed(1) + " ms");
      show("explanation-method", "Integrated Gradients / " + result.integration_steps + " 个积分位置。当前分数 " + result.score.toFixed(4) +
        "，参考分数 " + result.reference_score.toFixed(4) + "，分数变化 " + signedContribution(result.score_difference) +
        "，贡献合计 " + signedContribution(result.attribution_sum) + "，数值残差 " + result.residual.toExponential(2) + "。" +
        (result.converged ? "积分误差在当前容差范围内。" : "积分误差超过容差，贡献排序仅供谨慎参考。"));
      renderAttributionBars(); renderAttributionTime(result);
      link("explanation-features-download", {kind:"explanation_features", id, budget});
      link("explanation-time-download", {kind:"explanation_timeline", id, budget});
    } catch (error) {
      if (version === diagnosisVersion) show("explanation-status", error.message + " 可再次点击查看判定依据。");
    } finally {
      if (version === diagnosisVersion) { $("explain").disabled = false; $("explain").textContent = currentExplanation ? "重新计算解释" : "查看判定依据"; }
    }
  }
  $("explain").addEventListener("click", loadExplanation);
  $("toggle-attributions").addEventListener("click", () => { allAttributions = !allAttributions; renderAttributionBars(); });
  function diagnosisParams() {
    return {channel:$("channel").value, category:$("category").value, budget:$("diagnosis-budget").value};
  }
  async function loadCatalog() {
    const version = ++catalogVersion;
    ++diagnosisVersion;
    resetExplanation();
    const previous = sampleControl.value || "13";
    const params = diagnosisParams();
    $("diagnosis-result").hidden = true;
    $("rerun").disabled = true;
    disableLink("segment-download"); disableLink("catalog-download");
    show("diagnosis-status", "正在筛选官方测试片段…");
    try {
      const result = await request("/api/segments", params);
      if (version !== catalogVersion) return;
      catalogCount = result.count;
      selectOptions("sample", result.segments.map(row => [String(row.segment), "片段 " + row.segment + " / " + row.channel + " / " + row.len + " 点"]));
      link("catalog-download", {kind:"catalog", ...params});
      if (!result.count) {
        show("diagnosis-status", "当前通道、样本类型与预算下没有片段，请更换筛选条件。");
        return;
      }
      if (result.segments.some(row => String(row.segment) === previous)) sampleControl.value = previous;
      await loadDiagnosis();
    } catch (error) {
      if (version !== catalogVersion) return;
      sampleControl.replaceChildren();
      show("diagnosis-status", error.message);
    } finally {
      if (version === catalogVersion) $("rerun").disabled = false;
    }
  }

  async function loadDiagnosis() {
    const version = ++diagnosisVersion;
    resetExplanation();
    const id = sampleControl.value;
    if (!id) return;
    const budget = $("diagnosis-budget").value;
    $("diagnosis-result").hidden = true;
    $("rerun").disabled = true;
    disableLink("segment-download");
    show("diagnosis-status", "正在用 MSTF-AD 计算片段 " + id + "…");
    try {
      const result = await request("/api/diagnosis", {id, budget});
      if (version !== diagnosisVersion) return;
      sample = result;
      $("diagnosis-result").hidden = false;
      updateSample();
      $("explain").disabled = false;
      show("diagnosis-status", catalogCount + " / " + data.metadata.test_count + " 个测试片段符合筛选 · " + new Date(result.inferred_at).toLocaleTimeString("zh-CN") + " 检测完成");
      link("segment-download", {kind:"segment", id, budget});
      table("feature-table", ["统计特征", "实测值"], Object.entries(result.features).map(([key,value]) => [key, Number(value).toPrecision(7)]));
      const settings = {variant:"模型", seed:"随机种子", length:"编码位置数", epochs:"训练轮数", n_fit:"拟合片段数", n_calibration:"校准片段数", score_type:"分数类型"};
      $("model-settings").textContent = Object.entries(result.settings).map(([key,value]) => settings[key] + "：" + value).join(" / ");
    } catch (error) {
      if (version === diagnosisVersion) show("diagnosis-status", error.message);
    } finally {
      if (version === diagnosisVersion) $("rerun").disabled = false;
    }
  }

  let modelVersion = 0;
  const defaultModels = ["logistic_regression", "random_forest", "rbf_svm", "isolation_forest", "xgboost", "cnn", "lstm", "tcn", "transformer", "mstf"];
  function buildModelOptions() {
    const previous = Array.from($("model-options").querySelectorAll("input:checked"), input => input.value);
    const selected = previous.length ? previous : defaultModels;
    $("model-options").replaceChildren(...data.metadata.models[$("model-stage").value].map(model => {
      const label = document.createElement("label");
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox"; checkbox.value = model; checkbox.checked = selected.includes(model);
      checkbox.addEventListener("change", loadModels);
      label.append(checkbox, document.createTextNode(modelNames[model] || model));
      return label;
    }));
  }
  function modelParams() {
    return {stage:$("model-stage").value, budget:$("model-budget").value,
      models:Array.from($("model-options").querySelectorAll("input:checked"), item => item.value).join(",")};
  }
  async function loadModels() {
    const version = ++modelVersion;
    const params = modelParams();
    $("model-results").hidden = true;
    disableLink("models-download");
    show("model-eyebrow", "OPSSAT-AD / " + (params.stage === "test" ? "官方测试" : "开发验证"));
    show("model-sample-count", params.stage === "test" ? "529 段" : "319 段");
    if (!params.models) { show("models-status", "请选择至少一个模型。"); return; }
    show("models-status", "正在读取实验结果…");
    try {
      const result = await request("/api/models", params);
      if (version !== modelVersion) return;
      $("model-bars").replaceChildren();
      result.models.forEach(model => {
        const row = document.createElement("div"); row.className = "model-row";
        row.innerHTML = '<span class="model-name"></span><div class="model-track"><i></i></div><strong class="model-recall"></strong><span class="model-fpr"></span>';
        row.querySelector(".model-name").textContent = modelNames[model.model] || model.model;
        row.querySelector(".model-track i").style.width = pct(model.recall);
        row.querySelector(".model-recall").textContent = pct(model.recall);
        row.querySelector(".model-fpr").textContent = "误报率 " + pct(model.fpr);
        $("model-bars").append(row);
      });
      table("model-summary", ["模型", "召回率", "误报率", "AP", "F0.5"], result.models.map(row => [
        modelNames[row.model] || row.model, pct(row.recall) + " ± " + pct(row.recall_std),
        pct(row.fpr) + " ± " + pct(row.fpr_std), row.average_precision.toFixed(4) + " ± " + row.average_precision_std.toFixed(4),
        pct(row.f0_5) + " ± " + pct(row.f0_5_std)]));
      table("model-runs", ["模型", "种子", "校准 FPR", "阈值", "TN", "FP", "FN", "TP"], result.runs.map(row => [
        modelNames[row.model] || row.model, row.seed, pct(row.calibration_fpr), row.threshold.toPrecision(6), row.tn, row.fp, row.fn, row.tp]));
      show("models-status", result.models.length + " 个配置（其中 " + result.independent_baselines + " 个独立基线）/ " + result.runs.length + " 条逐次实验记录 / " + (Number(params.budget) * 100) + "% 校准预算");
      $("model-results").hidden = false;
      link("models-download", {kind:"models", ...params});
    } catch (error) { if (version === modelVersion) show("models-status", error.message); }
  }

  let alertVersion = 0, currentEvents = [];
  let sensitivityVersion = 0;
  async function loadSensitivity() {
    const version = ++sensitivityVersion;
    const params = {factor:$("sensitivity-factor").value, budget:$("sensitivity-budget").value};
    $("sensitivity-results").hidden = true;
    disableLink("sensitivity-download"); disableLink("thresholds-download");
    show("sensitivity-status", "正在读取参数实验…");
    try {
      const result = await request("/api/sensitivity", params);
      if (version !== sensitivityVersion) return;
      if (!result.available) { show("sensitivity-status", "参数实验尚未完成，完成后重启系统即可读取。"); return; }
      const factorNames = {length:"序列长度", learning_rate:"学习率", dropout:"Dropout", positive_weight:"正样本权重"};
      const formatValue = row => Number(row.value.toPrecision(4)).toString() + (row.reference ? "（参考）" : "");
      const chart = $("sensitivity-chart"); chart.replaceChildren();
      const ns = "http://www.w3.org/2000/svg";
      const add = (tag, attrs, text) => {
        const node = document.createElementNS(ns, tag);
        Object.entries(attrs).forEach(([key,value]) => node.setAttribute(key,value));
        if (text !== undefined) node.textContent = text;
        chart.append(node); return node;
      };
      const y = value => 225 - value * 185;
      const x = index => 85 + index * 575 / Math.max(1,result.settings.length - 1);
      [0,.25,.5,.75,1].forEach(value => {
        add("line", {x1:55,x2:720,y1:y(value),y2:y(value),stroke:"#b9d9e116"});
        add("text", {x:43,y:y(value)+4,"text-anchor":"end",fill:"#a3bdcc","font-size":14}, (value * 100).toFixed(0) + "%");
      });
      [{field:"recall",color:"#96dfd0",label:"召回率"},{field:"fpr",color:"#d8b093",label:"误报率"}].forEach((series, seriesIndex) => {
        const line = result.settings.map((row,index) => [x(index), y(row[series.field])].join(",")).join(" ");
        add("polyline", {points:line,fill:"none",stroke:series.color,"stroke-width":1.7});
        result.settings.forEach((row,index) => {
          const top = y(row[series.field] + row[series.field + "_std"]);
          const bottom = y(row[series.field] - row[series.field + "_std"]);
          add("line", {x1:x(index),x2:x(index),y1:top,y2:bottom,stroke:series.color});
          [top,bottom].forEach(height => add("line", {x1:x(index)-4,x2:x(index)+4,y1:height,y2:height,stroke:series.color}));
          const point = add("circle", {cx:x(index),cy:y(row[series.field]),r:3.5,fill:series.color});
          const tooltip = document.createElementNS(ns,"title");
          tooltip.textContent = formatValue(row) + " / " + series.label + " " + pct(row[series.field]) + " ± " + pct(row[series.field + "_std"]);
          point.append(tooltip);
        });
        add("circle", {cx:520+seriesIndex*100,cy:14,r:3,fill:series.color});
        add("text", {x:531+seriesIndex*100,y:18,fill:"#bcd2dc","font-size":14}, series.label);
      });
      result.settings.forEach((row,index) => add("text", {x:x(index),y:253,"text-anchor":"middle",fill:"#aec6d3","font-size":14}, formatValue(row)));
      table("sensitivity-table", [factorNames[params.factor], "召回率 ± 标准差", "误报率 ± 标准差", "AP ± 标准差", "训练次数"], result.settings.map(row => [
        formatValue(row), pct(row.recall) + " ± " + pct(row.recall_std), pct(row.fpr) + " ± " + pct(row.fpr_std),
        row.average_precision.toFixed(4) + " ± " + row.average_precision_std.toFixed(4), row.runs]));
      const policies = {default:"默认概率 0.5（logit 0）", calibration_f1:"校准集 F1 最优", calibration_f0_5:"校准集 F0.5 最优", "fpr_0.01":"1% 校准误报约束", "fpr_0.05":"5% 校准误报约束", "fpr_0.1":"10% 校准误报约束"};
      table("thresholds-table", ["阈值规则", "校准误报率", "验证误报率", "验证召回率", "验证 F0.5"], result.thresholds.map(row => [
        policies[row.policy] || row.policy, pct(row.calibration_fpr), pct(row.fpr), pct(row.recall), pct(row.f0_5)]));
      show("sensitivity-status", factorNames[params.factor] + " / " + result.settings.length + " 组参数 / " + result.runs.length + " 次训练结果 · 仅开发验证集");
      $("sensitivity-results").hidden = false;
      link("sensitivity-download", {kind:"sensitivity",...params});
      link("thresholds-download", {kind:"thresholds"});
    } catch (error) { if (version === sensitivityVersion) show("sensitivity-status", error.message); }
  }
  function alertParams() { return {scope:$("alert-scope").value, budget:$("alert-budget").value, model:$("alert-model").value}; }
  function renderEvents() {
    const category = $("event-category").value;
    const search = $("event-search").value.trim().toLowerCase();
    const rows = currentEvents.filter(row => (category === "all" || row.category === category) && row.event_id.toLowerCase().includes(search));
    show("event-count", rows.length + " / " + currentEvents.length + " 个唯一事件");
    const trigger = value => value === undefined ? "无记录" : value ? "触发" : "未触发";
    table("event-table", ["事件 ID", "事件类别", "固定阈值", "滚动分位数", "滚动中位数平移"], rows.map(row => [
      row.event_id, row.category === "Anomaly" ? "真正异常" : "稀有正常事件", trigger(row.fixed), trigger(row.rolling_quantile), trigger(row.rolling_median_shift)]));
  }
  async function loadAlerts() {
    const version = ++alertVersion;
    const params = alertParams();
    $("alert-results").hidden = true;
    disableLink("alerts-download"); disableLink("events-download");
    show("alerts-status", "正在读取连续回放记录…");
    try {
      const result = await request("/api/alerts", params);
      if (version !== alertVersion) return;
      const fixed = result.policies.find(row => row.policy === "fixed");
      const rolling = result.policies.find(row => row.policy === "rolling_quantile");
      show("alert-windows", rolling.valid_windows.toLocaleString());
      show("alert-anomalies", rolling.anomaly_hit_anywhere + " / " + rolling.anomaly_events);
      show("alert-rare", rolling.rare_hit_anywhere + " / " + rolling.rare_events);
      show("alert-false", rolling.false_episodes_per_channel_day.toFixed(3));
      const reduction = fixed.false_episodes_per_channel_day ? 1 - rolling.false_episodes_per_channel_day / fixed.false_episodes_per_channel_day : null;
      show("alert-change", reduction === null ? "—" : (Math.abs(reduction) * 100).toFixed(1) + "%");
      show("alert-change-label", reduction === null ? "固定策略未产生误报，无法计算相对变化" : "每有效通道日误报告警" + (reduction >= 0 ? "下降" : "上升"));
      // Compare event IDs, not just totals: equal counts can hide exchanged detections.
      const kept = result.events.filter(row => row.category === "Anomaly" && row.fixed && row.rolling_quantile).length;
      const gained = result.events.filter(row => row.category === "Anomaly" && !row.fixed && row.rolling_quantile).length;
      const lost = result.events.filter(row => row.category === "Anomaly" && row.fixed && !row.rolling_quantile).length;
      show("alert-tradeoff", "保留固定策略检出的 " + kept + " 个异常，新增 " + gained + " 个，丢失 " + lost + " 个。稀有正常事件触发 " + fixed.rare_hit_anywhere + " → " + rolling.rare_hit_anywhere + " 个。");
      show("alert-protocol", result.note);
      $("alert-bars").replaceChildren();
      const maximum = Math.max(...result.policies.map(row => row.false_episodes_per_channel_day), 1e-12);
      result.policies.forEach(policy => {
        const row = document.createElement("div"); row.className = "alert-row";
        row.innerHTML = '<div class="alert-row-head"><span></span><strong></strong></div><div class="alert-track"><span></span></div><small></small>';
        row.querySelector(".alert-row-head span").textContent = policyNames[policy.policy];
        row.querySelector("strong").textContent = policy.false_episodes_per_channel_day.toFixed(3) + " 次 / 日";
        row.querySelector(".alert-track span").style.width = (policy.false_episodes_per_channel_day / maximum * 100) + "%";
        row.querySelector("small").textContent = "异常检出 " + policy.anomaly_hit_anywhere + " / " + policy.anomaly_events + " · 稀有正常事件触发 " + policy.rare_hit_anywhere + " / " + policy.rare_events;
        $("alert-bars").append(row);
      });
      table("alert-summary", ["策略", "窗口误报率", "误报告警 / 有效通道日", "异常检出", "稀有正常事件触发"], result.policies.map(row => [
        policyNames[row.policy], pct(row.window_fpr), row.false_episodes_per_channel_day.toFixed(3), row.anomaly_hit_anywhere + " / " + row.anomaly_events, row.rare_hit_anywhere + " / " + row.rare_events]));
      currentEvents = result.events; renderEvents();
      show("alerts-status", (params.scope === "group" ? "六通道汇总" : params.scope.replace("channel_", "通道 ")) + " / " + modelNames[params.model] + " / " + (Number(params.budget) * 100).toFixed(1) + "% 校准预算");
      $("alert-results").hidden = false;
      link("alerts-download", {kind:"alerts", ...params});
      link("events-download", {kind:"events", ...params});
    } catch (error) { if (version === alertVersion) show("alerts-status", error.message); }
  }
  canvas.tabIndex = 0;
  canvas.addEventListener("pointermove", hoverAt);
  canvas.addEventListener("pointerleave", () => { hover = -1; drawWave(); });
  canvas.addEventListener("keydown", event => {
    if (!["ArrowLeft","ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    hover = Math.max(0, Math.min(sample.points.length - 1, hover + (event.key === "ArrowRight" ? 1 : -1)));
    drawWave();
  });
  sampleControl.addEventListener("change", loadDiagnosis);
  document.querySelectorAll("nav button").forEach(button => button.addEventListener("click", () => selectView(button)));
  motionButton.addEventListener("click", () => setMotion(!motionEnabled));
  document.addEventListener("visibilitychange", () => setMotion(motionEnabled));
  reduceMotion.addEventListener("change", event => setMotion(!event.matches));
  document.querySelector(".identity").addEventListener("click", () => selectView(document.querySelector('button[data-view="overview"]')));
  document.querySelectorAll("button[data-open]").forEach(button => button.addEventListener("click", () => selectView(document.querySelector('nav button[data-view="' + button.dataset.open + '"]'))));
  new ResizeObserver(() => { moveLens(); if (!document.getElementById("diagnosis").hidden) drawWave(); }).observe(document.querySelector("main"));
  document.fonts.ready.then(() => { moveLens(); drawWave(); });
  selectOptions("channel", [["all", "全部通道"], ...data.metadata.channels.map(channel => [channel,channel])]);
  $("threshold-info").hidden = new Set(Object.values(data.metadata.thresholds)).size !== 1;
  selectOptions("alert-model", data.metadata.esa_models.map(model => [model,modelNames[model]]));
  ["channel", "category", "diagnosis-budget"].forEach(id => $(id).addEventListener("change", loadCatalog));
  $("rerun").addEventListener("click", loadCatalog);
  $("model-stage").addEventListener("change", () => { buildModelOptions(); loadModels(); });
  $("model-budget").addEventListener("change", loadModels);
  ["sensitivity-factor", "sensitivity-budget"].forEach(id => $(id).addEventListener("change", loadSensitivity));
  ["alert-scope", "alert-budget", "alert-model"].forEach(id => $(id).addEventListener("change", loadAlerts));
  $("event-category").addEventListener("change", renderEvents);
  $("event-search").addEventListener("input", renderEvents);
  buildModelOptions();
  ["diagnosis-filters", "model-filters", "alert-filters"].forEach(id => { $(id).disabled = false; });
  moveLens();
  setMotion(motionEnabled);
  await Promise.all([loadCatalog(), loadModels(), loadAlerts(), loadSensitivity()]);
  show("system-status", "数据已就绪 · 本机模型推理");
  $("app-main").setAttribute("aria-busy", "false");
})();

// SVG viewBoxes scale geometries; keep text legible in actual screen pixels.
(() => {
  const charts = document.querySelectorAll('.plot-scroll svg');
  function sizeLabels(svg) {
    const width = svg.getBoundingClientRect().width;
    if (!width || !svg.viewBox.baseVal.width) return;
    const size = 14 * svg.viewBox.baseVal.width / width;
    svg.querySelectorAll('text').forEach(text => text.setAttribute('font-size', size.toFixed(2)));
  }
  charts.forEach(svg => {
    new ResizeObserver(() => sizeLabels(svg)).observe(svg);
    new MutationObserver(() => sizeLabels(svg)).observe(svg, {childList:true, subtree:true});
  });
})();
