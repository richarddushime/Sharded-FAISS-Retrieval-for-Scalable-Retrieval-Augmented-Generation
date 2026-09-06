// Sharded FAISS dashboard — vanilla JS, hand-rolled SVG charts (no CDN deps).
"use strict";

const NS = "http://www.w3.org/2000/svg";
const MAX_POINTS = 60;
const tooltipEl = document.getElementById("tooltip");

// Overwritten by /api/corpus with docs/proposal_accepted.tex Table 1's own
// target thresholds, so the KPI row can show whether the live numbers clear
// the proposal's stated success criteria, not just display them in isolation.
let TARGETS = { recall10_min: 0.92, p99_ms_max: 50.0, qps_min: 5000.0 };

// ---------- theme ----------
(function themeInit() {
  const btn = document.getElementById("theme-toggle");
  const order = ["system", "light", "dark"];
  let current = localStorage.getItem("sf-theme") || "system";
  function apply() {
    if (current === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = current;
    btn.textContent = "Theme: " + current;
  }
  apply();
  btn.addEventListener("click", () => {
    current = order[(order.indexOf(current) + 1) % order.length];
    localStorage.setItem("sf-theme", current);
    apply();
  });
})();

// ---------- svg helpers ----------
function el(tag, attrs) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}
function cssVar(name) {
  return getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
}
function fmtCompact(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(1) + "K";
  if (Math.abs(n) >= 100) return n.toFixed(0);
  if (Math.abs(n) >= 1) return n.toFixed(1);
  return n.toFixed(3);
}
function showTooltip(x, y, rowsHtml) {
  tooltipEl.innerHTML = rowsHtml;
  tooltipEl.style.display = "block";
  tooltipEl.style.left = x + 12 + "px";
  tooltipEl.style.top = y + 12 + "px";
}
function hideTooltip() { tooltipEl.style.display = "none"; }

// ---------- line chart: series = [{label, color, points:[{x,y}]}] ----------
function drawLineChart(svg, series, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, h = svg.getAttribute("height") ? +svg.getAttribute("height") : 150;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const padL = 34, padR = 10, padT = 8, padB = 18;
  const plotW = w - padL - padR, plotH = h - padT - padB;

  const allPts = series.flatMap((s) => s.points);
  if (allPts.length < 2) {
    svg.appendChild(el("text", { x: w / 2, y: h / 2, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 11 }));
    svg.lastChild.textContent = "waiting for data…";
    return;
  }
  const xs = allPts.map((p) => p.x), ys = allPts.map((p) => p.y);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...ys);
  let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...ys);
  if (yMax - yMin < 1e-9) { yMax += 1; yMin -= 1; }
  const yPad = (yMax - yMin) * 0.12;
  yMin -= yPad; yMax += yPad;
  if (opts.yMinFloor !== undefined) yMin = Math.max(yMin, opts.yMinFloor);

  const X = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const Y = (y) => padT + plotH - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  // gridlines (3 steps) + y labels
  const steps = 3;
  for (let i = 0; i <= steps; i++) {
    const gy = padT + (plotH / steps) * i;
    svg.appendChild(el("line", { x1: padL, x2: w - padR, y1: gy, y2: gy, stroke: cssVar("--grid"), "stroke-width": 1 }));
    const val = yMax - ((yMax - yMin) / steps) * i;
    const t = el("text", { x: padL - 6, y: gy + 3, "text-anchor": "end", "font-size": 10, fill: cssVar("--text-muted") });
    t.textContent = fmtCompact(val);
    svg.appendChild(t);
  }
  svg.appendChild(el("line", { x1: padL, x2: padL, y1: padT, y2: padT + plotH, stroke: cssVar("--baseline"), "stroke-width": 1 }));

  const hitPoints = [];
  series.forEach((s) => {
    if (s.points.length < 2) return;
    let d = "";
    s.points.forEach((p, i) => { d += (i === 0 ? "M" : "L") + X(p.x).toFixed(1) + "," + Y(p.y).toFixed(1) + " "; });
    svg.appendChild(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }));

    const last = s.points[s.points.length - 1];
    svg.appendChild(el("circle", { cx: X(last.x), cy: Y(last.y), r: 4, fill: s.color, stroke: cssVar("--surface-1"), "stroke-width": 2 }));
    if (opts.endLabel !== false) {
      const lbl = el("text", { x: X(last.x) - 4, y: Y(last.y) - 8, "text-anchor": "end", "font-size": 10, fill: cssVar("--text-secondary"), "font-weight": 600 });
      lbl.textContent = fmtCompact(last.y);
      svg.appendChild(lbl);
    }
    s.points.forEach((p) => hitPoints.push({ x: X(p.x), y: Y(p.y), val: p.y, label: s.label, color: s.color }));
  });

  const hitLayer = el("rect", { x: padL, y: padT, width: plotW, height: plotH, fill: "transparent" });
  svg.appendChild(hitLayer);
  hitLayer.addEventListener("mousemove", (ev) => {
    const rect = svg.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * w;
    let nearest = null, best = Infinity;
    for (const p of hitPoints) { const dx = Math.abs(p.x - mx); if (dx < best) { best = dx; nearest = p; } }
    if (!nearest) return;
    const grouped = hitPoints.filter((p) => Math.abs(p.x - nearest.x) < 0.5);
    const rows = grouped.map((p) => `<div class="row"><span>${p.label ? p.label + ":" : "value"}</span><b>${fmtCompact(p.val)}</b></div>`).join("");
    showTooltip(ev.clientX, ev.clientY, rows);
  });
  hitLayer.addEventListener("mouseleave", hideTooltip);
}

// ---------- bar chart: single series, [{label, value}] ----------
function drawBarChart(svg, items, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, h = svg.getAttribute("height") ? +svg.getAttribute("height") : 150;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const padL = 34, padR = 10, padT = 10, padB = 20;
  const plotW = w - padL - padR, plotH = h - padT - padB;

  if (!items || items.length === 0) {
    const t = el("text", { x: w / 2, y: h / 2, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 11 });
    t.textContent = opts.emptyText || "no data yet";
    svg.appendChild(t);
    return;
  }
  const maxVal = Math.max(...items.map((i) => i.value)) * 1.15 || 1;
  const steps = 3;
  for (let i = 0; i <= steps; i++) {
    const gy = padT + (plotH / steps) * i;
    svg.appendChild(el("line", { x1: padL, x2: w - padR, y1: gy, y2: gy, stroke: cssVar("--grid"), "stroke-width": 1 }));
    const val = maxVal - (maxVal / steps) * i;
    const t = el("text", { x: padL - 6, y: gy + 3, "text-anchor": "end", "font-size": 10, fill: cssVar("--text-muted") });
    t.textContent = fmtCompact(val);
    svg.appendChild(t);
  }

  const gap = 10;
  const bw = Math.min(24, (plotW - gap * (items.length - 1)) / items.length);
  const totalW = bw * items.length + gap * (items.length - 1);
  const startX = padL + (plotW - totalW) / 2;
  const color = opts.color || cssVar("--series-1");

  items.forEach((it, i) => {
    const x = startX + i * (bw + gap);
    const barH = (it.value / maxVal) * plotH;
    const y = padT + plotH - barH;
    const rect = el("rect", { x, y, width: bw, height: Math.max(barH, 1), rx: 4, ry: 4, fill: color });
    svg.appendChild(rect);
    const lbl = el("text", { x: x + bw / 2, y: padT + plotH + 13, "text-anchor": "middle", "font-size": 10, fill: cssVar("--text-secondary") });
    lbl.textContent = it.label;
    svg.appendChild(lbl);
    rect.addEventListener("mousemove", (ev) => showTooltip(ev.clientX, ev.clientY, `<div class="row"><span>${it.label}</span><b>${fmtCompact(it.value)}${opts.unit || ""}</b></div>`));
    rect.addEventListener("mouseleave", hideTooltip);
  });
}

// ---------- stacked horizontal bar (part-to-whole) ----------
function drawStackedBar(svg, segments, legendEl) {
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, h = svg.getAttribute("height") ? +svg.getAttribute("height") : 90;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const total = segments.reduce((a, s) => a + s.value, 0) || 1;
  const barH = 28, y = (h - barH) / 2;
  const gap = 2;
  let x = 4;
  const usableW = w - 8 - gap * (segments.length - 1);
  segments.forEach((s) => {
    const sw = Math.max(2, (s.value / total) * usableW);
    const rect = el("rect", { x, y, width: sw, height: barH, fill: s.color, rx: 3, ry: 3 });
    svg.appendChild(rect);
    if (sw > 30) {
      const t = el("text", { x: x + sw / 2, y: y + barH / 2 + 4, "text-anchor": "middle", "font-size": 10, fill: "#fff", "font-weight": 600 });
      t.textContent = s.value.toFixed(1);
      svg.appendChild(t);
    }
    rect.addEventListener("mousemove", (ev) => showTooltip(ev.clientX, ev.clientY, `<div class="row"><span>${s.label}</span><b>${s.value.toFixed(2)} ms</b></div>`));
    rect.addEventListener("mouseleave", hideTooltip);
    x += sw + gap;
  });
  if (legendEl) {
    legendEl.innerHTML = segments.map((s) => `<span class="key"><span class="swatch" style="background:${s.color}"></span>${s.label}</span>`).join("");
  }
}

function drawSparkline(svg, values, color) {
  svg.innerHTML = "";
  const w = svg.clientWidth || 100, h = +svg.getAttribute("height") || 28;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  if (values.length < 2) return;
  const min = Math.min(...values), max = Math.max(...values);
  const range = max - min || 1;
  const step = w / (values.length - 1);
  let d = "";
  values.forEach((v, i) => {
    const x = i * step, y = h - 3 - ((v - min) / range) * (h - 6);
    d += (i === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1) + " ";
  });
  svg.appendChild(el("path", { d, fill: "none", stroke: cssVar("--text-muted"), "stroke-width": 1.5, "stroke-linecap": "round" }));
  const last = values[values.length - 1];
  const lx = w, ly = h - 3 - ((last - min) / range) * (h - 6);
  svg.appendChild(el("circle", { cx: lx - 2, cy: ly, r: 3, fill: color }));
}

// ---------- rolling live buffers ----------
const buf = { t: [], qps: [], p99: [], recall10: [], recall100: [], mem: [], cost: [],
  encode: [], search: [], comms: [], merge: [], rerank: [] };
function pushTick(tick) {
  buf.t.push(tick.t);
  buf.qps.push(tick.qps); buf.p99.push(tick.p99_ms);
  buf.recall10.push(tick.recall10); buf.recall100.push(tick.recall100);
  buf.mem.push(tick.memory_mb_per_node); buf.cost.push(tick.cost_per_query);
  buf.encode.push(tick.encode_ms); buf.search.push(tick.search_ms);
  buf.comms.push(tick.comms_ms); buf.merge.push(tick.merge_ms); buf.rerank.push(tick.rerank_ms);
  for (const k in buf) if (buf[k].length > MAX_POINTS) buf[k].shift();
}

function seriesFrom(arr, color, label) {
  return { label, color, points: buf.t.map((t, i) => ({ x: t, y: arr[i] })) };
}

function renderKpiTargets(qps, p99, recall) {
  const set = (id, pass, text) => {
    const e = document.getElementById(id);
    e.textContent = text;
    e.className = "target " + (pass ? "status-good" : "status-critical");
  };
  if (qps !== undefined) {
    const pass = qps >= TARGETS.qps_min;
    set("target-qps", pass, `target: ≥${fmtCompact(TARGETS.qps_min)} — ${pass ? "meeting" : "below target"}`);
  }
  if (p99 !== undefined) {
    const pass = p99 <= TARGETS.p99_ms_max;
    set("target-p99", pass, `target: ≤${TARGETS.p99_ms_max}ms — ${pass ? "meeting" : "above target"}`);
  }
  if (recall !== undefined) {
    const pass = recall >= TARGETS.recall10_min;
    set("target-recall", pass, `target: ≥${TARGETS.recall10_min} — ${pass ? "meeting" : "below target"}`);
  }
}

function renderLive() {
  const qps = buf.qps[buf.qps.length - 1], p99 = buf.p99[buf.p99.length - 1];
  const recall = buf.recall10[buf.recall10.length - 1], cost = buf.cost[buf.cost.length - 1];
  document.getElementById("kpi-qps").textContent = fmtCompact(qps);
  document.getElementById("kpi-p99").innerHTML = fmtCompact(p99) + '<span class="unit">ms</span>';
  document.getElementById("kpi-recall").textContent = recall !== undefined ? recall.toFixed(3) : "—";
  document.getElementById("kpi-cost").textContent = cost !== undefined ? "$" + cost.toFixed(6) : "—";
  renderKpiTargets(qps, p99, recall);

  drawSparkline(document.getElementById("spark-qps"), buf.qps, cssVar("--series-1"));
  drawSparkline(document.getElementById("spark-p99"), buf.p99, cssVar("--series-2"));
  drawSparkline(document.getElementById("spark-recall"), buf.recall10, cssVar("--series-3"));
  drawSparkline(document.getElementById("spark-cost"), buf.cost, cssVar("--series-4"));

  drawLineChart(document.getElementById("chart-qps-time"), [seriesFrom(buf.qps, cssVar("--series-1"))], { yMinFloor: 0 });
  drawLineChart(document.getElementById("chart-p99-time"), [seriesFrom(buf.p99, cssVar("--series-2"))], { yMinFloor: 0 });
  drawLineChart(document.getElementById("chart-recall-time"), [
    seriesFrom(buf.recall10, cssVar("--series-1"), "Recall@10"),
    seriesFrom(buf.recall100, cssVar("--series-2"), "Recall@100"),
  ], { yMin: 0, yMax: 1 });

  const n = buf.encode.length - 1;
  if (n >= 0) {
    drawStackedBar(document.getElementById("chart-latency-stack"), [
      { label: "Encode", value: buf.encode[n], color: cssVar("--series-1") },
      { label: "Search", value: buf.search[n], color: cssVar("--series-2") },
      { label: "Comms", value: buf.comms[n], color: cssVar("--series-3") },
      { label: "Merge", value: buf.merge[n], color: cssVar("--series-4") },
      { label: "Rerank", value: buf.rerank[n], color: cssVar("--series-5") },
    ], document.getElementById("legend-latency"));
  }
}

// ---------- SSE ----------
function connectLive() {
  const badge = document.getElementById("live-badge");
  const src = new EventSource("/api/live/stream");
  src.onopen = () => { badge.innerHTML = '<span class="dot"></span>simulated · live'; };
  src.onmessage = (ev) => {
    const tick = JSON.parse(ev.data);
    pushTick(tick);
    renderLive();
  };
  src.onerror = () => { badge.innerHTML = '<span class="dot"></span>reconnecting…'; };
}

// ---------- corpus context ----------
async function loadCorpus() {
  const res = await fetch("/api/corpus");
  const data = await res.json();
  if (data.targets) TARGETS = data.targets;

  const banner = document.getElementById("corpus-banner");
  const corpora = data.corpora || [];
  if (corpora.length === 0) {
    banner.textContent = "No corpus ingested yet — run scripts/ingest_beir.py (or make_toy_dataset.py for an offline synthetic one) to populate data/.";
    return;
  }
  banner.innerHTML = corpora
    .map((c) => {
      const kind = c.is_beir
        ? `<span class="beir-badge">BEIR</span> ${c.queries.toLocaleString()} real queries + relevance judgments`
        : `synthetic corpus — no relevance judgments`;
      return `<span>Corpus: <strong>${c.name}</strong></span> <span class="sep">·</span> <span>${c.docs.toLocaleString()} docs</span> <span class="sep">·</span> <span>${kind}</span>`;
    })
    .join(' <span class="sep">&nbsp;|&nbsp;</span> ');
}

// ---------- historical (real) data ----------
async function loadHistory() {
  const res = await fetch("/api/history");
  const data = await res.json();

  const byShard = {};
  (data.runs || []).forEach((r) => {
    if (r.shards === undefined || r.qps === undefined) return;
    (byShard[r.shards] = byShard[r.shards] || []).push(r.qps);
  });
  const shardItems = Object.keys(byShard).map(Number).sort((a, b) => a - b).map((s) => ({
    label: "S=" + s, value: byShard[s].reduce((a, b) => a + b, 0) / byShard[s].length,
  }));
  document.getElementById("qps-shards-note").textContent = shardItems.length
    ? "real — results/*.jsonl (" + (data.runs || []).length + " runs)"
    : "no data yet — run scripts/run_bench.py";
  drawBarChart(document.getElementById("chart-qps-shards"), shardItems, { color: getComputedStyle(document.querySelector(".viz-root")).getPropertyValue("--series-1"), unit: " qps" });

  const mem = data.memory_footprint || [];
  const memItems = mem.map((m) => ({ label: m.dataset + "/s" + m.shards, value: m.mb_per_shard }));
  document.getElementById("mem-note").textContent = memItems.length
    ? "real — on-disk index size"
    : "no data yet — run scripts/build_index.py";
  drawBarChart(document.getElementById("chart-mem-shards"), memItems, { color: getComputedStyle(document.querySelector(".viz-root")).getPropertyValue("--series-3"), unit: " MB/shard" });

  return { maxShards: Math.max(1, ...Object.keys(byShard).map(Number).filter((n) => !Number.isNaN(n)), 0) };
}

// ---------- control plane ----------
let currentState = null;

function renderShardGrid() {
  const grid = document.getElementById("shard-grid");
  grid.innerHTML = "";
  for (let i = 0; i < currentState.total_shards; i++) {
    const btn = document.createElement("button");
    btn.className = "shard-toggle" + (currentState.active_shards.includes(i) ? " active" : "");
    btn.type = "button";
    btn.textContent = "S" + i;
    btn.addEventListener("click", () => {
      const idx = currentState.active_shards.indexOf(i);
      if (idx >= 0) { if (currentState.active_shards.length > 1) currentState.active_shards.splice(idx, 1); }
      else currentState.active_shards.push(i);
      renderShardGrid();
    });
    grid.appendChild(btn);
  }
}

function syncControlInputs() {
  document.getElementById("in-nprobe").value = currentState.nprobe;
  document.getElementById("val-nprobe").textContent = currentState.nprobe;
  document.getElementById("in-m").value = currentState.local_top_m;
  document.getElementById("val-m").textContent = currentState.local_top_m;
  document.getElementById("in-timeout").value = Math.round(currentState.timeout_s * 1000);
  document.getElementById("val-timeout").textContent = currentState.timeout_s > 0
    ? currentState.timeout_s.toFixed(2) + "s" : "0.00s (wait-all)";
  document.getElementById("in-cost").value = currentState.cost_per_node_hour;
  renderShardGrid();
}

async function initControlPlane(maxShardsFromHistory) {
  const res = await fetch("/api/control");
  currentState = await res.json();
  if (maxShardsFromHistory && maxShardsFromHistory > currentState.total_shards) {
    currentState.total_shards = maxShardsFromHistory;
    currentState.active_shards = Array.from({ length: maxShardsFromHistory }, (_, i) => i);
  }
  syncControlInputs();

  document.getElementById("in-nprobe").addEventListener("input", (e) => {
    document.getElementById("val-nprobe").textContent = e.target.value;
  });
  document.getElementById("in-m").addEventListener("input", (e) => {
    document.getElementById("val-m").textContent = e.target.value;
  });
  document.getElementById("in-timeout").addEventListener("input", (e) => {
    const s = e.target.value / 1000;
    document.getElementById("val-timeout").textContent = s > 0 ? s.toFixed(2) + "s" : "0.00s (wait-all)";
  });

  document.getElementById("apply-btn").addEventListener("click", async () => {
    const patch = {
      nprobe: +document.getElementById("in-nprobe").value,
      local_top_m: +document.getElementById("in-m").value,
      timeout_s: +document.getElementById("in-timeout").value / 1000,
      cost_per_node_hour: +document.getElementById("in-cost").value,
      total_shards: currentState.total_shards,
      active_shards: currentState.active_shards,
    };
    const status = document.getElementById("control-status");
    status.textContent = "applying…";
    const res = await fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch) });
    currentState = await res.json();
    syncControlInputs();
    status.textContent = "applied at " + new Date().toLocaleTimeString();
  });
}

// ---------- boot ----------
(async function boot() {
  const [{ maxShards }] = await Promise.all([loadHistory(), loadCorpus()]);
  await initControlPlane(maxShards);
  connectLive();
  window.addEventListener("resize", renderLive);
})();
