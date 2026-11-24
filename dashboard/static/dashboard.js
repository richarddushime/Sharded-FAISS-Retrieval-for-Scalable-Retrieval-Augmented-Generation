// Sharded FAISS dashboard — vanilla JS, hand-rolled SVG charts (no CDN deps).
"use strict";

const NS = "http://www.w3.org/2000/svg";
const MAX_POINTS = 60;
const tooltipEl = document.getElementById("tooltip");

// Overwritten by /api/corpus with paper/proposal.tex Table 1's own
// target thresholds, so the KPI row can show whether the live numbers clear
// the proposal's stated success criteria, not just display them in isolation.
let TARGETS = { recall10_min: 0.92, p99_ms_max: 50.0, qps_min: 5000.0 };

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
  if (n === 0) return "0";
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
/** Escapes text for interpolation into innerHTML (user questions, file-derived names). */
function esc(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

/** @param series [{label, color, points: [{x, y}]}] */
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
  // Pad only the bounds taken from the data; a caller-fixed range (recall's 0–1) stays exact.
  const yPad = (yMax - yMin) * 0.12;
  if (opts.yMin === undefined) yMin -= yPad;
  if (opts.yMax === undefined) yMax += yPad;
  if (opts.yMinFloor !== undefined) yMin = Math.max(yMin, opts.yMinFloor);

  const X = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const Y = (y) => padT + plotH - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  const steps = opts.steps || 3;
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

/**
 * Bars grouped by x category, one bar per series, with an optional min–max whisker.
 * @param groups [{label, bars: [{series, color, value, min, max, tip}]}]
 */
function drawGroupedBarChart(svg, groups, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, h = svg.getAttribute("height") ? +svg.getAttribute("height") : 150;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const padL = 34, padR = 10, padT = 10, padB = 20;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  if (!groups.length) {
    const t = el("text", { x: w / 2, y: h / 2, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 11 });
    t.textContent = opts.emptyText || "no data yet";
    svg.appendChild(t);
    return;
  }
  const dataMax = Math.max(...groups.flatMap((g) => g.bars.map((b) => b.max ?? b.value))) || 1;
  const tickStep = niceStep(dataMax, 4);
  const maxVal = Math.ceil(dataMax / tickStep - 1e-9) * tickStep;
  for (let v = 0; v <= maxVal + tickStep * 1e-6; v += tickStep) {
    const gy = padT + plotH - (v / maxVal) * plotH;
    svg.appendChild(el("line", { x1: padL, x2: w - padR, y1: gy, y2: gy, stroke: cssVar("--grid"), "stroke-width": 1 }));
    const t = el("text", { x: padL - 6, y: gy + 3, "text-anchor": "end", "font-size": 10, fill: cssVar("--text-muted") });
    t.textContent = fmtCompact(v);
    svg.appendChild(t);
  }
  const groupW = plotW / groups.length;
  const nBars = Math.max(...groups.map((g) => g.bars.length));
  const barGap = 2;  // surface gap between adjacent fills
  const bw = Math.min(24, (groupW * 0.6 - barGap * (nBars - 1)) / nBars);
  const Y = (v) => padT + plotH - (v / maxVal) * plotH;
  groups.forEach((g, gi) => {
    const cx = padL + groupW * (gi + 0.5);
    const startX = cx - (bw * g.bars.length + barGap * (g.bars.length - 1)) / 2;
    g.bars.forEach((b, bi) => {
      const x = startX + bi * (bw + barGap);
      const y = Y(b.value);
      const rect = el("rect", { x, y, width: bw, height: Math.max(padT + plotH - y, 1), rx: 4, ry: 4, fill: b.color });
      svg.appendChild(rect);
      if (b.min !== undefined && b.max !== undefined) {
        const wx = x + bw / 2;
        svg.appendChild(el("line", { x1: wx, x2: wx, y1: Y(b.max), y2: Y(b.min), stroke: cssVar("--text-secondary"), "stroke-width": 1.5 }));
        for (const v of [b.min, b.max]) {
          svg.appendChild(el("line", { x1: wx - 3, x2: wx + 3, y1: Y(v), y2: Y(v), stroke: cssVar("--text-secondary"), "stroke-width": 1.5 }));
        }
      }
      // Hit target wider and taller than the bar so thin bars stay hoverable.
      const hit = el("rect", { x: x - barGap / 2, y: padT, width: bw + barGap, height: plotH, fill: "transparent" });
      svg.appendChild(hit);
      hit.addEventListener("mousemove", (ev) => showTooltip(ev.clientX, ev.clientY, b.tip));
      hit.addEventListener("mouseleave", hideTooltip);
    });
    const lbl = el("text", { x: cx, y: padT + plotH + 13, "text-anchor": "middle", "font-size": 10, fill: cssVar("--text-secondary") });
    lbl.textContent = g.label;
    svg.appendChild(lbl);
  });
}

/** Part-to-whole bar: segments of one total, drawn left to right. */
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

/** Round step (1, 2 or 5 × 10^n) giving about `target` intervals over `range`. */
function niceStep(range, target) {
  const raw = range / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const n = raw / mag;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * mag;
}

function emptyChart(svg, w, h, text) {
  const t = el("text", { x: w / 2, y: h / 2, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 11 });
  t.textContent = text;
  svg.appendChild(t);
}

/**
 * Lines with markers over a numeric x axis.
 * @param series [{label, color, dash, hollow, noLine, noMarkers, points: [{x, y, lo, hi, tip}]}]
 * @param opts {xTicks: [{x, label}], xTitle, yMin, yMax, yFmt, refY: [{y, label}], refX: [{x, label}]}
 */
function drawXYChart(svg, series, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, h = +svg.getAttribute("height") || 200;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const pts = series.flatMap((s) => s.points);
  if (!pts.length) return emptyChart(svg, w, h, "no data");

  const xs = pts.map((p) => p.x).concat((opts.xTicks || []).map((t) => t.x), (opts.refX || []).map((r) => r.x));
  let xMin = Math.min(...xs), xMax = Math.max(...xs);
  if (xMax === xMin) { xMin -= 1; xMax += 1; }
  const xPad = (xMax - xMin) * 0.04;
  xMin -= xPad; xMax += xPad;
  const ys = pts.flatMap((p) => [p.y, p.lo ?? p.y, p.hi ?? p.y]).concat((opts.refY || []).map((r) => r.y));
  let yMin = opts.yMin ?? Math.min(...ys), yMax = opts.yMax ?? Math.max(...ys);
  if (yMax - yMin < 1e-12) { yMax += 1; if (opts.yMin === undefined) yMin -= 1; }
  const step = niceStep(yMax - yMin, 4);
  if (opts.yMin === undefined) yMin = Math.floor(yMin / step) * step;
  if (opts.yMax === undefined) yMax = Math.ceil(yMax / step - 1e-9) * step;
  const fmt = opts.yFmt || fmtCompact;
  const yTicks = [];
  for (let v = yMin; v <= yMax + step * 1e-6; v += step) yTicks.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  // ~6px per character at font-size 10, so unit-bearing labels ("100 GB/s") are not clipped.
  const padL = 12 + 6 * Math.max(...yTicks.map((v) => fmt(v).length)), padR = 16, padT = 12, padB = opts.xTitle ? 36 : 22;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const X = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const Y = (y) => padT + plotH - ((y - yMin) / (yMax - yMin)) * plotH;
  const muted = cssVar("--text-muted");

  yTicks.forEach((v) => {
    svg.appendChild(el("line", { x1: padL, x2: w - padR, y1: Y(v), y2: Y(v), stroke: cssVar("--grid"), "stroke-width": 1 }));
    const t = el("text", { x: padL - 6, y: Y(v) + 3, "text-anchor": "end", "font-size": 10, fill: muted });
    t.textContent = fmt(v);
    svg.appendChild(t);
  });
  const ticks = opts.xTicks || [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b).map((x) => ({ x, label: String(x) }));
  ticks.forEach((tk) => {
    const t = el("text", { x: X(tk.x), y: padT + plotH + 13, "text-anchor": "middle", "font-size": 10, fill: cssVar("--text-secondary") });
    t.textContent = tk.label;
    svg.appendChild(t);
  });
  if (opts.xTitle) {
    const t = el("text", { x: padL + plotW / 2, y: h - 4, "text-anchor": "middle", "font-size": 10, fill: muted });
    t.textContent = opts.xTitle;
    svg.appendChild(t);
  }
  (opts.refY || []).forEach((r) => {
    svg.appendChild(el("line", { x1: padL, x2: w - padR, y1: Y(r.y), y2: Y(r.y), stroke: muted, "stroke-width": 1.2, "stroke-dasharray": "2 3" }));
    if (r.label) {
      const t = el("text", { x: w - padR, y: Y(r.y) - 4, "text-anchor": "end", "font-size": 9, fill: muted });
      t.textContent = r.label;
      svg.appendChild(t);
    }
  });
  (opts.refX || []).forEach((r) => {
    svg.appendChild(el("line", { x1: X(r.x), x2: X(r.x), y1: padT, y2: padT + plotH, stroke: muted, "stroke-width": 1, "stroke-dasharray": "4 3" }));
    if (r.label) {
      const t = el("text", { x: X(r.x) + 4, y: padT + 9, "font-size": 9, fill: muted });
      t.textContent = r.label;
      svg.appendChild(t);
    }
  });

  const surface = cssVar("--surface-page");
  series.forEach((s) => {
    const sp = [...s.points].sort((a, b) => a.x - b.x);
    if (!s.noLine && sp.length > 1) {
      const d = sp.map((p, i) => (i ? "L" : "M") + X(p.x).toFixed(1) + "," + Y(p.y).toFixed(1)).join(" ");
      const path = el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      if (s.dash) path.setAttribute("stroke-dasharray", "5 4");
      svg.appendChild(path);
    }
    if (s.noMarkers) return;
    sp.forEach((p) => {
      if (p.lo !== undefined && p.hi !== undefined) {
        svg.appendChild(el("line", { x1: X(p.x), x2: X(p.x), y1: Y(p.hi), y2: Y(p.lo), stroke: s.color, "stroke-width": 1.5, opacity: 0.8 }));
      }
      svg.appendChild(el("circle", { cx: X(p.x), cy: Y(p.y), r: s.hollow ? 5 : 4, fill: s.hollow ? surface : s.color,
        stroke: s.hollow ? s.color : surface, "stroke-width": 2 }));
      const hit = el("circle", { cx: X(p.x), cy: Y(p.y), r: 10, fill: "transparent" });
      const tip = p.tip || `<div class="row"><span>${esc(s.label)}</span><b>${fmt(p.y)}</b></div>`;
      hit.addEventListener("mousemove", (ev) => showTooltip(ev.clientX, ev.clientY, tip));
      hit.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(hit);
    });
  });
}

/** Vertical stacked columns. @param cols [{label, note, segments: [{name, value, color}]}] */
function drawStackedColumns(svg, cols, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, h = +svg.getAttribute("height") || 200;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const padL = 46, padR = 10, padT = 18, padB = 22;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  if (!cols.length) return emptyChart(svg, w, h, "no data");
  const total = (c) => c.segments.reduce((a, s) => a + s.value, 0);
  const step = niceStep(Math.max(...cols.map(total)), 4);
  const yMax = Math.ceil(Math.max(...cols.map(total)) / step) * step;
  const Y = (v) => padT + plotH - (v / yMax) * plotH;
  for (let v = 0; v <= yMax + step * 1e-6; v += step) {
    svg.appendChild(el("line", { x1: padL, x2: w - padR, y1: Y(v), y2: Y(v), stroke: cssVar("--grid"), "stroke-width": 1 }));
    const t = el("text", { x: padL - 6, y: Y(v) + 3, "text-anchor": "end", "font-size": 10, fill: cssVar("--text-muted") });
    t.textContent = (opts.yFmt || fmtCompact)(v);
    svg.appendChild(t);
  }
  const slot = plotW / cols.length, bw = Math.min(34, slot * 0.6), gap = 2;
  cols.forEach((c, i) => {
    const x = padL + slot * (i + 0.5) - bw / 2;
    let acc = 0;
    c.segments.forEach((s, j) => {
      const y0 = Y(acc), y1 = Y(acc + s.value);
      acc += s.value;
      const height = Math.max(0, y0 - y1 - (j ? gap : 0));
      const rect = el("rect", { x, y: y1, width: bw, height: Math.max(height, s.value > 0 ? 1 : 0), fill: s.color, rx: j === c.segments.length - 1 ? 4 : 0 });
      rect.addEventListener("mousemove", (ev) => showTooltip(ev.clientX, ev.clientY,
        `<div class="row"><b>${esc(c.label)}</b></div><div class="row"><span>${esc(s.name)}</span><b>${(opts.yFmt || fmtCompact)(s.value)}</b></div>`));
      rect.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(rect);
    });
    const lbl = el("text", { x: x + bw / 2, y: padT + plotH + 13, "text-anchor": "middle", "font-size": 10, fill: cssVar("--text-secondary") });
    lbl.textContent = c.label;
    svg.appendChild(lbl);
    if (c.note) {
      const n = el("text", { x: x + bw / 2, y: Y(acc) - 4, "text-anchor": "middle", "font-size": 10, fill: cssVar("--text-secondary"), "font-weight": 600 });
      n.textContent = c.note;
      svg.appendChild(n);
    }
  });
}

/** Horizontal timeline. @param rows [{label, bars: [{start, dur, color, text, tip}]}] in ms. */
function drawGantt(svg, rows, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const w = svg.clientWidth || 400, rowH = 22;
  const padL = opts.labelWidth || 150, padR = 12, padT = 6, padB = opts.xTitle ? 36 : 22;
  const h = padT + rows.length * rowH + padB;
  svg.setAttribute("height", h);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const end = Math.max(...rows.flatMap((r) => r.bars.map((b) => b.start + b.dur)), 1e-9);
  const step = niceStep(end, 5);
  const X = (t) => padL + (t / (Math.ceil(end / step) * step)) * (w - padL - padR);
  for (let v = 0; v <= Math.ceil(end / step) * step + step * 1e-6; v += step) {
    svg.appendChild(el("line", { x1: X(v), x2: X(v), y1: padT, y2: padT + rows.length * rowH, stroke: cssVar("--grid"), "stroke-width": 1 }));
    const t = el("text", { x: X(v), y: padT + rows.length * rowH + 13, "text-anchor": "middle", "font-size": 10, fill: cssVar("--text-muted") });
    t.textContent = fmtCompact(v);
    svg.appendChild(t);
  }
  rows.forEach((r, i) => {
    const y = padT + i * rowH;
    const t = el("text", { x: padL - 8, y: y + rowH / 2 + 4, "text-anchor": "end", "font-size": 10, fill: cssVar("--text-secondary") });
    t.textContent = r.label;
    svg.appendChild(t);
    r.bars.forEach((b) => {
      const x0 = X(b.start), bw = Math.max(1, X(b.start + b.dur) - x0 - 2);
      const rect = el("rect", { x: x0, y: y + 3, width: bw, height: rowH - 6, rx: 3, fill: b.color });
      rect.addEventListener("mousemove", (ev) => showTooltip(ev.clientX, ev.clientY, b.tip));
      rect.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(rect);
      if (b.text && bw > 22) {
        const lt = el("text", { x: x0 + bw / 2, y: y + rowH / 2 + 4, "text-anchor": "middle", "font-size": 9, fill: "#fff", "font-weight": 700 });
        lt.textContent = b.text;
        svg.appendChild(lt);
      }
    });
  });
  if (opts.xTitle) {
    const t = el("text", { x: padL + (w - padL - padR) / 2, y: h - 4, "text-anchor": "middle", "font-size": 9, fill: cssVar("--text-muted") });
    t.textContent = opts.xTitle;
    svg.appendChild(t);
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
  ], { yMin: 0, yMax: 1, steps: 4 });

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

async function loadHistory() {
  const res = await fetch("/api/history");
  const data = await res.json();

  const sweep = data.shard_sweep || [];
  const mem = data.memory_footprint || [];
  // One colour slot per dataset across both charts, so scifact is the same hue in each.
  const datasets = [...new Set([...sweep.map((r) => r.corpus), ...mem.map((m) => m.dataset)])].sort();
  const corpusColor = (c) => cssVar("--series-" + (datasets.indexOf(c) + 1));
  const corpora = datasets.filter((c) => sweep.some((r) => r.corpus === c));
  const shardCounts = [...new Set(sweep.map((r) => r.shards))].sort((a, b) => a - b);
  const groups = shardCounts.map((sc) => ({
    label: "S=" + sc,
    bars: corpora.map((c) => sweep.find((r) => r.corpus === c && r.shards === sc)).filter(Boolean).map((r) => ({
      color: corpusColor(r.corpus), value: r.qps_mean, min: r.qps_min, max: r.qps_max,
      tip: `<div class="row"><b>${esc(r.corpus)} · S=${r.shards}</b></div>`
        + `<div class="row"><span>mean QPS</span><b>${fmtCompact(r.qps_mean)}</b></div>`
        + `<div class="row"><span class="muted">min–max</span><span>${fmtCompact(r.qps_min)}–${fmtCompact(r.qps_max)} (${r.reps} runs)</span></div>`
        + (r.recall_mean != null ? `<div class="row"><span class="muted">recall@10</span><span>${r.recall_mean.toFixed(3)}</span></div>` : ""),
    })),
  }));
  document.getElementById("qps-shards-note").textContent = sweep.length
    ? "real — shard_sweep_repeated.jsonl"
    : "no data yet — run scripts/run_shard_sweep_repeated.sh";
  drawGroupedBarChart(document.getElementById("chart-qps-shards"), groups, { emptyText: "no shard sweep in results/raw/" });
  document.getElementById("legend-qps-shards").innerHTML = corpora.map((c) =>
    `<span class="key"><span class="swatch" style="background:${corpusColor(c)}"></span>${esc(c)}</span>`).join("");
  document.getElementById("table-qps-shards").innerHTML =
    "<tr><th>corpus</th><th>S</th><th>mean QPS</th><th>min</th><th>max</th><th>runs</th><th>recall@10</th></tr>"
    + sweep.map((r) => `<tr><td>${esc(r.corpus)}</td><td>${r.shards}</td><td>${fmtCompact(r.qps_mean)}</td>`
      + `<td>${fmtCompact(r.qps_min)}</td><td>${fmtCompact(r.qps_max)}</td><td>${r.reps}</td>`
      + `<td>${r.recall_mean != null ? r.recall_mean.toFixed(3) : "—"}</td></tr>`).join("");

  const memDatasets = datasets.filter((d) => mem.some((m) => m.dataset === d));
  const memShardCounts = [...new Set(mem.map((m) => m.shards))].sort((a, b) => a - b);
  const memGroups = memShardCounts.map((sc) => ({
    label: "S=" + sc,
    bars: memDatasets.map((d) => mem.find((m) => m.dataset === d && m.shards === sc)).filter(Boolean).map((m) => ({
      color: corpusColor(m.dataset), value: m.mb_per_shard,
      tip: `<div class="row"><b>${esc(m.dataset)} · S=${m.shards}</b></div>`
        + `<div class="row"><span>per shard</span><b>${m.mb_per_shard.toFixed(1)} MB</b></div>`
        + `<div class="row"><span class="muted">all shards</span><span>${m.total_mb.toFixed(1)} MB</span></div>`,
    })),
  }));
  const unbuilt = data.memory_unbuilt || [];
  document.getElementById("mem-note").textContent = mem.length
    ? "real — on-disk index size" + (unbuilt.length ? ` · no faiss.index for ${unbuilt.join(", ")}` : "")
    : "no data yet — run scripts/build_index.py";
  drawGroupedBarChart(document.getElementById("chart-mem-shards"), memGroups, { emptyText: "no built index under indexes/" });
  document.getElementById("legend-mem-shards").innerHTML = memDatasets.map((d) =>
    `<span class="key"><span class="swatch" style="background:${corpusColor(d)}"></span>${esc(d)}</span>`).join("");
  document.getElementById("table-mem-shards").innerHTML =
    "<tr><th>dataset</th><th>S</th><th>MB per shard</th><th>MB total</th></tr>"
    + mem.map((m) => `<tr><td>${esc(m.dataset)}</td><td>${m.shards}</td><td>${m.mb_per_shard.toFixed(1)}</td><td>${m.total_mb.toFixed(1)}</td></tr>`).join("");

  return { maxShards: Math.max(1, ...shardCounts) };
}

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

// ---------------------------------------------------------------------------
// Pipeline walkthrough (/api/walkthrough): one question through steps A1–D2.
// ---------------------------------------------------------------------------

const wt = { data: null, index: 0, mpi: null };

// Shard s keeps the same categorical slot in every step (at most 4 shards).
const shardColor = (s) => `var(--series-${s + 1})`;
const docTag = (id, shard) => shard === undefined
  ? `<span class="doc-tag">D${id}</span>`
  : `<span class="doc-tag"><span class="swatch-dot" style="background:${shardColor(shard)}"></span>D${id}</span>`;
const docChips = (ids) => ids.length ? ids.map((d) => `<span class="chip-doc">D${d}</span>`).join("") : '<span class="lead">empty</span>';
const scoreBar = (value, max, color) =>
  `<div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, (value / (max || 1)) * 100)).toFixed(1)}%;background:${color}"></div></div>`;

function heatRow(label, vector) {
  const cells = vector.map((v, i) =>
    `<td class="cell" title="${esc(wt.data.vocab[i])} = ${v.toFixed(3)}" style="background:color-mix(in srgb, var(--series-1) ${Math.round(v * 100)}%, var(--grid));${v > 0.55 ? "color:#fff" : ""}">${v > 0 ? v.toFixed(2).replace(/^0/, "") : ""}</td>`).join("");
  return `<tr><th>${label}</th>${cells}</tr>`;
}
function heatTable(rows) {
  const head = `<tr><th></th>${wt.data.vocab.map((w) => `<th class="vocab">${esc(w)}</th>`).join("")}</tr>`;
  return `<div class="wt-scroll"><table class="heat">${head}${rows.join("")}</table></div>`;
}
function shardOf(id) {
  const a1 = wt.data.steps.find((s) => s.code === "A1").data.docs;
  const a3 = wt.data.steps.find((s) => s.code === "A3").data.shard_of;
  return a3[a1.findIndex((d) => d.id === id)];
}

const WT_VIEWS = {
  A1: (d) => `<p class="lead">${d.docs.length} documents, each with a unique id.</p>
    <table><tr><th>id</th><th>text</th></tr>${d.docs.map((x) => `<tr><td>${docTag(x.id)}</td><td>${esc(x.text)}</td></tr>`).join("")}</table>`,

  A2: (d) => `<p class="lead">${d.vectors.length} documents × ${wt.data.settings.dim} numbers = ${d.bytes} bytes. Darker = larger weight; each row has length 1.</p>
    ${heatTable(d.vectors.map((v, i) => heatRow("D" + wt.data.steps[0].data.docs[i].id, v)))}`,

  A3: (d) => {
    const S = wt.data.settings.shards, docs = wt.data.steps[0].data.docs;
    return `<p class="lead">S = ${S}: shard = id mod ${S}. Shard <em>s</em> is searched later by MPI rank <em>s</em>+1.</p>
      <div class="shard-row">${Array.from({ length: S }, (_, s) => `
        <div class="shard-card"><h4><span class="swatch-dot" style="background:${shardColor(s)}"></span>Shard ${s} <span class="sub">→ rank ${s + 1}</span></h4>
        ${docs.filter((_, i) => d.shard_of[i] === s).map((x) => `<div>${docTag(x.id, s)} <span class="lead">${x.id} mod ${S} = ${s}</span></div>`).join("") || '<span class="lead">no documents</span>'}
        </div>`).join("")}</div>`;
  },

  A4: (d) => `<p class="lead">Each shard trains up to ${wt.data.settings.nlist} cell centres (k-means) and stores every document in its nearest cell.</p>
    <div class="shard-row">${d.shards.map((sh) => `
      <div class="shard-card"><h4><span class="swatch-dot" style="background:${shardColor(sh.shard)}"></span>Shard ${sh.shard} <span class="sub">${sh.docs.length} docs</span></h4>
      ${sh.cells.length ? sh.cells.map((c, ci) => `<div class="cell-box"><div class="cell-label">cell ${ci}</div>${docChips(c)}</div>`).join("") : '<span class="lead">no documents, no index file</span>'}
      </div>`).join("")}</div>`,

  C2: (d) => `<p class="lead">“${esc(wt.data.question)}” becomes one vector in the same space as the documents.</p>
    ${heatTable([heatRow("q1", d.vector)])}
    ${d.unknown.length ? `<p class="lead" style="margin-top:8px">Not in the vocabulary, ignored by the search (BM25 still sees them): ${d.unknown.map((w) => `<span class="chip-doc">${esc(w)}</span>`).join(" ")}</p>` : ""}
    ${d.all_zero ? '<p class="warn">⚠ No known word: every similarity is 0, so the search order is arbitrary and only BM25 can still rank.</p>' : ""}`,

  C3: (d) => `<div class="flow"><span class="node">rank 0 · coordinator</span><span class="arrow">── bcast ──▶</span>
      ${Array.from({ length: d.receivers }, (_, s) => `<span class="node" style="border-color:${shardColor(s)}">rank ${s + 1}</span>`).join("")}</div>
    <table><tr><th>call</th><th>content</th><th class="num">bytes each</th><th class="num">× receivers</th><th class="num">total bytes</th></tr>
    ${d.messages.map((m) => `<tr><td>${esc(m.call)}</td><td>${esc(m.content)}</td><td class="num">${m.bytes}</td><td class="num">${d.receivers}</td><td class="num">${m.bytes * d.receivers}</td></tr>`).join("")}</table>
    <p class="lead" style="margin-top:8px">Sizes after pickling, as mpi4py's lower-case <code>bcast</code> sends them. The question text itself never leaves rank 0.</p>
    ${measuredBcast()}`,

  C4: (d) => {
    const cells = wt.data.steps.find((s) => s.code === "A4").data.shards;
    const nprobe = wt.data.settings.nprobe;
    return `<p class="lead">nprobe = ${nprobe}: each shard opens its ${nprobe === 1 ? "closest cell" : nprobe + " closest cells"}, scores only the documents inside, and returns its best m = ${wt.data.settings.local_top_m}.</p>
      <div class="shard-row">${d.shards.map((sh) => `
        <div class="shard-card"><h4><span class="swatch-dot" style="background:${shardColor(sh.shard)}"></span>Rank ${sh.shard + 1} · shard ${sh.shard}</h4>
        ${cells[sh.shard].cells.map((c, ci) => {
          const open = sh.opened.includes(ci);
          return `<div class="cell-box ${open ? "opened" : "skipped"}" style="${open ? `border-color:${shardColor(sh.shard)}` : ""}"><div class="cell-label">cell ${ci} · ${open ? "opened" : "skipped"}</div>${docChips(c)}</div>`;
        }).join("") || '<span class="lead">empty shard</span>'}
        <div class="cell-label" style="margin-top:6px">best ${wt.data.settings.local_top_m}</div>
        ${sh.hits.map((h) => `<div class="hit"><span class="doc-tag">D${h.id}</span>${scoreBar(h.score, 1, shardColor(sh.shard))}<span>${h.score.toFixed(3)}</span></div>`).join("") || '<span class="lead">nothing</span>'}
        </div>`).join("")}</div>`;
  },

  C5: (d) => {
    const total = d.replies.reduce((a, r) => a + r.bytes, 0);
    return `<div class="flow">${d.replies.map((r) => `<span class="node" style="border-color:${shardColor(r.shard)}">rank ${r.shard + 1}</span>`).join("")}<span class="arrow">── gather ──▶</span><span class="node">rank 0 · coordinator</span></div>
      <table><tr><th>from</th><th class="num">candidates</th><th class="num">bytes</th></tr>
      ${d.replies.map((r) => `<tr><td><span class="doc-tag"><span class="swatch-dot" style="background:${shardColor(r.shard)}"></span>rank ${r.shard + 1}</span></td><td class="num">${r.hits}</td><td class="num">${r.bytes}</td></tr>`).join("")}
      <tr><td><b>total</b></td><td class="num">${d.replies.reduce((a, r) => a + r.hits, 0)}</td><td class="num"><b>${total}</b></td></tr></table>
      <p class="lead" style="margin-top:8px">One gather returns all replies together, so the coordinator waits for the slowest shard. Each reply has a fixed size: m ids + m scores, padded when a shard has fewer documents.</p>
      ${measuredGather()}`;
  },

  C6: (d) => `<p class="lead">${d.candidates} candidates from ${wt.data.settings.shards} shard(s) → global top k = ${wt.data.settings.top_k}, by similarity. Colour = the shard that returned it.</p>
    ${d.merged.map((h, i) => `<div class="hit" style="grid-template-columns:24px 40px 1fr 42px"><span class="lead">${i + 1}</span>${docTag(h.id, h.shard)}${scoreBar(h.score, 1, shardColor(h.shard))}<span>${h.score.toFixed(3)}</span></div>`).join("")}`,

  C7: (d) => {
    const maxBm = Math.max(...d.rows.map((r) => r.bm25), 1e-9);
    return `<p class="lead">Same ${d.rows.length} documents, re-ordered by BM25 word overlap with “${esc(wt.data.question)}”.</p>
      <table><tr><th>new place</th><th>after merge</th><th>doc</th><th class="num">similarity</th><th>BM25</th></tr>
      ${d.rows.map((r, i) => {
        const move = r.merge_rank - (i + 1);
        const tag = move > 0 ? `<span class="found-yes">▲${move}</span>` : move < 0 ? `<span class="found-no">▼${-move}</span>` : '<span class="lead">=</span>';
        return `<tr><td>${i + 1} ${tag}</td><td>${r.merge_rank}</td><td>${docTag(r.id, r.shard)}</td><td class="num">${r.dense.toFixed(3)}</td>
          <td><div class="hit" style="grid-template-columns:90px 42px;margin:0">${scoreBar(r.bm25, maxBm, "var(--series-7)")}<span>${r.bm25.toFixed(3)}</span></div></td></tr>`;
      }).join("")}</table>`;
  },

  C8: (d) => `<div class="big">${d.recall.toFixed(2)}</div><p class="lead">recall@${wt.data.settings.top_k}: share of the exact top ${wt.data.settings.top_k} that the sharded search returned.</p>
    <table><tr><th>exact top ${wt.data.settings.top_k} (brute force)</th><th>returned?</th></tr>
    ${d.truth.map((id) => `<tr><td>${docTag(id, shardOf(id))}</td><td>${d.found.includes(id) ? '<span class="found-yes">✓ found</span>' : '<span class="found-no">✗ missed</span>'}</td></tr>`).join("")}</table>
    ${d.misses.map((m) => `<p class="lead" style="margin-top:6px"><b>D${m.id}</b> (similarity ${m.score.toFixed(3)}): ${esc(m.reason)}</p>`).join("")}
    ${d.recall < 1 ? "" : `<p class="lead" style="margin-top:6px">Nothing missed. Try nprobe = 1 with a question that spans several topics, or a different S, to see the approximate search drop a match.</p>`}`,

  D1: (d) => `<p class="lead">${d.kept.length} document(s) in the prompt${d.dropped.length ? `; left out ${d.dropped.map((x) => "D" + x).join(", ")} (similarity 0 and BM25 0)` : ""}.</p>
    <pre class="prompt">${esc(d.prompt)}</pre>`,

  D2: (d) => `<p class="lead">Stand-in for a language model: the top two retrieved texts with their citations.</p>
    <blockquote class="answer">${esc(d.answer)}</blockquote>`,
};

// ---------------------------------------------------------------------------
// Walkthrough under a real mpiexec (/api/walkthrough/mpi): steps B3, C3, C5, C9.
// ---------------------------------------------------------------------------

function mpiLabel() {
  const t = wt.mpi.trace;
  return `Measured in the mpiexec run (${t.n_ranks} processes, S = ${t.n_ranks - 1}, up to ${t.threads} OpenMP threads per worker)`;
}
const needsMpi = (what) => `<div class="needs-mpi"><p style="margin:0 0 10px">${what}</p>
  <button type="button" class="wt-run secondary" data-run-mpi>Run under mpiexec</button></div>`;

/** Question indices per OpenMP thread; mirrors openmp_slices() in the simulation script
 *  (FAISS IndexIVF::search, default parallel_mode: whole questions, consecutive slices). */
function openmpSlices(nq, threads) {
  const n = Math.min(nq, threads);
  return Array.from({ length: n }, (_, i) => {
    const lo = Math.floor((nq * i) / n), hi = Math.floor((nq * (i + 1)) / n);
    return Array.from({ length: hi - lo }, (_, j) => lo + j);
  });
}

function viewPlacement() {
  if (!wt.mpi) return needsMpi("Process ids, OpenMP thread pools and OS thread counts exist only in a real MPI run.");
  const t = wt.mpi.trace, b1 = t.batches[0], nq = b1.queries.length;
  const cards = t.placement.map((p, rank) => {
    const os = p.os_threads ?? "n/a";
    if (rank === 0) {
      return `<div class="shard-card rank-card"><h4>Rank 0 · coordinator</h4><div class="lead">PID ${p.pid} · OS threads ${os}</div>
        <p class="lead" style="margin:8px 0 0">Encodes, makes every MPI call, merges and re-ranks.</p></div>`;
    }
    const sh = b1.shards[rank - 1];
    const head = `<h4><span class="swatch-dot" style="background:${shardColor(rank - 1)}"></span>Rank ${rank} · shard ${rank - 1}</h4><div class="lead">PID ${p.pid}</div>`;
    if (!p.has_index) return `<div class="shard-card rank-card">${head}<p class="lead">Empty shard: never calls FAISS, so no OpenMP pool.</p></div>`;
    const slices = openmpSlices(nq, sh.pool);
    const boxes = Array.from({ length: sh.pool }, (_, i) => i < slices.length
      ? `<div class="thread-box busy"><b>T${i}</b>${slices[i].map((q) => "q" + (q + 1)).join(", ")}</div>`
      : `<div class="thread-box"><b>T${i}</b>idle</div>`).join("");
    const before = sh.threads_before, after = sh.threads_after;
    const how = before != null && after != null
      ? (after > before ? ` (+${after - before}: OpenMP created its pool at this first search)` : " (pool already there, reused)") : "";
    return `<div class="shard-card rank-card">${head}<div class="cell-label" style="margin-top:6px">OpenMP pool of ${sh.pool} threads, batch 1</div>
      <div class="threads">${boxes}</div><div class="lead">OS threads ${before ?? "n/a"} → ${after ?? "n/a"}${how}</div></div>`;
  }).join("");
  return `<p class="lead">${mpiLabel()}. ${esc(t.cpu_layout)}. Batch 1 has ${nq} question(s), so at most ${nq} thread(s) per worker get work (filled = had work).</p>
    <div class="shard-row">${cards}</div>`;
}

function measuredBcast() {
  if (!wt.mpi) return `<p class="lead" style="margin-top:8px">Run under mpiexec to add each worker's measured wait.</p>`;
  const b1 = wt.mpi.trace.batches[0];
  const rows = b1.messages.filter((m) => m.call === "bcast");
  return `<h4 style="margin:14px 0 6px;font-size:12px">${mpiLabel()}, batch 1</h4>
    <table><tr><th>message</th><th>to</th><th class="num">bytes</th><th class="num">receiver waited (ms)</th></tr>
    ${rows.map((m) => `<tr><td>bcast: ${esc(m.content)}</td><td>rank ${m.dst}</td><td class="num">${m.bytes}</td><td class="num">${(m.recv_wait_s * 1e3).toFixed(3)}</td></tr>`).join("")}</table>
    <p class="lead" style="margin-top:6px">Both broadcasts returned on rank 0 after ${(b1.timings.fanout * 1e3).toFixed(3)} ms. A worker's wait for the first message is all the time it sat idle since its previous message, including the coordinator's encoding; the second arrives right behind it.</p>`;
}

function measuredGather() {
  if (!wt.mpi) return `<p class="lead" style="margin-top:8px">Run under mpiexec to add measured search and gather times.</p>`;
  const b1 = wt.mpi.trace.batches[0], t = b1.timings;
  const rows = b1.messages.filter((m) => m.call === "gather");
  return `<h4 style="margin:14px 0 6px;font-size:12px">${mpiLabel()}, batch 1</h4>
    <table><tr><th>from</th><th class="num">bytes</th><th class="num">FAISS search (ms)</th><th class="num">send returned after (ms)</th></tr>
    ${rows.map((m) => `<tr><td>rank ${m.src}</td><td class="num">${m.bytes}</td><td class="num">${(b1.shards[m.src - 1].search_s * 1e3).toFixed(3)}</td><td class="num">${(m.send_s * 1e3).toFixed(3)}</td></tr>`).join("")}</table>
    <p class="lead" style="margin-top:6px">Rank 0's single gather waited ${(t.gather_wait * 1e3).toFixed(3)} ms for ${t.gather_bytes} bytes; that wait includes the slowest shard's search (${(t.search_max * 1e3).toFixed(3)} ms).</p>`;
}

// The pipelined schedule's three coordinator threads, as in print_summary() of the script.
const TIMING_STAGES = [
  ["Encode (Thread-1)", (t) => t.encode],
  ["bcast + search + gather (Thread-2)", (t) => t.fanout + t.gather_wait],
  ["merge + rerank (Thread-3)", (t) => t.merge + t.rerank],
];

/** Stage start times (ms) per batch, run back to back and as a 3-stage pipeline. */
function scheduleTimes(batches) {
  const dur = batches.map((b) => TIMING_STAGES.map(([, f]) => f(b.timings) * 1e3));
  const seq = [], pipe = [];
  let now = 0;
  dur.forEach((row, i) => {
    seq.push(row.map((d) => { const s = now; now += d; return s; }));
    // A stage starts once this batch left the previous stage and the previous batch left this one.
    const starts = [];
    row.forEach((_, j) => starts.push(Math.max(
      j ? starts[j - 1] + row[j - 1] : 0,
      i ? pipe[i - 1][j] + dur[i - 1][j] : 0)));
    pipe.push(starts);
  });
  const end = (starts) => Math.max(...starts.flatMap((r, i) => r.map((s, j) => s + dur[i][j])));
  return { dur, seq, pipe, seqTotal: end(seq), pipeTotal: end(pipe) };
}

function viewTiming() {
  if (!wt.mpi) return needsMpi("Stage times come from a real MPI run. Several questions with a small micro-batch give several batches to schedule.");
  const batches = wt.mpi.trace.batches, t = batches[0].timings;
  const rows = [["Stage 1 encode", t.encode], ["Stage 2a broadcast", t.fanout], ["Stage 2b search (slowest shard)", t.search_max],
    ["Stage 2c gather wait", t.gather_wait], ["Stage 3 merge", t.merge], ["Stage 4 rerank", t.rerank]];
  const max = Math.max(...rows.map((r) => r[1]));
  const s = scheduleTimes(batches);
  const slowest = Math.max(...s.dur.flat());
  return `<p class="lead">${mpiLabel()}. Batch 1, per stage (2b happens inside the 2c wait, so it is not added twice):</p>
    ${rows.map(([name, v]) => `<div class="hit" style="grid-template-columns:200px 1fr 70px"><span>${name}</span>${scoreBar(v, max, "var(--series-1)")}<span>${(v * 1e3).toFixed(3)} ms</span></div>`).join("")}
    <p class="lead" style="margin:14px 0 4px">All ${batches.length} micro-batch(es): ${s.seqTotal.toFixed(3)} ms one after another vs ${s.pipeTotal.toFixed(3)} ms pipelined (computed), ${(s.seqTotal / s.pipeTotal).toFixed(2)}×. In steady state a pipelined batch leaves every ${slowest.toFixed(3)} ms, the slowest stage.</p>
    <svg id="wt-gantt" width="100%"></svg>
    <div class="legend" style="display:flex;gap:12px;flex-wrap:wrap;font-size:11px">${TIMING_STAGES.map(([n], j) => `<span class="key" style="display:inline-flex;gap:5px;align-items:center"><span class="swatch-dot" style="background:var(--series-${j + 1})"></span>${n}</span>`).join("")}</div>
    <p class="lead" style="margin-top:8px">Toy timings are fractions of a millisecond and noisy; the real system's measured pipeline speedup is under Measured results → Pipeline &amp; encoder.</p>`;
}

function drawTimingGantt() {
  const svg = document.getElementById("wt-gantt");
  if (!svg || !wt.mpi) return;
  const s = scheduleTimes(wt.mpi.trace.batches);
  const rows = [];
  [["sequential", s.seq], ["pipelined", s.pipe]].forEach(([name, starts]) => {
    TIMING_STAGES.forEach(([stage], j) => rows.push({
      label: `${name === "sequential" ? "seq" : "pipe"} · ${stage.split(" (")[0]}`,
      bars: starts.map((r, i) => ({ start: r[j], dur: s.dur[i][j], color: cssVar(`--series-${j + 1}`), text: "B" + (i + 1),
        tip: `<div class="row"><b>${name}, batch ${i + 1}</b></div><div class="row"><span>${esc(stage)}</span><b>${s.dur[i][j].toFixed(3)} ms</b></div>` })),
    }));
  });
  drawGantt(svg, rows, { labelWidth: 200, xTitle: "ms since the first batch started" });
}

async function runMpi() {
  const btn = document.getElementById("wt-mpi"), status = document.getElementById("wt-status");
  const shards = +document.getElementById("wt-shards").value;
  btn.disabled = true;
  document.querySelectorAll("[data-run-mpi]").forEach((b) => { b.disabled = true; });
  status.className = "wt-status";
  status.textContent = `Running mpiexec -n ${shards + 1} …`;
  try {
    const res = await fetch("/api/walkthrough/mpi", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q: document.getElementById("wt-q").value, shards,
        threads: +document.getElementById("wt-threads").value, mpi_batch: +document.getElementById("wt-batch").value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "HTTP " + res.status);
    wt.mpi = data;
    status.innerHTML = `Ran <code>${esc(data.command)}</code> in ${data.wall_s.toFixed(2)} s: ${data.trace.n_ranks} processes, ${data.trace.batches.length} micro-batch(es). Steps B3, C3, C5 and C9 now include what it measured.`;
    document.getElementById("wt-narration-text").textContent = data.narration;
    document.getElementById("wt-narration").hidden = false;
  } catch (err) {
    status.className = "wt-status error";
    status.textContent = "mpiexec run failed: " + err.message;
    document.querySelectorAll("[data-run-mpi]").forEach((b) => { b.disabled = false; });
    return;
  } finally {
    btn.disabled = false;
  }
  if (wt.data) renderWalkthroughStep();
}

Object.assign(WT_VIEWS, { B3: viewPlacement, C9: viewTiming });
const WT_AFTER = { C9: drawTimingGantt };

function renderWalkthroughStep() {
  const { data, index } = wt;
  const step = data.steps[index];
  document.getElementById("wt-text").innerHTML = `
    <span class="code">Part ${esc(step.part)} · ${esc(data.parts[step.part])}</span>
    <h3>${esc(step.code)} · ${esc(step.title)}${step.rag_box ? `<span class="rag" title="Box number in RAG.png">RAG box ${step.rag_box}</span>` : ""}</h3>
    <dl><dt>Who / where</dt><dd>${esc(step.who)}</dd>
    <dt>What happens</dt><dd>${esc(step.what)}</dd>
    <dt>In the real project</dt><dd>${esc(step.real)}</dd></dl>`;
  document.getElementById("wt-visual").innerHTML = WT_VIEWS[step.code](step.data);
  if (WT_AFTER[step.code]) WT_AFTER[step.code]();
  document.querySelectorAll(".wt-chip").forEach((c) => c.classList.toggle("active", +c.dataset.index === index));
  document.getElementById("wt-prev").disabled = index === 0;
  document.getElementById("wt-next").disabled = index === data.steps.length - 1;
  document.getElementById("wt-pos").textContent = `step ${index + 1} of ${data.steps.length} · ← → keys move between steps`;
  if (!location.hash.startsWith("#m-")) history.replaceState(null, "", "#wt-" + step.code);
}

function renderWalkthroughNav() {
  const nav = document.getElementById("wt-steps");
  const parts = [...new Set(wt.data.steps.map((s) => s.part))];
  nav.innerHTML = parts.map((p) => `<div class="wt-group"><span class="part">${esc(p)} · ${esc(wt.data.parts[p])}</span><div class="chips">
    ${wt.data.steps.map((s, i) => s.part === p ? `<button type="button" class="wt-chip" data-index="${i}" title="${esc(s.title)}">${esc(s.code)}</button>` : "").join("")}
    </div></div>`).join("");
  nav.querySelectorAll(".wt-chip").forEach((c) => c.addEventListener("click", () => { wt.index = +c.dataset.index; renderWalkthroughStep(); }));
  document.getElementById("wt-vocab").innerHTML = "Words the toy encoder knows (click to add):"
    + wt.data.vocab.map((w) => `<button type="button" data-word="${esc(w)}">${esc(w)}</button>`).join("");
  document.querySelectorAll("#wt-vocab button").forEach((b) => b.addEventListener("click", () => {
    const q = document.getElementById("wt-q");
    q.value = (q.value.trim() + " " + b.dataset.word).trim();
  }));
}

async function runWalkthrough() {
  const params = new URLSearchParams({
    q: document.getElementById("wt-q").value,
    shards: document.getElementById("wt-shards").value,
    nprobe: document.getElementById("wt-nprobe").value,
  });
  const res = await fetch("/api/walkthrough?" + params);
  if (!res.ok) {
    document.getElementById("wt-text").textContent = "Walkthrough failed: HTTP " + res.status;
    return;
  }
  const first = !wt.data;
  wt.data = await res.json();
  const linked = first ? wt.data.steps.findIndex((s) => "#wt-" + s.code === location.hash) : -1;
  wt.index = linked >= 0 ? linked : Math.min(wt.index, wt.data.steps.length - 1);
  renderWalkthroughNav();
  renderWalkthroughStep();
}

function initWalkthrough() {
  const move = (delta) => {
    if (!wt.data) return;
    wt.index = Math.max(0, Math.min(wt.data.steps.length - 1, wt.index + delta));
    renderWalkthroughStep();
  };
  document.getElementById("wt-form").addEventListener("submit", (ev) => { ev.preventDefault(); runWalkthrough(); });
  document.getElementById("wt-shards").addEventListener("change", runWalkthrough);
  document.getElementById("wt-nprobe").addEventListener("change", runWalkthrough);
  document.getElementById("wt-mpi").addEventListener("click", runMpi);
  document.getElementById("wt-visual").addEventListener("click", (ev) => {
    if (ev.target.closest("[data-run-mpi]")) runMpi();
  });
  document.getElementById("wt-prev").addEventListener("click", () => move(-1));
  document.getElementById("wt-next").addEventListener("click", () => move(1));
  document.getElementById("walkthrough").addEventListener("keydown", (ev) => {
    if (ev.target.matches("input, select")) return;
    if (ev.key === "ArrowLeft") move(-1);
    if (ev.key === "ArrowRight") move(1);
  });
  runWalkthrough();
}

// ---------------------------------------------------------------------------
// Measured results (/api/metrics): notebook Part E on results/raw/.
// ---------------------------------------------------------------------------

const M = { data: null, tab: "sweep", kind: { strong: "ivf_sq8", weak: "ivf_sq8" }, live: null };
const M_TABS = [
  ["sweep", "Recall & latency"], ["fit", "Throughput & scaling law"], ["strong", "Strong scaling"],
  ["weak", "Weak scaling"], ["hardware", "Hardware limits"], ["mpi", "MPI cost"], ["pipeline", "Pipeline & encoder"],
];
// Tabs that read another tab's section of /api/metrics.
const M_SOURCE = { fit: "sweep" };

const seriesColor = (i) => cssVar("--series-" + (i + 1));
const pct = (v) => Math.round(v * 100) + "%";
const x2 = (v) => v.toFixed(2) + "×";

function legendHtml(items) {
  return `<div class="legend">${items.map(([label, color, dashed]) => `<span class="key">${dashed
    ? `<span class="line-key" style="border-color:${color}"></span>`
    : `<span class="swatch" style="background:${color}"></span>`}${esc(label)}</span>`).join("")}</div>`;
}
const card = (title, desc, body) => `<div class="m-card"><h4>${esc(title)}</h4>${desc ? `<p class="desc">${desc}</p>` : ""}${body}</div>`;
const tableHtml = (head, rows) => `<table><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
const tableView = (head, rows) => `<details><summary>Table view</summary>${tableHtml(head, rows)}</details>`;
function hbars(items) {
  const max = Math.max(...items.map((i) => i.value));
  return items.map((i) => `<div class="hit" style="grid-template-columns:minmax(110px,40%) 1fr auto"><span>${esc(i.label)}</span>${scoreBar(i.value, max, i.color)}<span>${i.text}</span></div>`).join("");
}
function kindButtons(tab, kinds) {
  return `<div class="m-sub" data-kind-tab="${tab}">${kinds.map((k) => `<button type="button" data-kind="${k.kind}" class="${k.kind === M.kind[tab] ? "active" : ""}">${esc(k.title)}</button>`).join("")}</div>`;
}
function bindKindButtons() {
  document.querySelectorAll("[data-kind-tab] button").forEach((b) => b.addEventListener("click", () => {
    M.kind[b.parentElement.dataset.kindTab] = b.dataset.kind;
    renderMetrics();
  }));
}
const pointTip = (title, rows) => `<div class="row"><b>${esc(title)}</b></div>` + rows.map(([k, v]) => `<div class="row"><span class="muted">${k}</span><b>${v}</b></div>`).join("");

/** Model series for one index kind; `value` picks the plotted metric from each point. */
function modelSeries(kind, value, extra) {
  return kind.series.map((s, i) => ({
    label: s.label, color: seriesColor(i),
    points: s.points.filter((p) => value(p) !== null).map((p) => Object.assign({
      x: p.p, y: value(p),
      tip: pointTip(`${s.label}, p = ${p.p}`, [["ranks × threads", `${p.ranks} × ${p.threads}`], ["T(p)", p.t.toFixed(3) + " s"],
        ["S(p)", p.speedup.toFixed(2)], ["E(p)", p.efficiency.toFixed(2)], ["Karp-Flatt e(p)", p.karp_flatt === null ? "—" : p.karp_flatt.toFixed(3)]]),
    }, extra ? extra(p) : {})),
  }));
}
const pTicks = (kind) => [...new Set(kind.series.flatMap((s) => s.points.map((p) => p.p)))].sort((a, b) => a - b).map((p) => ({ x: p, label: String(p) }));
const coresLine = (d) => [{ x: d.p_cores + 0.5, label: "efficiency cores join →" }];

const M_BUILD = {
  sweep(d) {
    const ticks = d.shards.map((s) => ({ x: s, label: "S=" + s }));
    const spreads = d.corpora.map((c) => {
      const sp = (key) => Math.max(...c.points.map((p) => p[key].max / p[key].min));
      return { corpus: c.corpus, p50: sp("p50_ms"), p99: sp("p99_ms") };
    });
    const tailWorse = spreads.every((x) => x.p99 > x.p50);
    const html = `<div class="formula">recall@k = |exact top-k ∩ returned top-k| / k &nbsp;·&nbsp; p50 / p95 / p99 = percentiles of per-query latency (search + merge)</div>
      <p class="source">shard_sweep_repeated.jsonl — ${d.runs} runs over ${d.corpora.length} corpora and ${d.shards.length} shard counts, ${d.queries} queries each, k = ${d.k}, m = ${d.m}, rerank ${d.rerank ? "on" : "off"}. Points = median of the repeated runs, whiskers = min–max.</p>
      <div class="m-grid">
        ${card("Recall@10 vs shard count", "Recall rises with S. The notebook (E1) traces this to a confound, not a benefit of sharding: smaller shards get a smaller clamped nlist, so the fixed nprobe = 16 probes a larger share of each shard, and S·m candidates are merged.",
          `<svg id="m-recall" width="100%" height="210"></svg>${legendHtml(d.corpora.map((c, i) => [c.corpus + " (stored median)", seriesColor(i)]).concat(M.live ? [["scifact, recomputed live (hollow)", cssVar("--text-primary")]] : []))}
           <div style="margin-top:10px"><button type="button" class="wt-run secondary" id="m-live-btn">Recompute live on indexes/scifact</button></div><div id="m-live-out">${M.live ? liveTable(d) : ""}</div>`)}
        ${card("Latency p50 and p99 vs shard count", "Per-query time from the start of the shard searches to the end of the merge; the exact-search check is excluded.",
          `<svg id="m-lat" width="100%" height="210"></svg>${legendHtml(d.corpora.map((c, i) => [c.corpus, seriesColor(i)]).concat([["p99 (dashed); p50 solid", cssVar("--text-muted"), true]]))}
           ${tableView(["corpus", "S", "recall@10", "p50 ms", "p95 ms", "p99 ms", "runs"], d.corpora.flatMap((c) => c.points.map((p) => [esc(c.corpus), p.shards, p.recall.toFixed(4), p.p50_ms.median.toFixed(3), p.p95_ms.median.toFixed(3), p.p99_ms.median.toFixed(3), p.reps])))}`)}
      </div>
      <p class="m-finding">Run-to-run spread (slowest ÷ fastest run at any S): ${spreads.map((x) => `${esc(x.corpus)} p50 up to ${x2(x.p50)}, p99 up to ${x2(x.p99)}`).join("; ")}.${tailWorse ? " The tail varies more than the median, which is why the project reports medians of repeated, order-alternated runs." : ""}</p>`;
    return {
      html,
      draw() {
        const series = d.corpora.map((c, i) => ({
          label: c.corpus, color: seriesColor(i),
          points: c.points.map((p) => ({ x: p.shards, y: p.recall, tip: pointTip(`${c.corpus}, S = ${p.shards}`, [["recall@10 (median)", p.recall.toFixed(4)], ["runs", p.reps]]) })),
        }));
        if (M.live) {
          series.push({ label: "scifact, live", color: cssVar("--text-primary"), hollow: true, noLine: true,
            points: M.live.results.map((r) => ({ x: r.shards, y: r.recall, tip: pointTip(`scifact live, S = ${r.shards}`, [["recall@10", r.recall.toFixed(4)], ["queries", r.queries]]) })) });
        }
        drawXYChart(document.getElementById("m-recall"), series, { xTicks: ticks, yMax: 1, yFmt: (v) => v.toFixed(3) });
        drawXYChart(document.getElementById("m-lat"), d.corpora.flatMap((c, i) => ["p50_ms", "p99_ms"].map((key) => ({
          label: `${c.corpus} ${key.slice(0, 3)}`, color: seriesColor(i), dash: key === "p99_ms",
          points: c.points.map((p) => ({ x: p.shards, y: p[key].median, lo: p[key].min, hi: p[key].max,
            tip: pointTip(`${c.corpus}, S = ${p.shards}`, [[key.slice(0, 3) + " median", p[key].median.toFixed(3) + " ms"], ["min–max", `${p[key].min.toFixed(3)}–${p[key].max.toFixed(3)} ms`]]) })),
        }))), { xTicks: ticks, yMin: 0, yFmt: (v) => v.toFixed(2) + " ms" });
        document.getElementById("m-live-btn").addEventListener("click", runLiveRecall);
      },
    };
  },

  fit(d) {
    const ticks = d.shards.map((s) => ({ x: s, label: "S=" + s }));
    const logTicks = d.shards.map((s) => ({ x: Math.log(s), label: "S=" + s }));
    const html = `<div class="formula">QPS ≈ S / (α·log S + β·RTT + γ) &nbsp;→&nbsp; one machine, RTT = 0: &nbsp;S / QPS ≈ α·log S + γ</div>
      <p class="source">The proposal's scaling model, fitted by least squares on the repeated sweep's QPS medians (as <code>fit_scaling_law</code> in run_bench.py does). On the right it is drawn where it is fitted: S/QPS against log S, where the model is a straight line; R² = share of the variation the line explains.</p>
      <div class="m-grid">
        ${card("Throughput vs shard count", "Retrieval-only QPS (evaluation excluded), median and min–max of the runs.",
          `<svg id="m-qps" width="100%" height="210"></svg>${legendHtml(d.corpora.map((c, i) => [c.corpus, seriesColor(i)]))}`)}
        ${card("Scaling-law fit", "Points = measured S/QPS; dashed = fitted line.",
          `<svg id="m-fit" width="100%" height="210"></svg>${legendHtml(d.corpora.map((c, i) => [`${c.corpus}: α = ${c.fit.alpha_ms.toFixed(3)} ms, γ = ${c.fit.gamma_ms.toFixed(3)} ms, R² = ${c.fit.r2.toFixed(2)}`, seriesColor(i)]))}
           ${tableView(["corpus", "S", "QPS median", "S/QPS (ms)"], d.corpora.flatMap((c) => c.points.map((p, j) => [esc(c.corpus), p.shards, fmtCompact(p.qps.median), c.fit.s_over_qps_ms[j].toFixed(4)])))}`)}
      </div>
      <p class="m-finding">${d.corpora.map((c) => { const a = c.points[0], b = c.points[c.points.length - 1]; return `${esc(c.corpus)}: ${fmtCompact(a.qps.median)} QPS at S = ${a.shards} → ${fmtCompact(b.qps.median)} at S = ${b.shards} (${x2(b.qps.median / a.qps.median)})`; }).join("; ")}. On one machine the shards are searched in turn, so a positive α — cost growing with log S — means partitioning lowers throughput here (claim C8 in ARTIFACT.md).</p>`;
    return {
      html,
      draw() {
        drawXYChart(document.getElementById("m-qps"), d.corpora.map((c, i) => ({
          label: c.corpus, color: seriesColor(i),
          points: c.points.map((p) => ({ x: p.shards, y: p.qps.median, lo: p.qps.min, hi: p.qps.max,
            tip: pointTip(`${c.corpus}, S = ${p.shards}`, [["QPS median", fmtCompact(p.qps.median)], ["min–max", `${fmtCompact(p.qps.min)}–${fmtCompact(p.qps.max)}`]]) })),
        })), { xTicks: ticks, yMin: 0 });
        const maxLog = Math.log(Math.max(...d.shards));
        const grid = Array.from({ length: 21 }, (_, i) => (maxLog * i) / 20);
        drawXYChart(document.getElementById("m-fit"), d.corpora.flatMap((c, i) => [
          { label: c.corpus, color: seriesColor(i), noLine: true,
            points: c.fit.log_s.map((x, j) => ({ x, y: c.fit.s_over_qps_ms[j], tip: pointTip(`${c.corpus}, S = ${d.shards[j]}`, [["S/QPS", c.fit.s_over_qps_ms[j].toFixed(4) + " ms"]]) })) },
          { label: c.corpus + " fit", color: seriesColor(i), dash: true, noMarkers: true,
            points: grid.map((x) => ({ x, y: c.fit.alpha_ms * x + c.fit.gamma_ms })) },
        ]), { xTicks: logTicks, xTitle: "log S", yMin: 0, yFmt: (v) => v.toFixed(2) + " ms" });
      },
    };
  },

  strong(d) {
    const k = d.kinds.find((x) => x.kind === M.kind.strong) || d.kinds[0];
    const maxP = Math.max(...k.series.flatMap((s) => s.points.map((p) => p.p)));
    const atMax = k.series.map((s) => [s.label, s.points.find((p) => p.p === maxP)]).filter(([, p]) => p);
    const best = atMax.reduce((a, b) => (b[1].speedup > a[1].speedup ? b : a));
    const effIn = (pred) => Math.min(...k.series.flatMap((s) => s.points.filter((p) => pred(p.p)).map((p) => p.efficiency)));
    const html = `${kindButtons("strong", d.kinds)}
      <div class="formula">S(p) = T(1) / T(p) &nbsp;·&nbsp; E(p) = S(p) / p &nbsp;·&nbsp; Karp-Flatt e(p) = (1/S(p) − 1/p) / (1 − 1/p)</div>
      <p class="source">scaling_${esc(k.kind)}.jsonl — fixed total work (two-phase IVF kernel, run_scaling.py): ${k.queries.toLocaleString()} queries over ${k.n_docs.toLocaleString()} documents; p = ranks × threads; T(p) = median of ${k.reps} timed passes, T(1) = ${k.t1.toFixed(2)} s; whiskers = min–max. A Karp-Flatt e that grows with p means overhead grows with p, not a fixed serial part.</p>
      <div class="m-grid">
        ${card("Speedup S(p)", "", `<svg id="m-sp" width="100%" height="220"></svg>`)}
        ${card("Efficiency E(p)", "", `<svg id="m-eff" width="100%" height="220"></svg>`)}
        ${card("Karp-Flatt serial fraction e(p)", "", `<svg id="m-kf" width="100%" height="220"></svg>`)}
      </div>
      ${legendHtml(k.series.map((s, i) => [s.label, seriesColor(i)]).concat([["ideal S(p) = p", cssVar("--text-muted"), true]]))}
      ${tableView(["model", "p", "ranks × threads", "S(p)", "E(p)", "e(p)", "recall@10"], atMax.map(([label, p]) => [esc(label), p.p, `${p.ranks} × ${p.threads}`, p.speedup.toFixed(2), p.efficiency.toFixed(2), p.karp_flatt === null ? "—" : p.karp_flatt.toFixed(3), p.recall == null ? "—" : p.recall.toFixed(4)]))}
      <p class="m-finding">${esc(k.title)} at p = ${maxP}: fastest is ${esc(best[0])}, S = ${best[1].speedup.toFixed(2)}, E = ${best[1].efficiency.toFixed(2)}. Efficiency stays ≥ ${effIn((p) => p <= d.p_cores).toFixed(2)} up to p = ${d.p_cores} (performance cores only) and drops to ${effIn((p) => p > d.p_cores).toFixed(2)} at worst once the efficiency cores join.</p>`;
    return {
      html,
      draw() {
        const ticks = pTicks(k);
        const ideal = { label: "ideal", color: cssVar("--text-muted"), dash: true, noMarkers: true, points: ticks.map((t) => ({ x: t.x, y: t.x })) };
        drawXYChart(document.getElementById("m-sp"), [ideal, ...modelSeries(k, (p) => p.speedup, (p) => ({ lo: p.lo, hi: p.hi }))],
          { xTicks: ticks, yMin: 0, refX: coresLine(d), xTitle: "p = ranks × threads" });
        drawXYChart(document.getElementById("m-eff"), modelSeries(k, (p) => p.efficiency),
          { xTicks: ticks, yMin: 0, yMax: 1.1, refY: [{ y: 1, label: "ideal" }], refX: coresLine(d), xTitle: "p", yFmt: (v) => v.toFixed(1) });
        drawXYChart(document.getElementById("m-kf"), modelSeries(k, (p) => p.karp_flatt),
          { xTicks: ticks.filter((t) => t.x > 1), refX: coresLine(d), xTitle: "p", yFmt: (v) => v.toFixed(2) });
        bindKindButtons();
      },
    };
  },

  weak(d) {
    if (!d.kinds.length) return { html: "<p>No weak_scaling_*.jsonl in results/raw/.</p>" };
    const k = d.kinds.find((x) => x.kind === M.kind.weak) || d.kinds[0];
    const maxP = Math.max(...k.series.flatMap((s) => s.points.map((p) => p.p)));
    // For weak scaling, T(1)/T(p) (the series' "speedup" field) is the efficiency itself.
    const atMax = k.series.map((s) => [s.label, s.points.find((p) => p.p === maxP)]).filter(([, p]) => p);
    const html = `${kindButtons("weak", d.kinds)}
      <div class="formula">weak-scaling efficiency = T(1) / T(p), with the work per processing element fixed</div>
      <p class="source">weak_scaling_${esc(k.kind)}.jsonl — each PE gets the same ${k.queries_per_pe} queries, so ideal time stays constant and the efficiency stays at 1. When it falls, a resource the PEs share (memory bandwidth, slower cores) is the limit, not the problem size. T(1) = ${k.t1.toFixed(3)} s.</p>
      <div class="m-grid">${card("Weak-scaling efficiency", "", `<svg id="m-weak" width="100%" height="230"></svg>${legendHtml(k.series.map((s, i) => [s.label, seriesColor(i)]))}
        ${tableView(["model", "p", "ranks × threads", "T(p) s", "T(1)/T(p)"], k.series.flatMap((s) => s.points.map((p) => [esc(s.label), p.p, `${p.ranks} × ${p.threads}`, p.t.toFixed(3), p.speedup.toFixed(2)])))}`)}</div>
      <p class="m-finding">${esc(k.title)} at p = ${maxP}: ${atMax.map(([label, p]) => `${esc(label)} ${p.speedup.toFixed(2)}`).join("; ")}.</p>`;
    return {
      html,
      draw() {
        drawXYChart(document.getElementById("m-weak"), modelSeries(k, (p) => p.speedup, (p) => ({ lo: p.lo, hi: p.hi })),
          { xTicks: pTicks(k), yMin: 0, yMax: 1.1, refY: [{ y: 1, label: "ideal" }], refX: coresLine(d), xTitle: "processing elements p", yFmt: (v) => v.toFixed(1) });
        bindKindButtons();
      },
    };
  },

  hardware(d) {
    const html = `<div class="formula">intensity = 2d / bytes per vector (d = 384) &nbsp;·&nbsp; achieved = q · n_scanned · 2d / t_scan &nbsp;·&nbsp; roof = min(bandwidth × intensity, compute ceiling)</div>
      <p class="source">bandwidth_probe.jsonl — r processes each stream their own array (probe_bandwidth.py). compute_probe.json — measured compute ceilings. Roofline points from scaling_*.jsonl (1 rank, 1 and 10 threads); IVF scans n_scanned = N · nprobe / nlist vectors on average, so its rates are estimates.</p>
      <div class="m-grid">
        ${card("Shared memory bandwidth", "Aggregate GB/s over all processes, and what each process gets.",
          `<svg id="m-bw" width="100%" height="220"></svg>${legendHtml([["aggregate", seriesColor(0)], ["per process", seriesColor(1), true]])}`)}
        ${card("Roofline of the scan kernel", "How close each index's scan gets to the roof set by bandwidth or compute.",
          tableHtml(["index", "threads", "flop/byte", "achieved GFLOP/s", "roof GFLOP/s", "of roof"], d.roofline.map((r) => [esc(r.title), r.threads, r.intensity.toFixed(2), r.gflop_s.toFixed(1), r.roof_gflop_s == null ? "—" : r.roof_gflop_s.toFixed(1), r.roof_gflop_s ? pct(r.gflop_s / r.roof_gflop_s) : "—"]))
          + `<p class="desc" style="margin-top:6px">Above 100% means the scan ran faster than the float32 ceiling measured by probe_compute.py (cache-resident database, BLAS disabled as in the scaling runs), so for that kernel the probe's ceiling is not a hard limit.</p>`
          + tableView(["kernel", "threads", "ceiling GFLOP/s"], d.ceilings.map((c) => [esc(c.kernel), c.threads, c.gflop_s.toFixed(1)])))}
      </div>
      <p class="m-finding">One process streams ${d.bw_1.toFixed(0)} GB/s, ${pct(d.bw_1 / d.bw_max)} of the ${d.bw_max.toFixed(0)} GB/s all processes reach together, so added processes share a bandwidth the first one already mostly uses.</p>`;
    return {
      html,
      draw() {
        const tip = (b) => pointTip(`${b.ranks} process(es)`, [["aggregate", b.aggregate_gb_s.toFixed(1) + " GB/s"], ["per process", b.per_rank_gb_s.toFixed(1) + " GB/s"]]);
        drawXYChart(document.getElementById("m-bw"), [
          { label: "aggregate", color: seriesColor(0), points: d.bandwidth.map((b) => ({ x: b.ranks, y: b.aggregate_gb_s, tip: tip(b) })) },
          { label: "per process", color: seriesColor(1), dash: true, points: d.bandwidth.map((b) => ({ x: b.ranks, y: b.per_rank_gb_s, tip: tip(b) })) },
        ], { yMin: 0, refX: coresLine(d), xTitle: "processes streaming memory", yFmt: (v) => v.toFixed(0) + " GB/s" });
      },
    };
  },

  mpi(d) {
    const shares = d.breakdown.map((b) => b.comm_share);
    const labels = [...new Set(d.docker.flatMap((t) => t.points.map((p) => `${p.ranks}×${p.threads}`)))];
    const html = `<div class="formula">communication share = (bcast + allgather + gather) / wall time of a pass</div>
      <p class="source">scaling_ivf_sq8.jsonl (1 thread per rank) — rank 0's phases per pass, including waiting for the slowest rank inside the collectives. docker/scaling_docker_ivf_flat.jsonl — every rank in its own container over TCP vs all ranks in one container (shared memory); medians over the launches.</p>
      <div class="m-grid">
        ${card("Pure MPI: where rank 0's time goes", "Label above each column = communication share.",
          `<svg id="m-stack" width="100%" height="230"></svg>${legendHtml([["compute (coarse + scan)", seriesColor(0)], ["MPI collectives + waiting", seriesColor(1)], ["merge", seriesColor(2)]])}
           ${tableView(["ranks", "compute s", "collectives s", "merge s", "wall s", "comm share"], d.breakdown.map((b) => [b.ranks, b.compute_s.toFixed(3), b.comm_s.toFixed(4), b.merge_s.toFixed(4), b.wall_s.toFixed(3), (b.comm_share * 100).toFixed(1) + "%"]))}`)}
        ${card("Docker: TCP messaging vs shared memory", "Speedup T(1)/T(p) per ranks × threads; hover for the communication share.",
          `<svg id="m-docker" width="100%" height="230"></svg>${legendHtml(d.docker.map((t, i) => [t.name, seriesColor(i)]))}
           ${tableView(["topology", "ranks × threads", "speedup", "comm share", "launches"], d.docker.flatMap((t) => t.points.map((p) => [esc(t.name), `${p.ranks} × ${p.threads}`, p.speedup.toFixed(2), (p.comm_share * 100).toFixed(1) + "%", p.launches])))}`)}
      </div>
      <p class="m-finding">On one machine (pure MPI, IVF-SQ8) the collectives take ${(Math.min(...shares) * 100).toFixed(1)}–${(Math.max(...shares) * 100).toFixed(1)}% of rank 0's time per pass across ${d.breakdown.length} rank counts${d.docker.length === 2 ? `; across the Docker configurations, the median communication share is up to ${pct(Math.max(...d.docker[1].points.map((p) => p.comm_share)))} over TCP vs up to ${pct(Math.max(...d.docker[0].points.map((p) => p.comm_share)))} in one container` : ""}.</p>`;
    return {
      html,
      draw() {
        drawStackedColumns(document.getElementById("m-stack"), d.breakdown.map((b) => ({
          label: b.ranks + " rank" + (b.ranks > 1 ? "s" : ""), note: (b.comm_share * 100).toFixed(1) + "%",
          segments: [{ name: "compute", value: b.compute_s, color: seriesColor(0) }, { name: "collectives + waiting", value: b.comm_s, color: seriesColor(1) }, { name: "merge", value: b.merge_s, color: seriesColor(2) }],
        })), { yFmt: (v) => v.toFixed(2) + " s" });
        drawGroupedBarChart(document.getElementById("m-docker"), labels.map((lab) => ({
          label: lab,
          bars: d.docker.map((t, i) => [t, i, t.points.find((p) => `${p.ranks}×${p.threads}` === lab)]).filter(([, , p]) => p).map(([t, i, p]) => ({
            color: seriesColor(i), value: p.speedup,
            tip: pointTip(`${t.name}, ${p.ranks} × ${p.threads}`, [["speedup", x2(p.speedup)], ["comm share", (p.comm_share * 100).toFixed(1) + "%"], ["launches", p.launches]]),
          })),
        })));
      },
    };
  },

  pipeline(d) {
    const sa = d.modes.find((m) => m.mode === "standalone") || d.modes[0];
    const stages = Object.entries(sa.stages_ms).sort((a, b) => b[1] - a[1]);
    const total = stages.reduce((a, [, v]) => a + v, 0);
    const METRICS = [["measured", "measured T_seq / T_pipe"], ["bound", "bound Σtᵢ / max tᵢ"], ["stage_sum_over_wall", "stage-sum / wall (not used)"]];
    const html = `<div class="formula">measured = T_seq / T_pipe &nbsp;·&nbsp; bound = Σᵢ tᵢ / maxᵢ tᵢ (sequential stage times)</div>
      <p class="source">pipeline_speedup.jsonl — scifact, S = ${d.shards}, ${d.queries} queries; the same stage code run with --schedule sequential and --schedule pipelined, ${sa.runs} runs each, medians. The third bar is the overlap estimate PipelineStats prints; contention inside the pipelined run inflates the stage times it sums, so the project does not use it. encoder_scaling.jsonl — encoder replicas in isolation.</p>
      <div class="m-grid">
        ${card("Pipeline speedup", "A pipeline can at best finish one batch per slowest stage, hence the bound.",
          `<svg id="m-pipe" width="100%" height="220"></svg>${legendHtml(METRICS.map(([, l], i) => [l, seriesColor(i)]))}
           ${tableView(["mode", "T_seq s", "T_pipe s", "measured", "bound", "stage-sum/wall"], d.modes.map((m) => [esc(m.label), m.t_seq_s.toFixed(2), m.t_pipe_s.toFixed(2), x2(m.measured), x2(m.bound), x2(m.stage_sum_over_wall)]))}`)}
        ${card("Why the bound is low: per-query stage time", `${esc(sa.label)}, sequential schedule.`,
          hbars(stages.map(([name, v]) => ({ label: name, value: v, color: "var(--series-1)", text: `${v.toFixed(3)} ms (${pct(v / total)})` }))))}
        ${card("Encoder replicas, isolated", "Encoder time per query; ×GPU = speed relative to the GPU alone.",
          hbars(d.encoders.map((e) => ({ label: e.name, value: e.ms_per_query, color: e.device === "cpu" ? "var(--series-2)" : "var(--series-1)", text: `${e.ms_per_query.toFixed(2)} ms${e.vs_gpu ? ` (${x2(e.vs_gpu)} GPU)` : ""}` })))
          + legendHtml([["uses the GPU", seriesColor(0)], ["CPU only", seriesColor(1)]]))}
      </div>
      <p class="m-finding">${esc(sa.label)}: measured ${x2(sa.measured)} against a bound of ${x2(sa.bound)}, because encoding is ${pct(sa.stages_ms.encode / total)} of the per-query stage time — the other stages can hide at most the remaining ${pct(1 - sa.stages_ms.encode / total)}.</p>`;
    return {
      html,
      draw() {
        drawGroupedBarChart(document.getElementById("m-pipe"), d.modes.map((m) => ({
          label: m.label,
          bars: METRICS.map(([key, l], i) => ({ color: seriesColor(i), value: m[key], tip: pointTip(m.label, [[l, x2(m[key])]]) })),
        })));
      },
    };
  },
};

function liveTable(d) {
  const stored = Object.fromEntries((d.corpora.find((c) => c.corpus === "scifact") || { points: [] }).points.map((p) => [p.shards, p]));
  return `<p class="lead" style="margin:10px 0 6px">run_bench.py's loop rerun just now on indexes/scifact (${M.live.results[0]?.queries ?? 0} queries per S, k = ${M.live.k}, m = ${M.live.m}, stored shard-0 vectors as queries). Recall is a property of the index and the queries, so it reproduces exactly; QPS depends on the machine's load right now, so only its trend with S is comparable.</p>`
    + tableHtml(["S", "recall live", "recall stored", "p50 / p95 / p99 ms (live)", "QPS live", "QPS stored"], M.live.results.map((r) => [r.shards, r.recall.toFixed(4),
      stored[r.shards] ? stored[r.shards].recall.toFixed(4) : "—", `${r.p50_ms.toFixed(3)} / ${r.p95_ms.toFixed(3)} / ${r.p99_ms.toFixed(3)}`,
      fmtCompact(r.qps), stored[r.shards] ? fmtCompact(stored[r.shards].qps.median) : "—"]));
}

async function runLiveRecall() {
  const btn = document.getElementById("m-live-btn"), out = document.getElementById("m-live-out");
  btn.disabled = true;
  out.innerHTML = '<p class="lead" style="margin-top:8px">Running on the real scifact shard indexes…</p>';
  try {
    const res = await fetch("/api/metrics/live", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "HTTP " + res.status);
    if (!data.results.length) throw new Error("no built scifact index under indexes/scifact/s*/");
    M.live = data;
    renderMetrics();
  } catch (err) {
    out.innerHTML = `<p class="lead" style="margin-top:8px;color:var(--status-critical)">Live recomputation failed: ${esc(err.message)}</p>`;
    btn.disabled = false;
  }
}

function renderMetrics() {
  if (!M.data) return;
  document.querySelectorAll(".m-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === M.tab));
  const panel = document.getElementById("m-panel");
  const d = M.data[M_SOURCE[M.tab] || M.tab];
  if (!d || d.error) {
    panel.innerHTML = `<p>Could not read the result files for this view: ${esc(d ? d.error : "missing")}</p>`;
    return;
  }
  const view = M_BUILD[M.tab](d);
  panel.innerHTML = view.html;
  if (view.draw) view.draw();
}

async function loadMetrics() {
  const nav = document.getElementById("m-tabs");
  nav.innerHTML = M_TABS.map(([key, label]) => `<button type="button" class="m-tab" data-tab="${key}">${esc(label)}</button>`).join("");
  nav.querySelectorAll(".m-tab").forEach((b) => b.addEventListener("click", () => { M.tab = b.dataset.tab; renderMetrics(); }));
  const res = await fetch("/api/metrics");
  if (!res.ok) {
    document.getElementById("m-panel").textContent = "Could not load /api/metrics: HTTP " + res.status;
    return;
  }
  M.data = await res.json();
  const linked = M_TABS.find(([key]) => location.hash === "#m-" + key);
  if (linked) M.tab = linked[0];
  renderMetrics();
}

(async function boot() {
  initWalkthrough();
  loadMetrics();
  const [{ maxShards }] = await Promise.all([loadHistory(), loadCorpus()]);
  await initControlPlane(maxShards);
  connectLive();
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    renderLive();
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      renderMetrics();
      if (wt.data && WT_AFTER[wt.data.steps[wt.index].code]) WT_AFTER[wt.data.steps[wt.index].code]();
    }, 150);
  });
})();
