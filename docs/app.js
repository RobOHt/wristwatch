"use strict";
{
const $ = (s) => document.querySelector(s), probe = document.body.appendChild(document.createElement("i")), css = (v) => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color; }; // canvas cannot read light-dark()
probe.hidden = true;
const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
const ms = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(Math.round(v))} ms`, pct = (v, d = 0) => `${(100 * v).toFixed(d)}%`;
const interp = (xs, ys, x) => { if (x <= xs[0]) return ys[0]; let lo = 0, hi = xs.length - 1; if (x >= xs[hi]) return ys[hi]; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; } return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo]); };

// ---- the slider -------------------------------------------------------------------------------------------------
const CLIPS = [["abc", "Two-arm robot"], ["so100", "Hobby arm"], ["umi", "Handheld gripper"], ["droid", "Lab arm"]];
const video = $("#video"), slider = $("#shift"), canvas = $("#scope"), HALF = 1100;
let clip = null, asked = 0;
const reveal = () => {
  const o = clip.offset, late = Math.abs(o) < 15 ? null : o > 0 ? "The log runs late" : "The video runs late", frames = (Math.abs(o) * clip.fps / 1000).toFixed(1);
  $("#verdict").textContent = `${late ? `${late} by ${Math.abs(Math.round(o))} ms, ${frames} frames` : `These two agree to within a frame, at ${ms(o)}`} (90% interval ${ms(clip.low)} to ${ms(clip.high)}). The log explains ${pct(Math.max(0, clip.stored))} of the motion as published and ${pct(clip.explained)} at this offset.`;
};
const update = () => {
  const s = +slider.value; $("#shift-text").textContent = s === 0 ? "0 ms" : `${Math.abs(s)} ms ${s > 0 ? "earlier" : "later"}`;
  if (clip) $("#explained").textContent = pct(Math.max(0, interp(clip.grid, clip.curve, s))); draw();
};
const draw = () => {
  const w = canvas.clientWidth, h = canvas.clientHeight, r = Math.min(3, devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
  const c = canvas.getContext("2d"); c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h); if (!clip) return;
  const span = clip.video_ms.at(-1), now = Math.max(Math.min(HALF, span / 2), Math.min(span - HALF, (video.currentTime || 0) * 1000)), x = (t) => w / 2 + (t - now) / HALF * w / 2, y = (v) => h / 2 - Math.max(-1.25, Math.min(1.25, v)) * h * .37;
  c.strokeStyle = css("--line"); c.lineWidth = 1; c.beginPath(); c.moveTo(0, h / 2); c.lineTo(w, h / 2); c.stroke();
  const line = (ts, vs, off, color, width) => { c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round"; c.beginPath(); let on = false; for (let i = 0; i < ts.length; i++) { const px = x(ts[i] - off); if (px < -20 || px > w + 20) continue; if (on) c.lineTo(px, y(vs[i])); else c.moveTo(px, y(vs[i])); on = true; } c.stroke(); };
  line(clip.video_ms, clip.video, 0, css("--video"), 3); line(clip.log_ms, clip.log, +slider.value, css("--log"), 3);
  const head = x((video.currentTime || 0) * 1000); c.fillStyle = css("--ink"); c.fillRect(head - .75, 0, 1.5, h);
};
const load = async (key) => {
  const mine = ++asked, d = await (await fetch(`clips/${key}.json`)).json(); if (mine !== asked) return;
  clip = d; for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-pressed", b.dataset.key === key);
  video.src = `clips/${key}.mp4`; slider.value = 0; $("#verdict").textContent = ""; $("#caption").textContent = `${d.dataset}, ${d.fps} frames a second${d.task ? `. ${d.task[0].toUpperCase()}${d.task.slice(1)}` : ""}`;
  setRate(); update(); if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
};
const setRate = () => { video.playbackRate = $("#speed").getAttribute("aria-pressed") === "true" ? .25 : 1; };
for (const [key, name] of CLIPS) { const b = el("button", name); b.type = "button"; b.dataset.key = key; b.onclick = () => load(key); $(".tabs").append(b); }
slider.oninput = () => { $("#verdict").textContent = ""; update(); };
$("#answer").onclick = () => { if (!clip) return; const from = +slider.value, to = Math.round(clip.offset), t0 = performance.now(), still = matchMedia("(prefers-reduced-motion: reduce)").matches; const go = (t) => { const a = still ? 1 : Math.min(1, (t - t0) / 700), e = 1 - (1 - a) ** 3; slider.value = from + (to - from) * e; update(); if (a < 1) requestAnimationFrame(go); else reveal(); }; requestAnimationFrame(go); };
$("#play").onclick = () => { if (video.paused) video.play().catch(() => {}); else video.pause(); };
video.onplay = () => { $("#play").textContent = "Pause"; loop(); }; video.onpause = () => { $("#play").textContent = "Play"; }; video.onseeked = draw; video.onloadeddata = () => { setRate(); draw(); };
$("#speed").onclick = (e) => { const on = e.currentTarget.getAttribute("aria-pressed") !== "true"; e.currentTarget.setAttribute("aria-pressed", on); setRate(); };
let running = false; const loop = () => { if (running) return; running = true; const tick = () => { draw(); if (video.paused) running = false; else requestAnimationFrame(tick); }; tick(); };
new ResizeObserver(() => requestAnimationFrame(draw)).observe(canvas); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
load("abc");

// ---- charts -----------------------------------------------------------------------------------------------------
const NS = "http://www.w3.org/2000/svg", S = (tag, at, text) => { const n = document.createElementNS(NS, tag); for (const k in at) n.setAttribute(k, at[k]); if (text !== undefined) n.textContent = text; return n; };
/** Rows of dots on one axis. Dots that would overlap are stacked upwards. */
const dots = (box, rows, lo, hi, step, left, color, rowH, size, ends) => {
  let last = 0;
  const render = () => {
    const w = last = box.clientWidth, narrow = w < 620, dot = narrow ? size * .68 : size, L = narrow ? 0 : left, gap = narrow ? 24 : 0, tall = rows.map((_, i) => (Array.isArray(rowH) ? rowH[i] : rowH) + gap), H = tall.reduce((a, b) => a + b, 0) + 46, x = (v) => L + 8 + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (w - L - 16), svg = S("svg", { height: H, viewBox: `0 0 ${w} ${H}` });
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) { svg.append(S("line", { x1: x(v), x2: x(v), y1: 0, y2: H - 44, stroke: v === 0 ? css("--ink") : css("--line"), "stroke-width": v === 0 ? 1.5 : 1 }), S("text", { x: x(v), y: H - 26, "text-anchor": "middle", class: "soft" }, v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v)}`)); }
    svg.append(S("text", { x: L + 8, y: H - 4, class: "soft" }, ends[0]), S("text", { x: w - 8, y: H - 4, "text-anchor": "end", class: "soft" }, ends[1]));
    rows.forEach((r, i) => { const base = tall.slice(0, i + 1).reduce((a, b) => a + b, 0) - 6; svg.append(S("text", { x: 0, y: narrow ? base - tall[i] + 20 : base - 2 }, narrow && r.short ? r.short : r.name)); const used = []; for (const v of [...r.values].sort((a, b) => a - b)) { const px = x(v); let k = 0; while (used[k] !== undefined && px - used[k] < dot * 1.9) k++; used[k] = px; svg.append(S("circle", { cx: px, cy: base - k * dot * 1.75, r: dot, fill: color(v), "fill-opacity": .85 })); } });
    box.replaceChildren(svg);
  };
  new ResizeObserver(() => { if (box.clientWidth !== last) requestAnimationFrame(render); }).observe(box); render(); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
};
const late = (v) => v > 0 ? css("--log") : css("--video");

fetch("data.json").then((r) => r.json()).then((d) => {
  for (const n of document.querySelectorAll("[data-n]")) { const v = n.dataset.n.split(".").reduce((o, k) => o[k], d), f = n.dataset.f; n.textContent = f === "pct" ? pct(v) : f === "pct1" ? pct(v, 1) : typeof v === "number" && !Number.isInteger(v) && v > 2 ? (v >= 20 ? Math.round(v) : v.toFixed(1)) : v; }
  const mean = (r) => [r.left, r.right].filter((v) => v !== null).reduce((a, b, _, x) => a + b / x.length, 0), shape = (s) => d.abc.rows.filter((r) => r.shape === s).map(mean);
  dots($("#strip"), ["4:3", "16:9", "16:10"].map((s) => ({ name: `${s} pictures, ${d.abc.groups[s].n} episodes`, values: shape(s) })), -60, 120, 20, 210, late, [168, 60, 60], 3.8, ["log runs early, ms", "log runs late, ms"]);
  const labs = [...new Set(d.droid.readings.map((r) => r.lab))].sort();
  dots($("#droid"), labs.map((l) => ({ name: l, values: d.droid.readings.filter((r) => r.lab === l).map((r) => r.offset) })), -60, 60, 20, 110, () => css("--ink"), 26, 4.2, ["log early, ms", "log late, ms"]);

  const M = $("#matter"), WAY = [["stored", "as published", "--soft"], ["one_shift", "one shift for all", "--video"], ["by_station", "a shift per station", "--log"]], head = el("div", undefined, "m-group m-head");
  head.append(el("span", "The network sees"), el("span", `4:3 and 16:9 stations, ${d.matter["this row only | stored"].other.n} recordings`), el("span", `16:10 stations, ${d.matter["this row only | stored"]["16:10"].n} recordings`)); M.append(head);
  for (const [k, name] of [["this row only", "One row of the log"], ["this row and the 5 before", "Six rows, up to now"], ["5 rows either side", "Eleven rows, past and future"]]) {
    const g = el("div", undefined, "m-group"); g.append(el("h3", name));
    for (const s of ["other", "16:10"]) { const b = el("div", undefined, "m-bars"); b.dataset.s = s === "other" ? "4:3 and 16:9 stations" : "16:10 stations"; for (const [w, label, c] of WAY) { const v = d.matter[`${k} | ${w}`][s].median, i = el("i", `${pct(v)} ${label}`); i.style.setProperty("--w", v / .5); i.style.setProperty("--c", `var(${c})`); b.append(i); } g.append(b); }
    M.append(g);
  }
  $("#gaps").textContent = d.planted.gaps.map((g) => `${pct(g.found)} of the time for ${g.lost} frames`).join(", ").replace(/, ([^,]*)$/, " and $1");
  for (const f of d.flows.filter((f) => f.sure)) { const tr = el("tr"); for (const t of [f.method, `${f.sure} of ${f.episodes}`, `${f.p90} ms`, `${f.ms_per_frame.toFixed(1)} ms`]) tr.append(el("td", t)); $("#flows tbody").append(tr); }

  const rows = d.survey.flatMap((r) => r.cameras.map((c) => ({ ...c, id: r.id, fps: r.fps, copy: r.copy, simulated: r.simulated }))).sort((a, b) => (b.measured >= 5) - (a.measured >= 5) || Math.abs(b.median ?? 0) - Math.abs(a.median ?? 0)); let all = false;
  const table = () => {
    const q = $("#find").value.trim().toLowerCase(), hit = rows.filter((r) => `${r.id} ${r.camera} ${r.copy}`.toLowerCase().includes(q)), show = all || q ? hit : hit.slice(0, 14), body = $("#table tbody"); body.replaceChildren();
    for (const r of show) {
      const tr = el("tr"), a = el("a", r.id), first = el("td"), note = [r.camera, `${r.fps} fps`, r.copy ? `copy of ${r.copy}` : "", r.simulated ? "simulated" : "", r.groups.length > 1 ? `${r.groups.length} clocks: ${r.groups.map((g) => ms(g[0])).join(", ")}` : ""].filter(Boolean).join(", "); a.href = `https://huggingface.co/datasets/${r.id}`; first.append(a, el("small", note));
      const bar = el("td", undefined, "bar"), track = el("div", undefined, "track"); if (r.median !== null) { const i = el("i"), w = Math.min(50, Math.abs(r.median) / 250 * 50); i.style.width = `max(2px,${w}%)`; i.style.left = r.median < 0 ? `${50 - w}%` : "50%"; i.style.setProperty("--c", `var(${r.median < 0 ? "--video" : "--log"})`); track.append(i); } bar.append(track);
      tr.append(first, el("td", r.median === null ? "can’t tell" : ms(r.median)), bar, el("td", `${r.measured} of ${r.of}`)); body.append(tr);
    }
    $("#count").textContent = q ? `${hit.length} cameras match` : `${rows.length} cameras in ${d.survey.length} datasets, largest offset first`; $("#more").hidden = all || !!q;
  };
  $("#find").oninput = table; $("#more").onclick = () => { all = true; table(); }; table();
});
}
