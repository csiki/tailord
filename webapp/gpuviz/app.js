// GPU·viz — RTX 3090 Ti execution visualiser.
// Data: data/<tag>/index.json (+ <scenario>.json, <scenario>.cta.bin) built by scripts/gpuviz/build.py.
import { Die } from "./die.js";
import { Timeline } from "./timeline.js";
import { ModelMap } from "./modelmap.js";
import { SmPanel } from "./smpanel.js";
import { fmtT, fmtB, pct, clamp, el, PIPE_COLOR, PIPE_LABEL } from "./util.js";
export { PIPE_COLOR, PIPE_LABEL };

const PIPES = ["fma", "fp16", "alu", "xu", "tensor", "lsu"];
const S = {
  tag: null, idx: null, sc: null, mode: "measured", t: 0, playing: false, K: 1000, last: 0,
  pinSM: -1, hoverSM: -1, pinLaunch: -1, cache: {},
};
window.GPUVIZ = S;

// ------------------------------------------------------------------------------------------- data
async function loadIndex(tag) {
  const r = await fetch(`data/${tag}/index.json`);
  return r.json();
}
async function loadScenario(tag, id) {
  const key = `${tag}/${id}`;
  if (S.cache[key]) return S.cache[key];
  const sc = await (await fetch(`data/${tag}/${id}.json`)).json();
  sc.cta = parseCta(await (await fetch(`data/${tag}/${sc.cta_file}`)).arrayBuffer(), sc.n_cta);
  if (sc.sim && sc.sim.cta_file) {
    sc.sim.cta = parseCta(await (await fetch(`data/${tag}/${sc.sim.cta_file}`)).arrayBuffer(), sc.sim.n_cta);
  }
  prep(sc);
  S.cache[key] = sc;
  return sc;
}
function parseCta(buf, n) {
  const pad = (4 - (n % 4)) % 4;
  let o = 0;
  const sm = new Uint8Array(buf, o, n); o += n + pad;
  const s = new Float32Array(buf, o, n); o += 4 * n;
  const e = new Float32Array(buf, o, n); o += 4 * n;
  const li = new Uint32Array(buf, o, n); o += 4 * n;
  const id = new Uint32Array(buf, o, n);
  return { sm, s, e, li, id, n };
}
function prep(sc) {
  const f = sc.clock_mhz * 1e-3; // GHz: cycles per ns
  sc.cyc_per_ns_sm = 4 * f;      // SMSP-cycles available per ns per SM
  for (const L of sc.launches) {
    L.ws = L.ncta / Math.max(1, L.cta_n);
    L.bcta = (L.bytes || 0) / Math.max(1, L.ncta) * L.ws;
    L.pc = L.pipes_cta || {};
    L.ic = L.instr_cta || {};
    L.icsum = Object.values(L.ic).reduce((a, b) => a + b, 0);
    L.part = partOf(L, sc.kind);
  }
  // per-SM max CTA end per launch etc. not needed; build launch start index
  sc.order = sc.launches.map((L, i) => i);
  sc.tEnd = sc.t_total;
  if (sc.sim) {
    sc.sim.tEnd = Math.max(...sc.sim.launches.map((x) => x.t1));
  }
}

export function partOf(L, kind) {
  const op = L.op || "";
  let m = op.match(/^L(\d+)\.(\w+)(?:\.(\w+))?/);
  if (kind === "prefill") {
    if (!m) return { layer: -1, part: op.startsWith("lm_head") ? "head" : (op.startsWith("rmsnorm") ? "norm" : "head") };
    const sub = m[3] || m[2];
    let part = "mixer";
    if (m[2] === "ffn") part = L.family === "gemm" ? ((L.op_seq || 0) === 2 ? "down" : "gate_up") : "gate_up";
    if (/^(in_proj|q_proj|k_proj|v_proj)/.test(sub)) part = "in_proj";
    else if (/^(out_proj|o_proj)$/.test(sub)) part = "out_proj";
    else if (sub === "rmsnorm" && m[2] !== "mixer") part = "norm";
    else if (sub === "rmsnorm" && m[2] === "mixer") part = "mixer";
    else if (sub === "swiglu") part = "gate_up";
    return { layer: +m[1], part };
  }
  if (!m) {
    const mm = op.match(/^mtp(\d*)\.(\w+)/);
    if (mm) return { layer: -1, mtp: +(mm[1] || 1), part: mapDecodePart(mm[2]) };
    return { layer: -1, part: "head" };
  }
  return { layer: +m[1], part: mapDecodePart(m[2]) };
}
function mapDecodePart(p) {
  if (p === "gdn" || p === "attn") return "mixer";
  if (["moe_norm", "router", "topk", "moe_route", "moe_up", "moe_layer"].includes(p)) return "gate_up";
  if (["moe_down", "combine"].includes(p)) return "down";
  if (["in_proj", "out_proj", "gate_up", "down"].includes(p)) return p;
  if (p === "fc") return "in_proj";
  return "head";
}

// ------------------------------------------------------------------------------------------- engine
function data() {
  const sc = S.sc;
  if (S.mode === "simulated" && sc.sim) return { launches: sc.sim.launches, cta: sc.sim.cta, tEnd: sc.sim.tEnd, sim: true };
  return { launches: sc.launches, cta: sc.cta, tEnd: sc.tEnd, sim: false };
}
function launchAt(t) {
  const { launches } = data();
  let lo = 0, hi = launches.length - 1, best = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (launches[m].t0 <= t) { best = m; lo = m + 1; } else hi = m - 1; }
  return best;
}
// per-SM state averaged over [t - w/2, t + w/2]
export function smState(t, w) {
  const sc = S.sc, D = data();
  const n = 84;
  const st = {
    ctas: new Float32Array(n), warps: new Float32Array(n), dram: new Float32Array(n), issue: new Float32Array(n),
    pipes: Object.fromEntries(PIPES.map((p) => [p, new Float32Array(n)])), dom: new Int32Array(n).fill(-1),
    domw: new Float32Array(n), regs: new Float32Array(n), smem: new Float32Array(n), slots: [],
    active: [], gdram: 0, gissue: 0,
  };
  for (let i = 0; i < n; i++) st.slots.push([]);
  const a = t - w / 2, b = t + w / 2;
  const L0 = launchAt(b);
  const cyc = sc.cyc_per_ns_sm;
  const ls = sc.launches;
  for (let j = L0; j >= 0; j--) {
    const Lm = D.launches[j];
    if (Lm.t1 < a - 2e6) break;               // launches are serialized; look back a bit for long ones
    if (Lm.t1 < a) continue;
    const L = ls[j];
    st.active.push(j);
    const off = Lm.cta_off ?? L.cta_off, cnt = Lm.cta_n ?? L.cta_n;
    const C = D.cta;
    const ws = L.ncta / Math.max(1, cnt);
    const bcta = (L.bytes || 0) / Math.max(1, L.ncta) * ws;
    for (let k = off; k < off + cnt; k++) {
      const s = C.s[k], e = C.e[k];
      if (e <= a || s >= b) continue;
      const ov = (Math.min(e, b) - Math.max(s, a)) / w;
      const d = Math.max(e - s, 1);
      const sm = C.sm[k];
      const rs = ws > 1.001 ? 1 : ws;   // merged segments: one resident CTA per slot, ws CTAs of work
      st.ctas[sm] += ov * rs;
      st.warps[sm] += ov * L.warps_per_cta * rs;
      st.regs[sm] += ov * rs * L.regs * L.threads;
      st.smem[sm] += ov * rs * L.smem;
      st.dram[sm] += ov * bcta / d;                       // GB/s (bytes per ns)
      for (const p of PIPES) { const c = L.pc[p]; if (c) st.pipes[p][sm] += ov * c * ws / d / cyc; }
      if (L.icsum) st.issue[sm] += ov * L.icsum * ws / d / cyc;
      if (ov > st.domw[sm]) { st.domw[sm] = ov; st.dom[sm] = j; }
      if (st.slots[sm].length < 16) st.slots[sm].push([j, L.warps_per_cta, ov, k]);
    }
  }
  for (let i = 0; i < n; i++) { st.gdram += st.dram[i]; st.gissue += st.issue[i] / n; }
  // bytes are spread uniformly over each CTA's lifetime; short windows can exceed the measured 951.5 GB/s max.
  // Physically impossible -> cap (the excess is the uniform-spreading error, typically <= 3-5 %).
  if (st.gdram > 951.5) { const f = 951.5 / st.gdram; for (let i = 0; i < n; i++) st.dram[i] *= f; st.capped = st.gdram; st.gdram = 951.5; }
  return st;
}

// ------------------------------------------------------------------------------------------- UI
let die, tl, mm, smp;
const $ = (id) => document.getElementById(id);

async function init() {
  const tags = await (await fetch("data/datasets.json").catch(() => null))?.json?.().catch(() => null) || ["4b_int8"];
  const sel = $("dataset");
  for (const t of tags) sel.append(el("option", { value: t }, t));
  sel.onchange = () => openDataset(sel.value);
  die = new Die($("die"), $("tooltip"));
  tl = new Timeline($("timeline"));
  mm = new ModelMap($("modelmap"));
  die.onHover = (sm) => { S.hoverSM = sm; };
  die.onClick = (sm) => { S.pinSM = S.pinSM === sm ? -1 : sm; };
  smp = new SmPanel($("dieWrap"));
  smp.onClose = () => { S.pinSM = -1; };
  tl.onSeek = (t) => { S.t = t; };
  mm.onSeek = (i) => { S.t = data().launches[i].t0 + 1; };
  $("btnPlay").onclick = () => setPlaying(!S.playing);
  $("btnStart").onclick = () => { S.t = 0; };
  $("btnNext").onclick = () => stepKernel(1);
  $("btnPrev").onclick = () => stepKernel(-1);
  $("speed").oninput = (e) => setSpeed(+e.target.value);
  $("showIdle").onchange = (e) => { tl.showIdle = e.target.checked; };
  for (const b of document.querySelectorAll("#modes button")) {
    b.onclick = () => {
      if (b.dataset.mode === "simulated" && !S.sc.sim) { flash("no simulation in this bundle yet"); return; }
      S.mode = b.dataset.mode;
      for (const x of document.querySelectorAll("#modes button")) x.classList.toggle("on", x === b);
      tl.setScenario(S.sc, S.mode);
    };
  }
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { setPlaying(!S.playing); e.preventDefault(); }
    if (e.code === "ArrowRight") stepKernel(1);
    if (e.code === "ArrowLeft") stepKernel(-1);
    if (e.code === "Home") S.t = 0;
    if (e.key === "i") toggleInsights();
    if (e.key === "Escape") S.pinSM = -1;
  });
  const ib = el("button", { id: "btnIns", title: "unused capacity & opportunities (i)" }, "Insights");
  ib.onclick = toggleInsights;
  $("modes").after(ib);
  setSpeed(3);
  const q = new URLSearchParams(location.search);
  await openDataset(q.get("ds") || tags[0]);
  if (q.get("sc")) await openScenario(q.get("sc"));
  if (q.get("t")) S.t = +q.get("t");
  if (q.get("pin")) S.pinSM = +q.get("pin");
  if (q.get("mode")) document.querySelector(`#modes button[data-mode=${q.get("mode")}]`)?.click();
  if (q.get("ins")) toggleInsights();
  requestAnimationFrame(frame);
}

async function openDataset(tag) {
  S.tag = tag;
  $("dataset").value = tag;
  S.idx = await loadIndex(tag);
  die.setHW(S.idx.hw, S.idx.family_colors);
  const tabs = $("scenarios");
  tabs.innerHTML = "";
  for (const s of S.idx.scenarios) {
    const b = el("button", { "data-id": s.id }, s.label.split("·")[1]?.trim() || s.label);
    b.title = s.label;
    b.onclick = () => openScenario(s.id);
    tabs.append(b);
  }
  legend();
  await openScenario(S.idx.scenarios[0].id);
}

async function openScenario(id) {
  setPlaying(false);
  $("foot").textContent = "loading …";
  const sc = await loadScenario(S.tag, id);
  S.sc = sc;
  if (!sc.sim && S.mode === "simulated") S.mode = "measured";
  for (const b of document.querySelectorAll("#scenarios button")) b.classList.toggle("on", b.dataset.id === id);
  for (const x of document.querySelectorAll("#modes button")) {
    x.classList.toggle("on", x.dataset.mode === S.mode);
    if (x.dataset.mode === "simulated") x.disabled = !sc.sim;
  }
  S.t = 0;
  tl.setScenario(sc, S.mode);
  mm.setScenario(sc, S.idx.model, S.idx.family_colors);
  if (sc.kind === "prefill") setSpeed(Math.log10(30)); else setSpeed(3);
  $("modelHint").textContent = `${S.idx.model.name} · ${sc.label}`;
  footer();
  buildInsights();
}

function footer() {
  const sc = S.sc;
  const ov = (sc.probe_overhead * 100).toFixed(2);
  const ms = sc.step_ms_clean.toFixed(3);
  let tps = "";
  if (sc.kind === "decode") tps = ` · ${(sc.tokens_per_cycle / sc.step_ms_clean * 1e3).toFixed(0)} tok/s (${sc.tokens_per_cycle.toFixed(2)} tok/cycle)`;
  else tps = ` · ${(sc.tokens / sc.step_ms_clean * 1e3).toFixed(0)} tok/s prefill`;
  const sim = sc.sim ? ` · simulation: ${sc.sim.err_txt}` : "";
  $("foot").textContent = `${S.idx.model.name} · ${sc.label} · ${ms} ms (median clean run)${tps} · ${sc.n_launches} kernels · ` +
    `${sc.n_cta.toLocaleString()} CTA records · per-CTA probe overhead ${ov}% · SM clock ${sc.clock_mhz} MHz${sim}`;
}

function legend() {
  const lg = $("legend");
  lg.innerHTML = "";
  const fams = ["dense_proj", "moe", "attn", "gdn", "lm_head", "draft", "gemm", "norm", "elementwise", "conv", "copy", "misc"];
  for (const f of fams) {
    const c = S.idx.family_colors[f];
    if (!c) continue;
    lg.append(el("span", {}, el("i", { style: `background:${c}` }), f.replace("_", " ")));
  }
}

function setSpeed(v) {
  S.K = Math.pow(10, v);
  $("speed").value = v;
  $("speedLbl").textContent = S.K >= 1e6 ? (S.K / 1e6).toFixed(1) + "M×" : S.K >= 1e3 ? (S.K / 1e3).toFixed(S.K < 1e4 ? 1 : 0) + "k×" : S.K.toFixed(0) + "×";
}
function setPlaying(p) {
  S.playing = p;
  $("btnPlay").textContent = p ? "⏸" : "▶";
  S.last = performance.now();
}
function stepKernel(d) {
  const { launches } = data();
  let j = launchAt(S.t);
  j = clamp(j + d, 0, launches.length - 1);
  S.t = launches[j].t0 + 1;
  S.pinLaunch = -1;
}
function flash(msg) { $("foot").textContent = msg; setTimeout(footer, 2500); }

// ------------------------------------------------------------------------------------------- frame
function frame(now) {
  requestAnimationFrame(frame);
  if (!S.sc) return;
  const D = data();
  if (S.playing) {
    const dt = Math.min(100, now - S.last);
    S.t += dt * 1e6 / S.K;       // wall ms -> GPU ns
    if (S.t > D.tEnd) S.t = 0;
  }
  S.last = now;
  // averaging window: what passes during one frame (at least 200 ns, at most 1/50 of the view)
  const j = launchAt(S.t);
  const curDur = j >= 0 ? D.launches[j].t1 - D.launches[j].t0 : 1000;
  // averaging window: what passes during one frame, but never more than a third of the running kernel
  const win = clamp(Math.min(16.7e6 / S.K, curDur / 3), 150, Math.max(2000, D.tEnd / 200));
  const st = smState(S.t, win);
  st.win = win;
  const L = j >= 0 ? S.sc.launches[j] : null;
  const Lm = j >= 0 ? D.launches[j] : null;
  const inK = Lm && S.t <= Lm.t1;
  die.draw(st, S, S.sc, inK ? L : null, now);
  smp.update(S.pinSM, st, S, D, S.sc.launches, S.idx.family_colors, S.idx.hw);
  if (S.pinSM >= 0) {  // keep the panel on the side away from the pinned SM
    const r = die.rects.find((q) => q.sm === S.pinSM);
    const right = !r || r.x < die.cv.clientWidth * 0.55;
    smp.box.style.right = right ? "10px" : "auto";
    smp.box.style.left = right ? "auto" : "10px";
  }
  tl.draw(S.t, j);
  mm.draw(S.t, j, D);
  updateNow(L, Lm, inK, st);
  $("clock").textContent = `t = ${fmtT(S.t)} / ${fmtT(D.tEnd)}${D.sim ? "  (sim)" : ""}`;
}

// ------------------------------------------------------------------------------------------- now panel
let lastNowKey = "", lastCodeKey = "";
function updateNow(L, Lm, inK, st) {
  const box = $("now");
  if (!L) { box.innerHTML = "<div class='kname'>—</div>"; return; }
  const sc = S.sc;
  const busy = Array.from(st.ctas).filter((x) => x > 0.05).length;
  const fam = S.idx.family_colors[L.family] || "#888";
  const prog = inK ? clamp((S.t - Lm.t0) / Math.max(1, Lm.t1 - Lm.t0), 0, 1) : 1;
  const dramNow = st.gdram; // GB/s
  const u = L.util || {};
  const pipesNow = {};
  for (const p of PIPES) pipesNow[p] = st.pipes[p].reduce((a, b) => a + b, 0) / 84;
  const issueNow = st.issue.reduce((a, b) => a + b, 0) / 84;
  const warpsNow = st.warps.reduce((a, b) => a + b, 0) / (84 * 48);
  const key = `${L.i}|${S.mode}`;
  if (key !== lastNowKey) {
    lastNowKey = key;
    const ach = (L.bytes || 0) / Math.max(1, (Lm.t1 - Lm.t0));
    const simTxt = Lm !== L ? ` · predicted ${fmtT(Lm.t1 - Lm.t0)} vs measured ${fmtT(L.dur)} (${(((Lm.t1 - Lm.t0) / L.dur - 1) * 100).toFixed(1)}%)` : "";
    box.innerHTML = `
      <div class="opname"><span class="sw" style="background:${fam}"></span>${L.op || "?"}
        <span style="font-weight:400;color:var(--dim);font-size:12px"> · ${describe(L)}</span></div>
      <div class="kname">${L.kernel}${L.traced ? "" : "  <span class='chip warn'>not traceable: placement synthesized</span>"}</div>
      <div class="kv">
        <div><span>duration</span><b>${fmtT(L.dur)}</b></div>
        <div><span>grid × block</span><b>${L.ncta.toLocaleString()} × ${L.threads}</b></div>
        <div><span>CTAs/SM (limit)</span><b>${L.ctas_per_sm} (${L.limiter})</b></div>
        <div><span>waves</span><b>${L.waves.toFixed(2)}</b></div>
        <div><span>regs · smem</span><b>${L.regs} · ${fmtB(L.smem)}</b></div>
        <div><span>DRAM bytes</span><b>${fmtB(L.bytes || 0)}</b></div>
        <div><span>achieved BW</span><b>${ach.toFixed(0)} GB/s</b></div>
        <div><span>% of 951 GB/s</span><b>${pct(ach / 951.5)}</b></div>
      </div>
      <div class="bars" id="nowbars"></div>
      <div class="chips" id="unused"></div>
      <div class="verdict" id="verdict"></div>
      <div class="kname" style="margin-top:6px">${L.bytes_src || ""}${L.pipes_src ? " · pipes: " + L.pipes_src : ""}${simTxt}</div>
      <div class="prog"><i id="nowprog"></i></div>`;
    $("verdict").innerHTML = verdict(L);
    codePanel(L);
  }
  // live bars (window-averaged, whole GPU)
  const rows = [
    ["DRAM", dramNow / 1008, PIPE_COLOR.dram, `${dramNow.toFixed(0)}`],
    ["SMs busy", busy / 84, PIPE_COLOR.sm, `${busy}`],
    ["warps", warpsNow, PIPE_COLOR.warps, pct(warpsNow)],
    ["issue", issueNow, PIPE_COLOR.issue, pct(issueNow)],
    ...PIPES.map((p) => [PIPE_LABEL[p], pipesNow[p], PIPE_COLOR[p], pct(pipesNow[p])]),
  ];
  const bars = $("nowbars");
  if (bars) {
    bars.innerHTML = rows.map(([n, v, c, t]) =>
      `<div>${n}</div><div class="bar"><i style="width:${clamp(v, 0, 1) * 100}%;background:${c}"></i></div><div class="v">${t}</div>`).join("");
    const un = [];
    if (dramNow / 1008 < 0.5) un.push(`DRAM ${pct(1 - dramNow / 1008)} free`);
    if (busy < 80) un.push(`${84 - busy} SMs idle`);
    if (pipesNow.tensor < 0.02) un.push("tensor cores idle");
    if (pipesNow.fma + pipesNow.fp16 < 0.15) un.push(`FP pipes ${pct(1 - pipesNow.fma - pipesNow.fp16)} free`);
    if (issueNow < 0.3) un.push(`issue ${pct(1 - issueNow)} free`);
    $("unused").innerHTML = un.map((x) => `<span class="chip warn">${x}</span>`).join("") || `<span class="chip ok">no large idle unit</span>`;
    $("nowprog").style.width = (prog * 100).toFixed(1) + "%";
  }
}

export function describe(L) {
  const p = L.part || {};
  if (S.sc.kind === "decode") {
    const k = { in_proj: "input projection (+ fused RMSNorm)", mixer: L.op.endsWith("attn") ? "attention over KV cache" : "Gated DeltaNet state update",
      out_proj: "output projection (+ residual)", gate_up: /moe|router|topk/.test(L.op) ? "MoE routing / expert gate-up (only the selected experts)" : "MLP gate/up (+ RMSNorm, SwiGLU)",
      down: /moe|combine/.test(L.op) ? "MoE expert down / combine (+ residual)" : "MLP down (+ residual)", head: "" }[p.part] || "";
    return (p.mtp ? `MTP draft ${p.mtp} · ` : (p.layer >= 0 ? `layer ${p.layer} · ` : "")) + (k || L.kind);
  }
  return `${p.layer >= 0 ? "layer " + p.layer + " · " : ""}${L.family}`;
}

function verdict(L) {
  const u = L.util || {};
  const d = u.dram || 0, is = u.issue || 0, tn = Math.max(u.tensor || 0, u.tensor_flops || 0);
  const busySlots = Math.min(1, L.waves);
  if (d >= 0.8) return `<b>Memory-bound</b> at ${pct(d)} of 1008 GB/s peak (${pct(d * 1008 / 951.5)} of the measured 951). Only fewer bytes help: lower precision, fusing, skipping.`;
  if (tn >= 0.6) return `<b>Tensor-core bound</b> (${pct(tn)} of the dense MMA peak). Faster only with lower-precision MMA (fp16-acc / int8) or less work.`;
  if (is >= 0.6) return `<b>Issue-bound</b>: ${pct(is)} of SMSP issue slots used. Fewer instructions per byte (cheaper dequant, wider loads) would help.`;
  if (!L.traced && !L.flops) return `<b>${d >= 0.5 ? "Memory-streaming" : "Low-bandwidth"} closed-source kernel</b>: DRAM ${pct(d)} (${/^exact/.test(L.bytes_src || "") ? "exact bytes from the logged aten shapes" : "bytes estimated from the grid"}); instruction mix unknown (not traceable). ${d < 0.5 ? "Neither memory nor (likely) compute saturated: a fusion candidate (PyTorch glue)." : ""}`;
  if (L.waves < 0.6) return `<b>Parallelism-starved</b>: ${L.ncta} CTAs for ${84 * L.ctas_per_sm} slots (${L.waves.toFixed(2)} waves). Most SMs sit idle; split the work further or co-schedule another op.`;
  return `<b>Latency-bound</b>: DRAM ${pct(d)}, issue ${pct(is)}, tensor ${pct(tn)}: nothing is saturated. The time goes to ramp-up/tail, dependent loads and launch gaps; overlap with neighbouring ops (fusion / megakernel).`;
}

// ------------------------------------------------------------------------------------------- code panel
function codePanel(L) {
  const box = $("code");
  const key = `${L.kernel}|${L.kid}|${L.i}`;
  if (key === lastCodeKey) return;
  lastCodeKey = key;
  if (!L.lines || !L.lines.length) {
    box.innerHTML = `<div class="empty">${L.traced === false ? "<b>Closed-source or non-Triton kernel</b> (cuBLAS / PyTorch aten). No SASS line map; " +
      "bytes and FLOPs are derived from the op's tensor shapes, placement is synthesized from grid and occupancy." : "no line info"}<br><br>` +
      `op stack: <code>${L.op}</code><br>kernel: <code>${L.kernel}</code></div>`;
    $("codeHint").textContent = "";
    return;
  }
  const byFile = {};
  for (const [f, ln, share, mix] of L.lines) { (byFile[f] = byFile[f] || []).push([ln, share, mix]); }
  const files = Object.entries(byFile).sort((a, b) => b[1].reduce((s, x) => s + x[1], 0) - a[1].reduce((s, x) => s + x[1], 0));
  const srcs = S.idx.sources;
  const loopLines = new Set((L.loops || []).filter((l) => l.trips > 1.01).map((l) => l.first_line));
  let html = "";
  const maxShare = Math.max(...L.lines.map((x) => x[2]));
  for (const [f, lines] of files.slice(0, 3)) {
    const rel = Object.keys(srcs).find((k) => srcs[k].path === f) || f;
    const src = srcs[rel]?.lines || {};
    const set = new Map(lines.map((x) => [x[0], x]));
    const nums = lines.map((x) => x[0]);
    const lo = Math.min(...nums) - 2, hi = Math.max(...nums) + 2;
    const fname = rel.split("/").pop();
    html += `<div class="fn">${fname}:${lo + 2}–${hi - 2} · ${(lines.reduce((s, x) => s + x[1], 0) * 100).toFixed(1)}% of dynamic instructions</div>`;
    let gap = false;
    for (let ln = lo; ln <= hi; ln++) {
      const t = src[ln];
      if (t === undefined) continue;
      const x = set.get(ln);
      if (!x && !set.has(ln - 1) && !set.has(ln + 1) && !set.has(ln - 2) && !set.has(ln + 2)) {
        if (!gap) { html += `<div class="ln"><span class="no">⋯</span><span></span><span></span></div>`; gap = true; }
        continue;
      }
      gap = false;
      let heat = "";
      if (x) {
        const w = Math.max(2, 70 * x[1] / maxShare);
        heat = `<span class="heat" style="width:${w}px" title="${(x[1] * 100).toFixed(2)}% of instructions">` +
          Object.entries(x[2]).map(([p, v]) => `<i style="width:${v * 100}%;background:${PIPE_COLOR[p] || "#777"}"></i>`).join("") + "</span>";
      }
      const cls = (x && x[1] > maxShare * 0.25 ? " hot" : "") + (loopLines.has(ln) ? " loop" : "");
      html += `<div class="ln${cls}"><span class="no">${ln}</span>${heat || "<span></span>"}<span class="src">${esc(t)}</span></div>`;
    }
  }
  box.innerHTML = html;
  const hot = box.querySelector(".ln.hot");
  if (hot) box.scrollTop = Math.max(0, hot.getBoundingClientRect().top - box.getBoundingClientRect().top - 70);
  const trips = Object.values(L.trips || {}).filter((x) => x > 1.01);
  $("codeHint").textContent = `${L.kernel} · ${L.sass_regs ?? L.regs} regs · main loop × ${trips.length ? trips.map((x) => x.toFixed(0)).join(", ") : "1"} per CTA · bar = share of executed warp-instructions, colours = pipes`;
}
function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;"); }

// ------------------------------------------------------------------------------------------- insights
function buildInsights() {
  let m = document.getElementById("insightModal");
  if (!m) {
    m = el("div", { id: "insightModal" });
    document.body.append(m);
    m.onclick = (e) => { if (e.target === m) toggleInsights(); };
  }
  const sc = S.sc;
  const fam = {};
  for (const L of sc.launches) {
    const f = fam[L.family] = fam[L.family] || { t: 0, n: 0, b: 0, iss: 0, tens: 0, slots: 0, waves: 0, fp: 0, roof: 0 };
    f.t += L.dur; f.n++; f.b += L.bytes || 0;
    f.roof += Math.max((L.bytes || 0) / 951.5, (L.flops || 0) / (2 * 512 * 2 * sc.clock_mhz * 1e-3 * 84) * 2);
    const u = L.util || {};
    f.iss += (u.issue || 0) * L.dur; f.tens += Math.max(u.tensor || 0, u.tensor_flops || 0) * L.dur;
    f.fp += ((u.fma || 0) + (u.fp16 || 0)) * L.dur;
    f.waves += Math.min(1, L.waves) * L.dur;
  }
  const tot = sc.t_total;
  const idle = sc.summary.gpu_idle_ns;
  const rows = Object.entries(fam).sort((a, b) => (b[1].t - b[1].roof) - (a[1].t - a[1].roof)).map(([k, f]) => {
    const dram = f.b / f.t / 1008, iss = f.iss / f.t, tens = f.tens / f.t, fill = f.waves / f.t, fp = f.fp / f.t;
    return { k, f, dram, iss, tens, fill, fp, tip: tipFor(k, dram, iss, tens, fill, f.t / tot) };
  });
  const c = S.idx.family_colors;
  const mean = sc.summary.mean;
  m.innerHTML = `<div class="ptitle">Unused capacity &amp; opportunities · ${sc.label}
      <span class="hint">time-weighted per op family; DRAM % of 1008 GB/s, issue/FP/tensor % of SMSP capacity; press i to close</span></div>
    <div class="body">
      <p>Whole scenario: DRAM ${pct(mean.dram)} · SMs busy ${pct(mean.sm_active)} · warps resident ${pct(mean.warps)} · issue ${pct(mean.issue)} ·
         FP32 ${pct(mean.fma)} · FP16 ${pct(mean.fp16)} · INT ${pct(mean.alu)} · tensor ${pct(mean.tensor)} · LD/ST ${pct(mean.lsu)}.
         GPU completely idle (no kernel) for ${fmtT(idle)} = ${pct(idle / tot)} of the time.</p>
      <p>Roofline of the whole scenario (bytes / 951.5 GB/s measured peak, FLOPs / dense MMA peak, per kernel):
         <b>${fmtT(rows.reduce((s, r) => s + r.f.roof, 0))}</b> vs measured <b>${fmtT(tot)}</b> →
         <b>${fmtT(tot - rows.reduce((s, r) => s + r.f.roof, 0))}</b> (${pct(1 - rows.reduce((s, r) => s + r.f.roof, 0) / tot)}) is recoverable by better
         kernels/scheduling without changing the model; the rest needs fewer bytes or FLOPs. Rows are ranked by time above roofline.</p>
      <table class="ins"><tr><th>family</th><th>kernels</th><th>time</th><th>share</th><th>DRAM</th><th>issue</th><th>FP</th><th>tensor</th><th>SM fill</th><th>roofline</th><th>above roofline</th><th>what is unused → opportunity</th></tr>
      ${rows.map((r) => `<tr><td><span class="sw" style="background:${c[r.k] || "#888"}"></span>${r.k}</td><td>${r.f.n}</td><td class="pct">${fmtT(r.f.t)}</td>
        <td class="pct">${pct(r.f.t / tot)}</td><td class="pct">${pct(r.dram)}</td><td class="pct">${pct(r.iss)}</td><td class="pct">${pct(r.fp)}</td><td class="pct">${pct(r.tens)}</td>
        <td class="pct">${pct(r.fill)}</td><td class="pct">${fmtT(r.f.roof)}</td><td class="pct"><b>${fmtT(r.f.t - r.f.roof)}</b></td><td class="l">${r.tip}</td></tr>`).join("")}
      </table></div>`;
}
function tipFor(k, dram, iss, tens, fill, share) {
  const out = [];
  if (dram > 0.8) out.push("at the DRAM roofline: only fewer bytes help (precision, fusion, pruned head)");
  else if (dram > 0.4) out.push(`DRAM ${pct(1 - dram)} unused: latency/ramp-bound; overlap with the next op`);
  else if (tens > 0.5) out.push(`tensor-bound (${pct(tens)}); DRAM ${pct(1 - dram)} idle → overlap memory-bound work`);
  else out.push(`DRAM ${pct(1 - dram)} idle and compute low: launch/latency overhead or host gaps`);
  if (fill < 0.6) out.push(`only ${pct(fill)} of CTA slots filled → more CTAs / split-K / co-schedule`);
  if (tens < 0.02 && dram > 0.5) out.push("tensor cores idle: verify more tokens per weight pass (MTP / batching) is nearly free");
  if (iss < 0.3 && dram < 0.5) out.push("issue slots free: room for fused epilogues / dequant");
  return out.join("; ") + ` <span style="color:var(--dim)">(${pct(share)} of time)</span>`;
}
function toggleInsights() { document.getElementById("insightModal")?.classList.toggle("show"); }

init();
