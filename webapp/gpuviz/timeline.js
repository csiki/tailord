// Timeline: kernel Gantt (measured, and simulated when available), layer band, "unused capacity" strip and
// utilisation lanes (binned at build time), playhead; seek / zoom / pan.
import { fitCanvas, hexA, clamp, fmtT, pct, PIPE_COLOR } from "./util.js";

const LANES = [
  ["dram", "DRAM BW", PIPE_COLOR.dram, "of 1008 GB/s"],
  ["sm_active", "SMs busy", PIPE_COLOR.sm, "≥1 CTA resident"],
  ["warps", "warps", PIPE_COLOR.warps, "of 48/SM"],
  ["issue", "issue", PIPE_COLOR.issue, "warp-instr / SMSP-cycle"],
  ["fp", "FP32+FP16", PIPE_COLOR.fma, "FMA pipes"],
  ["alu", "INT", PIPE_COLOR.alu, "ALU pipe"],
  ["tensor", "tensor", PIPE_COLOR.tensor, "MMA pipe"],
  ["lsu", "LD/ST", PIPE_COLOR.lsu, "MIO/LSU"],
];

export class Timeline {
  constructor(cv) {
    this.cv = cv; this.showIdle = true; this.onSeek = null; this.drag = null; this.mx = -1; this.my = -1;
    cv.addEventListener("mousedown", (e) => {
      const x = this.px(e);
      this.drag = { pan: e.shiftKey, x0: x, v0: [...this.view] };
      if (!e.shiftKey) this.onSeek?.(this.t(x));
    });
    window.addEventListener("mousemove", (e) => {
      const r = cv.getBoundingClientRect(); this.mx = e.clientX - r.left; this.my = e.clientY - r.top;
      if (!this.drag) return;
      const x = this.px(e);
      if (this.drag.pan) {
        const dt = (x - this.drag.x0) / this.plotW * (this.drag.v0[1] - this.drag.v0[0]);
        this.view = [this.drag.v0[0] - dt, this.drag.v0[1] - dt]; this.clampView();
      } else this.onSeek?.(this.t(x));
    });
    window.addEventListener("mouseup", () => { this.drag = null; });
    cv.addEventListener("mouseleave", () => { this.mx = -1; });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      const x = this.px(e), tc = this.t(x);
      const f = Math.exp(e.deltaY * 0.0015);
      const [a, b] = this.view;
      this.view = [tc - (tc - a) * f, tc + (b - tc) * f]; this.clampView();
    }, { passive: false });
    cv.addEventListener("dblclick", () => { this.view = [0, this.tEnd]; });
  }
  px(e) { const r = this.cv.getBoundingClientRect(); return e.clientX - r.left; }
  t(x) { return this.view[0] + (x - this.x0) / this.plotW * (this.view[1] - this.view[0]); }
  X(t) { return this.x0 + (t - this.view[0]) / (this.view[1] - this.view[0]) * this.plotW; }
  clampView() {
    let [a, b] = this.view; const span = clamp(b - a, 200, this.tEnd * 1.02);
    a = clamp(a, -this.tEnd * 0.01, this.tEnd * 1.01 - span); this.view = [a, a + span];
  }
  setScenario(sc, mode) {
    this.sc = sc; this.mode = mode;
    this.tEnd = Math.max(sc.t_total, sc.sim ? sc.sim.tEnd : 0);
    this.view = [0, this.tEnd];
    this.tl = (mode === "simulated" && sc.sim?.timeline) ? sc.sim.timeline : sc.timeline;
    this.tl.fp = this.tl.fp || this.tl.fma.map((v, i) => v + this.tl.fp16[i]);
    if (sc.sim?.timeline) { const s = sc.sim.timeline; s.fp = s.fp || s.fma.map((v, i) => v + s.fp16[i]); }
    this.layerSpans = spans(sc.launches);
  }
  draw(tNow, j) {
    const { ctx, W, H } = fitCanvas(this.cv);
    ctx.clearRect(0, 0, W, H);
    if (!this.sc) return;
    const sc = this.sc;
    this.x0 = 92; this.plotW = W - this.x0 - 10;
    const colors = window.GPUVIZ.idx.family_colors;
    let y = 4;
    // ruler
    ctx.fillStyle = "#6b778d"; ctx.font = "9px JetBrains Mono, monospace";
    const [a, b] = this.view, span = b - a;
    const step = niceStep(span / 8);
    for (let t = Math.ceil(a / step) * step; t <= b; t += step) {
      const x = this.X(t);
      ctx.fillRect(x, y + 10, 1, 4);
      ctx.fillText(fmtT(t), x + 2, y + 9);
      ctx.fillStyle = "#1c2230"; ctx.fillRect(x, y + 14, 1, H - y - 14); ctx.fillStyle = "#6b778d";
    }
    y += 16;
    // kernels (measured)
    const rows = [["measured", sc.launches]];
    if (sc.sim) rows.push(["simulated", sc.sim.launches]);
    let hoverTxt = null;
    for (const [nm, ls] of rows) {
      const hh = 16;
      ctx.fillStyle = "#8f9bb3"; ctx.font = "10px Inter, sans-serif"; ctx.fillText(nm === "measured" ? "kernels" : "sim kernels", 6, y + 11);
      ctx.fillStyle = "#151a24"; ctx.fillRect(this.x0, y, this.plotW, hh);
      for (let i = 0; i < ls.length; i++) {
        const Lm = ls[i], L = sc.launches[i];
        if (Lm.t1 < a || Lm.t0 > b) continue;
        const x0 = this.X(Lm.t0), x1 = Math.max(x0 + 0.7, this.X(Lm.t1));
        ctx.fillStyle = hexA(colors[L.family] || "#888888", i === j ? 1 : 0.78);
        ctx.fillRect(x0, y + 1, x1 - x0, hh - 2);
        if (x1 - x0 > 46) {
          ctx.fillStyle = "#0b0e14"; ctx.font = "9px Inter, sans-serif";
          ctx.save(); ctx.beginPath(); ctx.rect(x0, y, x1 - x0, hh); ctx.clip();
          ctx.fillText(L.op, x0 + 3, y + 11); ctx.restore();
        }
        if (this.my >= y && this.my < y + hh && this.mx >= x0 && this.mx < x1) hoverTxt = `${L.op} · ${L.kernel} · ${fmtT(Lm.t1 - Lm.t0)}${nm === "simulated" ? ` (measured ${fmtT(L.dur)})` : ""}`;
      }
      y += hh + 2;
    }
    // layer band
    ctx.fillStyle = "#8f9bb3"; ctx.font = "10px Inter, sans-serif"; ctx.fillText("layer", 6, y + 9);
    for (const s of this.layerSpans) {
      if (s.t1 < a || s.t0 > b) continue;
      const x0 = this.X(s.t0), x1 = this.X(s.t1);
      ctx.fillStyle = s.k % 2 ? "#1f2737" : "#171d29"; ctx.fillRect(x0, y, x1 - x0, 11);
      if (x1 - x0 > 18) { ctx.fillStyle = "#8f9bb3"; ctx.font = "9px Inter, sans-serif"; ctx.fillText(s.label, x0 + 2, y + 9); }
    }
    y += 13;
    // unused capacity strip
    const tl = this.tl;
    const nb = tl.n, bn = tl.bin_ns;
    const agg = (key, x) => { // mean of bins under pixel x
      const t0 = this.t(x), t1 = this.t(x + 1);
      let i0 = Math.floor(t0 / bn), i1 = Math.max(i0 + 1, Math.ceil(t1 / bn));
      i0 = clamp(i0, 0, nb - 1); i1 = clamp(i1, 1, nb);
      let s = 0; const arr = tl[key]; for (let i = i0; i < i1; i++) s += arr[i]; return s / (i1 - i0);
    };
    if (this.showIdle) {
      ctx.fillStyle = "#8f9bb3"; ctx.font = "10px Inter, sans-serif"; ctx.fillText("unused", 6, y + 10);
      for (let x = this.x0; x < this.x0 + this.plotW; x++) {
        const t0 = this.t(x);
        if (t0 < 0 || t0 > this.tEnd) continue;
        const used = Math.max(agg("dram", x), agg("issue", x), agg("tensor", x));
        const h = clamp(1 - used, 0, 1);
        ctx.fillStyle = `rgba(255,${Math.round(90 + 80 * (1 - h))},90,${0.12 + 0.75 * h * h})`;
        ctx.fillRect(x, y, 1, 12);
      }
      y += 14;
    }
    // lanes
    const lh = Math.max(12, Math.min(22, (H - y - 4) / LANES.length - 2));
    for (const [key, label, col, sub] of LANES) {
      ctx.fillStyle = "#8f9bb3"; ctx.font = "10px Inter, sans-serif"; ctx.fillText(label, 6, y + lh * 0.7);
      ctx.fillStyle = "#121722"; ctx.fillRect(this.x0, y, this.plotW, lh);
      ctx.fillStyle = hexA(col, 0.85);
      ctx.beginPath(); ctx.moveTo(this.x0, y + lh);
      for (let x = this.x0; x < this.x0 + this.plotW; x++) {
        const t0 = this.t(x);
        const v = (t0 < 0 || t0 > this.tEnd) ? 0 : clamp(agg(key, x), 0, 1);
        ctx.lineTo(x, y + lh - v * (lh - 1));
      }
      ctx.lineTo(this.x0 + this.plotW, y + lh); ctx.closePath(); ctx.fill();
      if (key === "dram") { // measured max 951/1008
        const yy = y + lh - 0.944 * (lh - 1); ctx.fillStyle = "rgba(255,255,255,.25)"; ctx.fillRect(this.x0, yy, this.plotW, 1);
      }
      // current value
      const xn = this.X(tNow);
      if (xn >= this.x0 && xn <= this.x0 + this.plotW) {
        const v = agg(key, xn);
        ctx.fillStyle = "#e9eef7"; ctx.font = "9px JetBrains Mono, monospace"; ctx.textAlign = "right";
        ctx.fillText(pct(v), this.x0 - 4, y + lh * 0.7); ctx.textAlign = "left";
      }
      y += lh + 2;
    }
    // playhead
    const xn = this.X(tNow);
    ctx.fillStyle = "#ffffff"; ctx.fillRect(xn - 0.5, 18, 1.5, H - 18);
    ctx.beginPath(); ctx.moveTo(xn - 5, 18); ctx.lineTo(xn + 5, 18); ctx.lineTo(xn, 24); ctx.fill();
    if (hoverTxt) {
      ctx.font = "11px Inter, sans-serif"; const w = ctx.measureText(hoverTxt).width + 12;
      const x = clamp(this.mx + 10, 0, W - w);
      ctx.fillStyle = "rgba(10,13,19,.95)"; ctx.fillRect(x, this.my - 24, w, 18);
      ctx.fillStyle = "#fff"; ctx.fillText(hoverTxt, x + 6, this.my - 11);
    }
  }
}

function spans(ls) {
  const out = []; let cur = null;
  for (const L of ls) {
    const lay = L.part?.layer ?? -1, mtp = L.part?.mtp;
    const label = mtp ? `MTP${mtp}` : lay >= 0 ? `L${lay}` : (L.part?.part === "head" ? "head" : "·");
    if (cur && cur.label === label) { cur.t1 = L.t1; continue; }
    cur = { t0: L.t0, t1: L.t1, label, k: out.length };
    out.push(cur);
  }
  return out;
}
function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  for (const m of [1, 2, 5, 10]) if (m * p >= x) return m * p;
  return 10 * p;
}
