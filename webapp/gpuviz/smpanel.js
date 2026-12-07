// SM detail panel: opens when an SM is clicked (pinned). Shows, for the current instant, the four SM sub-partitions
// (SMSP) with their 12 warp slots each, the register file (64 K x 32 bit), shared memory / L1 (128 KB, up to 100 KB
// shared), the resident CTAs with their progress, the pipe and DRAM rates of this SM, and this SM's busy strip over
// the whole scenario.
import { fmtT, fmtB, pct, clamp, hexA, fitCanvas, PIPE_COLOR, PIPE_LABEL } from "./util.js";

const PIPES = ["fma", "fp16", "alu", "xu", "tensor", "lsu"];
const REGS = 65536, SMEM = 102400, WARPS = 48;

export class SmPanel {
  constructor(host) {
    this.host = host;
    this.box = document.createElement("div");
    this.box.className = "smpanel hidden";
    this.box.innerHTML = `
      <div class="sph"><b id="spTitle">SM</b><span class="spsub" id="spSub"></span><button id="spClose" title="close (Esc)">×</button></div>
      <div class="spsec">Warp schedulers · 4 SMSP × 12 warp slots <span class="hint">1 instr/clk each</span></div>
      <div class="smsps" id="spSmsp"></div>
      <div class="spsec">Register file · 256 KB (65 536 × 32 bit) <span class="hint" id="spRegTxt"></span></div>
      <div class="stack" id="spRegs"></div>
      <div class="spsec">L1 / shared memory · 128 KB <span class="hint" id="spSmemTxt"></span></div>
      <div class="stack" id="spSmem"></div>
      <div class="spsec">Pipes &amp; memory (this SM, now)</div>
      <div class="bars" id="spBars"></div>
      <div class="spsec">Resident CTAs <span class="hint" id="spCtaTxt"></span></div>
      <div class="ctalist" id="spCtas"></div>
      <div class="spsec">This SM over the scenario <span class="hint">colour = op family · white line = now</span></div>
      <canvas class="spstrip" id="spStrip"></canvas>
      <div class="spnote" id="spNote"></div>`;
    host.append(this.box);
    this.q = (id) => this.box.querySelector("#" + id);
    this.q("spClose").onclick = () => this.onClose?.();
    this.stripKey = "";
    this.sm = -1;
  }

  hide() { this.box.classList.add("hidden"); this.sm = -1; }

  update(sm, st, S, D, launches, colors, hw) {
    if (sm < 0) { this.hide(); return; }
    this.box.classList.remove("hidden");
    this.sm = sm;
    const s = hw.sm_layout[sm];
    this.q("spTitle").textContent = `SM ${sm}`;
    this.q("spSub").textContent = `GPC ${s.gpc} · TPC ${s.tpc}.${s.sm} · dispatch slot ${dispatchSlot(sm)} of 84`;
    // resident CTAs (window-averaged) in arrival order
    const res = st.slots[sm].slice().sort((a, b) => (D.cta.s[a[3]] - D.cta.s[b[3]]));
    // --- SMSP warp slots: warps of each CTA spread round-robin over the 4 sub-partitions
    const cells = [[], [], [], []];
    let w0 = 0;
    for (const [j, wpc, ov, k] of res) {
      const c = colors[launches[j].family] || "#888";
      for (let w = 0; w < wpc; w++) { cells[(w0 + w) % 4].push([c, ov, j]); }
      w0 += wpc;
    }
    const iss = st.issue[sm];
    const html = [];
    for (let q = 0; q < 4; q++) {
      const cs = cells[q];
      let g = "";
      for (let i = 0; i < 12; i++) {
        const x = cs[i];
        g += x ? `<i style="background:${hexA(x[0], clamp(0.3 + 0.7 * x[1], 0, 1))}"></i>` : `<i class="e"></i>`;
      }
      const nw = cs.reduce((a, x) => a + x[1], 0);
      html.push(`<div class="smsp"><div class="sl">SMSP ${q}</div><div class="wg">${g}</div>
        <div class="sv">${nw.toFixed(1)} warps</div>
        <div class="bar"><i style="width:${clamp(iss, 0, 1) * 100}%;background:${PIPE_COLOR.issue}"></i></div>
        <div class="sv">issue ${pct(iss)}</div></div>`);
    }
    this.q("spSmsp").innerHTML = html.join("");
    // --- register file and shared memory stacks
    const regSeg = [], smSeg = [];
    let regTot = 0, smTot = 0;
    for (const [j, wpc, ov] of res) {
      const L = launches[j];
      const c = colors[L.family] || "#888";
      const rw = Math.ceil(Math.max(L.regs, 1) * 32 / 256) * 256 * wpc * ov;   // allocation granularity: 256 regs/warp
      const sb = L.smem ? (Math.ceil(L.smem / 128) * 128 + 1024) * ov : 0;    // + 1 KB reserved per CTA
      regSeg.push([rw, c, `${L.op}: ${L.regs} regs × ${L.threads} thr`]);
      if (sb) smSeg.push([sb, c, `${L.op}: ${fmtB(L.smem)} + 1 KB reserved`]);
      regTot += rw; smTot += sb;
    }
    this.q("spRegs").innerHTML = stack(regSeg, REGS);
    this.q("spRegTxt").textContent = `${pct(regTot / REGS)} allocated`;
    this.q("spSmem").innerHTML = stack(smSeg, 131072, [[SMEM, "max shared carveout"]]);
    this.q("spSmemTxt").textContent = `${fmtB(smTot)} shared in use · rest = L1 data cache`;
    // --- pipes + memory of this SM
    const rows = [
      ...PIPES.map((p) => [PIPE_LABEL[p], st.pipes[p][sm], PIPE_COLOR[p], pct(st.pipes[p][sm])]),
      ["DRAM read", st.dram[sm] / 59.3, PIPE_COLOR.dram, `${st.dram[sm].toFixed(1)} GB/s`],
      ["warps", st.warps[sm] / WARPS, PIPE_COLOR.warps, `${st.warps[sm].toFixed(1)} / 48`],
    ];
    this.q("spBars").innerHTML = rows.map(([n, v, c, t]) =>
      `<div>${n}</div><div class="bar"><i style="width:${clamp(v, 0, 1) * 100}%;background:${c}"></i></div><div class="v">${t}</div>`).join("");
    // --- CTA list
    const now = S.t;
    this.q("spCtaTxt").textContent = res.length ? `${st.ctas[sm].toFixed(1)} resident (window average)` : "idle";
    this.q("spCtas").innerHTML = res.slice(0, 10).map(([j, wpc, ov, k]) => {
      const L = launches[j];
      const s0 = D.cta.s[k], e0 = D.cta.e[k];
      const p = clamp((now - s0) / Math.max(1, e0 - s0), 0, 1);
      const merged = L.ncta / Math.max(1, L.cta_n) > 1.001;
      return `<div class="cta"><span class="sw" style="background:${colors[L.family] || "#888"}"></span>
        <span class="cn">${L.op}</span><span class="ci">${merged ? "slot" : "CTA " + D.cta.id[k]}</span>
        <span class="cd">${fmtT(e0 - s0)}</span><div class="bar"><i style="width:${p * 100}%"></i></div></div>`;
    }).join("") + (res.length > 10 ? `<div class="hint">+ ${res.length - 10} more</div>` : "");
    this.strip(sm, S, D, launches, colors);
    const L = res.length ? launches[res[0][0]] : null;
    this.q("spNote").innerHTML = L ? note(L, st, sm) : "No CTA resident on this SM right now: all its units are idle.";
  }

  strip(sm, S, D, launches, colors) {
    const cv = this.q("spStrip");
    const { ctx, W, H } = fitCanvas(cv);
    const key = `${S.tag}|${S.sc.id}|${S.mode}|${sm}|${W}`;
    if (key !== this.stripKey) {
      this.stripKey = key;
      // per pixel column: dominant family + busy fraction
      const n = Math.max(10, Math.floor(W));
      const busy = new Float32Array(n), fam = new Array(n).fill(null), famw = new Float32Array(n);
      const C = D.cta, T = D.tEnd;
      for (let k = 0; k < C.n; k++) {
        if (C.sm[k] !== sm) continue;
        const a = C.s[k] / T * n, b = C.e[k] / T * n;
        const j = C.li[k];
        for (let x = Math.max(0, Math.floor(a)); x < Math.min(n, Math.ceil(b)); x++) {
          const ov = Math.min(b, x + 1) - Math.max(a, x);
          if (ov <= 0) continue;
          busy[x] = Math.min(1, busy[x] + ov);
          if (ov > famw[x]) { famw[x] = ov; fam[x] = launches[j].family; }
        }
      }
      this.stripData = { busy, fam, n };
    }
    const { busy, fam, n } = this.stripData;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#3a1d24"; ctx.fillRect(0, 0, W, H);   // idle = red-tinted
    for (let x = 0; x < n; x++) {
      if (!busy[x]) continue;
      ctx.fillStyle = colors[fam[x]] || "#888";
      const h = H * busy[x];
      ctx.fillRect(x, H - h, 1, h);
    }
    const xn = S.t / D.tEnd * W;
    ctx.fillStyle = "#fff"; ctx.fillRect(xn - 0.5, 0, 1.5, H);
    const tot = busy.reduce((a, b) => a + b, 0) / n;
    ctx.fillStyle = "#e9eef7"; ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText(`busy ${pct(tot)} of the scenario`, 4, 11);
  }
}

function stack(segs, cap, marks = []) {
  let x = 0;
  const parts = segs.map(([v, c, t]) => {
    const w = clamp(v / cap, 0, 1 - x) * 100;
    x += w / 100;
    return `<i style="width:${w}%;background:${c}" title="${t}"></i>`;
  });
  const mk = marks.map(([v, t]) => `<b style="left:${v / cap * 100}%" title="${t}"></b>`).join("");
  return parts.join("") + mk;
}

function dispatchSlot(sm) { return sm % 2 === 0 ? sm / 2 : 42 + (sm - 1) / 2; }

function note(L, st, sm) {
  const occ = L.ctas_per_sm * L.warps_per_cta / 48;
  const parts = [`<b>${L.kernel}</b>: up to ${L.ctas_per_sm} CTA/SM (${L.limiter}-limited, ${pct(occ)} warp occupancy).`];
  if (st.warps[sm] <= 4.5) parts.push("≤ 1 warp per scheduler: every dependent instruction waits its full latency (no other warp to switch to), so the SM is latency-bound even when pipes look idle.");
  if (st.dram[sm] > 50) parts.push(`Near the measured single-SM memory limit (≈ 59 GB/s).`);
  if ((st.pipes.tensor[sm] || 0) > 0.3) parts.push("Tensor cores are the busy unit here.");
  return parts.join(" ");
}
