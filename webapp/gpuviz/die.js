// GA102 floorplan renderer: 7 GPCs x 6 TPCs x 2 SMs, L2 (12 x 512 KB) + crossbar, 12 x 32-bit memory controllers,
// 12 GDDR6X chips, GigaThread engine / PCIe block. Everything is driven by smState() of the current instant.
import { fitCanvas, hexA, clamp, fmtB, pct, PIPE_COLOR, PIPE_LABEL } from "./util.js";

const PIPES = ["fma", "fp16", "alu", "xu", "tensor", "lsu"];
const SHORT = { fma: "F32", fp16: "F16", alu: "INT", xu: "SFU", tensor: "TC", lsu: "LSU" };

export class Die {
  constructor(cv, tip) {
    this.cv = cv; this.tip = tip; this.rects = []; this.onHover = null; this.onClick = null;
    this.mouse = null;
    cv.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(); this.mouse = [e.clientX - r.left, e.clientY - r.top]; });
    cv.addEventListener("mouseleave", () => { this.mouse = null; this.tip.classList.add("hidden"); this.onHover?.(-1); });
    cv.addEventListener("click", () => { const s = this.hit(); if (s >= 0) this.onClick?.(s); });
    this.phase = new Float32Array(64).map(() => Math.random());
  }
  setHW(hw, colors) {
    this.hw = hw; this.colors = colors;
    this.bySm = hw.sm_layout;
    this.gpcSms = Array.from({ length: hw.gpcs }, () => []);
    for (const s of hw.sm_layout) this.gpcSms[s.gpc].push(s);
    for (const g of this.gpcSms) g.sort((a, b) => a.tpc - b.tpc || a.sm - b.sm);
  }
  hit() {
    if (!this.mouse) return -1;
    const [x, y] = this.mouse;
    for (const r of this.rects) if (x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h) return r.sm;
    return -1;
  }
  layout(W, H) {
    const chipW = clamp(W * 0.045, 34, 62), gap = 8;
    const die = { x: chipW + gap * 2, y: 4, w: W - 2 * (chipW + gap * 2), h: H - 8 };
    const mcW = 16;
    const core = { x: die.x + mcW + 8, y: die.y + 18, w: die.w - 2 * (mcW + 8), h: die.h - 22 };
    const l2H = clamp(core.h * 0.15, 46, 86);
    const rowH = (core.h - l2H - 12) / 2;
    const top = { x: core.x, y: core.y, w: core.w, h: rowH };
    const l2 = { x: core.x, y: core.y + rowH + 6, w: core.w, h: l2H };
    const bot = { x: core.x, y: l2.y + l2H + 6, w: core.w, h: rowH };
    const gw = (core.w - 3 * 8) / 4;
    const gpcs = [];
    for (let i = 0; i < 4; i++) gpcs.push({ x: top.x + i * (gw + 8), y: top.y, w: gw, h: top.h });
    for (let i = 0; i < 3; i++) gpcs.push({ x: bot.x + i * (gw + 8), y: bot.y, w: gw, h: bot.h });
    const sys = { x: bot.x + 3 * (gw + 8), y: bot.y, w: gw, h: bot.h };
    const mcs = [], chips = [];
    const mch = (die.h - 40) / 6;
    for (let i = 0; i < 6; i++) {
      mcs.push({ x: die.x + 4, y: die.y + 20 + i * mch, w: mcW, h: mch - 6, side: 0 });
      chips.push({ x: gap, y: die.y + 20 + i * mch, w: chipW, h: mch - 6, side: 0 });
    }
    for (let i = 0; i < 6; i++) {
      mcs.push({ x: die.x + die.w - mcW - 4, y: die.y + 20 + i * mch, w: mcW, h: mch - 6, side: 1 });
      chips.push({ x: W - gap - chipW, y: die.y + 20 + i * mch, w: chipW, h: mch - 6, side: 1 });
    }
    return { die, core, l2, gpcs, sys, mcs, chips };
  }

  draw(st, S, sc, L, now) {
    const { ctx, W, H } = fitCanvas(this.cv);
    this.ctx = ctx;
    ctx.clearRect(0, 0, W, H);
    if (!this.hw) return;
    const Lo = this.layout(W, H);
    this.Lo = Lo;
    const launches = sc.launches;
    const colors = this.colors;
    // die outline
    ctx.fillStyle = "#11151d"; roundRect(ctx, Lo.die.x, Lo.die.y, Lo.die.w, Lo.die.h, 10); ctx.fill();
    ctx.strokeStyle = "#2b3446"; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = "#5d6a82"; ctx.font = "600 10px Inter, sans-serif";
    ctx.fillText("GA102 · 7 GPC · 42 TPC · 84 SM · 10752 CUDA cores · 336 tensor cores · 6 MB L2 · 384-bit GDDR6X", Lo.core.x, Lo.die.y + 12);
    // --- memory: chips + controllers
    const dramTot = st.gdram;              // GB/s
    const perMC = dramTot / 12;
    for (let i = 0; i < 12; i++) {
      const c = Lo.chips[i], m = Lo.mcs[i];
      const u = clamp(perMC / 84, 0, 1.2);   // 21 Gbps x 32 bit = 84 GB/s per controller
      ctx.fillStyle = "#151b26"; roundRect(ctx, c.x, c.y, c.w, c.h, 4); ctx.fill();
      ctx.strokeStyle = hexA("#ffb454", 0.25 + 0.6 * u); ctx.stroke();
      ctx.fillStyle = hexA("#ffb454", 0.15 + 0.6 * u);
      const fh = (c.h - 4) * clamp(u, 0, 1);
      ctx.fillRect(c.x + 3, c.y + c.h - 2 - fh, c.w - 6, fh);
      ctx.fillStyle = "#c9d2e3"; ctx.font = "600 9px Inter, sans-serif";
      ctx.fillText("GDDR6X", c.x + 4, c.y + 11);
      ctx.fillStyle = "#7b879c"; ctx.font = "9px Inter, sans-serif";
      ctx.fillText("2 GB", c.x + 4, c.y + 21);
      if (c.h > 40) { ctx.fillStyle = "#e9eef7"; ctx.font = "10px JetBrains Mono, monospace"; ctx.fillText(perMC.toFixed(0), c.x + 4, c.y + c.h - 6); }
      // controller
      ctx.fillStyle = hexA("#ffb454", 0.12 + 0.55 * u); roundRect(ctx, m.x, m.y, m.w, m.h, 3); ctx.fill();
      ctx.save(); ctx.translate(m.x + m.w / 2 + 3, m.y + m.h / 2); ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = "#aab4c6"; ctx.font = "8px Inter, sans-serif"; ctx.textAlign = "center"; ctx.fillText(`MC${i} 32b`, 0, 0); ctx.restore();
      // link chip <-> MC with moving packets
      const y = c.y + c.h / 2;
      const xa = c.side ? m.x + m.w : c.x + c.w, xb = c.side ? c.x : m.x;
      ctx.strokeStyle = hexA("#ffb454", 0.18 + 0.4 * u); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xa, y); ctx.lineTo(xb, y); ctx.stroke();
      const np = Math.round(u * 4);
      for (let k = 0; k < np; k++) {
        const ph = ((now * 0.0015 + k / np + i * 0.13) % 1);
        ctx.fillStyle = "#ffd29a";
        ctx.fillRect(xb + (xa - xb) * ph - 1.5, y - 1.5, 3, 3);
      }
    }
    // --- L2 band: two halves (measured: 256 B interleave, 50/50), ~24 slices each, linked to the 12 controllers
    const l2 = Lo.l2;
    const l2m = this.hw.l2_measured;
    ctx.fillStyle = "#161c28"; roundRect(ctx, l2.x, l2.y, l2.w, l2.h, 6); ctx.fill();
    ctx.strokeStyle = "#2f3a50"; ctx.lineWidth = 1; ctx.stroke();
    const nsl = l2m ? Math.round(l2m.slices_est / 2) : 6;
    const l2u = clamp(dramTot / 2621, 0, 1);
    const hh = (l2.h - 20) / 2;
    for (let h = 0; h < 2; h++) {
      const y = l2.y + 15 + h * (hh + 2);
      const sw = (l2.w - 8 - (nsl - 1) * 2) / nsl;
      for (let i = 0; i < nsl; i++) {
        const x = l2.x + 4 + i * (sw + 2);
        const flick = 1.0;   // measured: addresses spread evenly, so every slice carries the same share
        ctx.fillStyle = "#1d2534"; ctx.fillRect(x, y, sw, hh - 2);
        ctx.fillStyle = hexA("#7aa2ff", 0.12 + 0.75 * l2u * flick);
        ctx.fillRect(x + 1, y + hh - 3 - (hh - 4) * l2u, sw - 2, (hh - 4) * l2u);
      }
      ctx.fillStyle = "#8f9bb3"; ctx.font = "8px Inter, sans-serif";
      ctx.fillText(`half ${h}`, l2.x + 6, y + 9);
    }
    for (let i = 0; i < 12; i++) {   // controller links: slice -> MC assignment assumed 4 slices per controller
      const m = Lo.mcs[i];
      const x = l2.x + 4 + ((i % 6) + 0.5) * (l2.w - 8) / 6;
      ctx.strokeStyle = hexA("#ffb454", 0.06 + 0.25 * l2u); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, l2.y + l2.h - 4); ctx.lineTo(i < 6 ? m.x + m.w : m.x, m.y + m.h / 2); ctx.stroke();
    }
    ctx.fillStyle = "#b9c3d6"; ctx.font = "600 10px Inter, sans-serif";
    ctx.fillText(l2m ? `L2 · 6 MB · 2 halves × ${nsl} slices (≈${l2m.slice_kb_est.toFixed(0)} KB, measured) · 256 B interleave · crossbar`
      : `L2 cache · 6 MB · 12 × 512 KB · crossbar`, l2.x + 6, l2.y + 11);
    ctx.fillStyle = "#e9eef7"; ctx.font = "10px JetBrains Mono, monospace"; ctx.textAlign = "right";
    ctx.fillText(`DRAM ${dramTot.toFixed(0)} GB/s · ${pct(dramTot / 1008)} of 1008 peak · ${pct(dramTot / 951.5)} of measured max`, l2.x + l2.w - 6, l2.y + 11);
    ctx.textAlign = "left";
    // --- GPCs
    this.rects = [];
    const hov = this.hit();
    for (let g = 0; g < 7; g++) {
      const R = Lo.gpcs[g];
      let gdram = 0;
      for (const s of this.gpcSms[g]) gdram += st.dram[s.smid];
      ctx.fillStyle = "#121823"; roundRect(ctx, R.x, R.y, R.w, R.h, 8); ctx.fill();
      ctx.strokeStyle = "#2a3346"; ctx.stroke();
      ctx.fillStyle = "#8c98ae"; ctx.font = "600 10px Inter, sans-serif";
      ctx.fillText(`GPC ${g}`, R.x + 7, R.y + 12);
      ctx.fillStyle = "#5f6b80"; ctx.font = "9px Inter, sans-serif";
      ctx.fillText(`${gdram.toFixed(0)} / 447 GB/s port` + (l2m ? ` · L2 hit ${l2m.lat_ns_by_gpc[g].mean.toFixed(0)} ns` : ""), R.x + 52, R.y + 12);
      // raster/ROP strip (graphics, idle under compute)
      const gs = 9;
      ctx.fillStyle = "#171c26"; ctx.fillRect(R.x + 6, R.y + R.h - gs - 4, R.w - 12, gs);
      ctx.fillStyle = "#3f495c"; ctx.font = "8px Inter, sans-serif";
      ctx.fillText("raster engine · 2×8 ROP · 6 PolyMorph — graphics units, idle in compute", R.x + 9, R.y + R.h - 6);
      // crossbar particles L2 -> GPC
      const isTop = g < 4;
      const x = R.x + R.w / 2, ya = isTop ? R.y + R.h : R.y, yb = isTop ? l2.y : l2.y + l2.h;
      const u = clamp(gdram / 447 * 2.5, 0, 1);
      ctx.strokeStyle = hexA("#7aa2ff", 0.1 + 0.4 * u); ctx.lineWidth = 3 + 5 * u;
      ctx.beginPath(); ctx.moveTo(x, ya); ctx.lineTo(x, yb); ctx.stroke();
      const np = Math.round(u * 6);
      for (let k = 0; k < np; k++) {
        const ph = (now * 0.002 + k / np + this.phase[g]) % 1;
        ctx.fillStyle = "#cfe0ff";
        ctx.fillRect(x - 2 + ((k % 3) - 1) * 2, yb + (ya - yb) * ph - 1.5, 3, 3);
      }
      // TPC grid 3 x 2, SMs stacked inside
      const inner = { x: R.x + 6, y: R.y + 18, w: R.w - 12, h: R.h - 18 - gs - 10 };
      const tw = (inner.w - 2 * 6) / 3, th = (inner.h - 6) / 2;
      const sms = this.gpcSms[g];
      for (let t = 0; t < 6; t++) {
        const tx = inner.x + (t % 3) * (tw + 6), ty = inner.y + Math.floor(t / 3) * (th + 6);
        ctx.strokeStyle = "#232b3b"; ctx.lineWidth = 1; roundRect(ctx, tx - 2, ty - 2, tw + 4, th + 4, 5); ctx.stroke();
        for (let k = 0; k < 2; k++) {
          const s = sms.find((q) => q.tpc === t && q.sm === k);
          if (!s) continue;
          const r = { x: tx, y: ty + k * (th / 2 + 1), w: tw, h: th / 2 - 1, sm: s.smid };
          this.rects.push(r);
          this.drawSM(ctx, r, s, st, launches, colors, S.pinSM === s.smid, hov === s.smid);
        }
        ctx.fillStyle = "#475268"; ctx.font = "8px Inter, sans-serif";
      }
    }
    // --- system block
    this.drawSys(ctx, Lo.sys, st, sc, L, launches);
    this.onHover?.(hov);
    this.tooltip(hov, st, launches);
  }

  drawSM(ctx, r, s, st, launches, colors, pinned, hover) {
    const sm = s.smid;
    const dom = st.dom[sm];
    const fam = dom >= 0 ? launches[dom].family : null;
    const col = fam ? (colors[fam] || "#888") : "#2a3242";
    const occ = clamp(st.warps[sm] / 48, 0, 1);
    ctx.fillStyle = fam ? hexA(col, 0.07 + 0.25 * occ) : "#151a24";
    roundRect(ctx, r.x, r.y, r.w, r.h, 4); ctx.fill();
    ctx.lineWidth = pinned ? 2 : 1;
    ctx.strokeStyle = pinned ? "#ffffff" : hover ? "#b7c6e6" : (fam ? hexA(col, 0.85) : "#262e3d");
    ctx.stroke();
    const big = r.w > 70 && r.h > 44;
    ctx.fillStyle = fam ? "#dfe6f3" : "#4c566a"; ctx.font = `${big ? 9 : 8}px Inter, sans-serif`;
    ctx.fillText(`SM${sm}`, r.x + 3, r.y + 9);
    if (st.ctas[sm] > 0.01) {
      ctx.textAlign = "right"; ctx.fillStyle = "#aeb9cc";
      ctx.fillText(`${st.ctas[sm] < 9.95 ? st.ctas[sm].toFixed(1) : st.ctas[sm].toFixed(0)} CTA`, r.x + r.w - 3, r.y + 9);
      ctx.textAlign = "left";
    }
    // warp slots: 4 SMSP x 12
    const top = r.y + 12, bh = big ? 16 : 8;
    const slotsH = r.h - 12 - bh - 4;
    const qw = (r.w - 6) / 4;
    const occW = Math.round(st.warps[sm]);
    // fill order: CTA by CTA, warps round-robin over SMSPs
    const cells = [];
    for (const [j, wpc, ov] of st.slots[sm]) {
      const c = colors[launches[j].family] || "#888";
      for (let w = 0; w < wpc; w++) cells.push([c, ov]);
    }
    const rows = 4, colsN = 3;
    const cw = Math.max(1.5, Math.min((qw - 3) / colsN - 1, (slotsH - 2) / rows - 1));
    for (let q = 0; q < 4; q++) {
      const qx = r.x + 3 + q * qw;
      ctx.fillStyle = "#0f131b"; ctx.fillRect(qx, top, qw - 2, slotsH);
      for (let k = 0; k < 12; k++) {
        const idx = k * 4 + q;
        const cx = qx + 1 + (k % colsN) * (cw + 1), cy = top + 1 + Math.floor(k / colsN) * (cw + 1);
        if (cy + cw > top + slotsH) continue;
        if (idx < cells.length && idx < occW + 1) {
          ctx.fillStyle = hexA(cells[idx][0], clamp(0.35 + 0.65 * cells[idx][1], 0, 1));
        } else ctx.fillStyle = "#1b2130";
        ctx.fillRect(cx, cy, cw, cw);
      }
    }
    // pipe bars
    const by = r.y + r.h - bh - 2;
    const vals = PIPES.map((p) => st.pipes[p][sm]);
    vals.push(clamp(st.dram[sm] / (1008 / 84 * 2), 0, 1)); // per-SM DRAM vs 2x fair share
    const cols = [...PIPES.map((p) => PIPE_COLOR[p]), PIPE_COLOR.dram];
    const bw = (r.w - 6) / vals.length;
    for (let k = 0; k < vals.length; k++) {
      const v = clamp(vals[k], 0, 1);
      const bx = r.x + 3 + k * bw;
      ctx.fillStyle = "#1a202c"; ctx.fillRect(bx, by, bw - 1.5, bh);
      ctx.fillStyle = cols[k]; ctx.fillRect(bx, by + bh * (1 - v), bw - 1.5, bh * v);
    }
  }

  drawSys(ctx, R, st, sc, L, launches) {
    ctx.fillStyle = "#121823"; roundRect(ctx, R.x, R.y, R.w, R.h, 8); ctx.fill();
    ctx.strokeStyle = "#2a3346"; ctx.stroke();
    let y = R.y + 14;
    const line = (t, c = "#aeb9cc", f = "10px Inter, sans-serif") => { ctx.fillStyle = c; ctx.font = f; ctx.fillText(t, R.x + 8, y); y += 14; };
    line("GigaThread engine · CTA scheduler", "#8c98ae", "600 10px Inter, sans-serif");
    if (L) {
      const busy = Array.from(st.ctas).filter((x) => x > 0.05).length;
      line(trunc(L.op || "?", 34), "#ffffff", "600 11px Inter, sans-serif");
      line(trunc(L.kernel, 40), "#7d89a0", "9px JetBrains Mono, monospace");
      line(`grid ${L.ncta.toLocaleString()} CTAs × ${L.threads} thr · ${L.ctas_per_sm}/SM max`, "#aeb9cc");
      line(`resident now: ${st.ctas.reduce((a, b) => a + b, 0).toFixed(0)} CTAs on ${busy} SMs`, "#aeb9cc");
      line(`order: SM 0,2,…,82 then 1,3,…,83 (measured)`, "#5f6b80", "9px Inter, sans-serif");
    } else line("idle (no kernel resident)", "#ff9b9b");
    y += 6;
    line("PCIe gen3 ×4 · 3.3 GB/s (this host)", "#8c98ae", "600 10px Inter, sans-serif");
    line(sc.kind === "decode" ? "idle: graph replay, tokens stay on GPU" : "idle: prompt ids only", "#5f6b80", "9px Inter, sans-serif");
    y += 6;
    line("Host CPU · CUDA graph / eager launches", "#8c98ae", "600 10px Inter, sans-serif");
    line(sc.kind === "decode" ? `1 graph launch per ${sc.tokens_per_cycle > 1.01 ? "cycle" : "token"}` :
      "eager: one launch per op (host gaps visible)", "#5f6b80", "9px Inter, sans-serif");
    // mini legend of SM tile
    y = R.y + R.h - 44;
    ctx.fillStyle = "#5f6b80"; ctx.font = "9px Inter, sans-serif";
    ctx.fillText("SM tile: 4 SMSP × 12 warp slots · bars:", R.x + 8, y); y += 12;
    let x = R.x + 8;
    for (const p of [...PIPES, "dram"]) {
      ctx.fillStyle = PIPE_COLOR[p]; ctx.fillRect(x, y - 7, 7, 7);
      ctx.fillStyle = "#8a96ab"; ctx.fillText(SHORT[p] || "MEM", x + 9, y);
      x += 9 + ctx.measureText(SHORT[p] || "MEM").width + 6;
    }
  }

  tooltip(sm, st, launches) {
    const t = this.tip;
    if (sm < 0 || !this.mouse) { t.classList.add("hidden"); return; }
    const s = this.bySm[sm];
    const res = {};
    for (const [j, w, ov] of st.slots[sm]) { const n = launches[j].op; res[n] = (res[n] || 0) + ov * launches[j].ws; }
    const pipes = PIPES.map((p) => `<div class="r"><span style="color:${PIPE_COLOR[p]}">${PIPE_LABEL[p]}</span><b>${pct(st.pipes[p][sm])}</b></div>`).join("");
    t.innerHTML = `<h4>SM ${sm} · GPC ${s.gpc} · TPC ${s.tpc}.${s.sm}</h4>
      ${Object.entries(res).map(([k, v]) => `<div class="r"><span>${k}</span><b>${v.toFixed(1)} CTA</b></div>`).join("") || "<div class='r'><span>idle</span></div>"}
      <div class="r"><span>warps resident</span><b>${st.warps[sm].toFixed(1)} / 48</b></div>
      <div class="r"><span>registers</span><b>${pct(st.regs[sm] / 65536)}</b></div>
      <div class="r"><span>shared mem</span><b>${fmtB(st.smem[sm])} / 100 KB</b></div>
      <div class="r"><span>issue slots</span><b>${pct(st.issue[sm])}</b></div>
      ${pipes}
      <div class="r"><span style="color:${PIPE_COLOR.dram}">DRAM read</span><b>${st.dram[sm].toFixed(1)} GB/s</b></div>
      <div class="r" style="color:#5f6b80"><span>SM→GPC map: ${this.hw.sm_layout_source}</span></div>`;
    t.classList.remove("hidden");
    const [x, y] = this.mouse;
    const W = this.cv.clientWidth;
    t.style.left = (x + 260 > W ? x - 250 : x + 16) + "px";
    t.style.top = (y + 30) + "px";
  }
}

function trunc(s, n) { return s.length > n ? s.slice(0, n - 1) + "…" : s; }
export function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
