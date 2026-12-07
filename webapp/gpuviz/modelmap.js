// Model map: layers (columns) x op parts (rows) heat map + data-flow strip of the current layer.
import { fitCanvas, hexA, clamp, fmtT } from "./util.js";

const ROWS = ["norm", "in_proj", "mixer", "out_proj", "gate_up", "down"];
const ROW_LABEL = { norm: "RMSNorm", in_proj: "in_proj", mixer: "mixer", out_proj: "out_proj", gate_up: "gate/up", down: "down" };

export class ModelMap {
  constructor(cv) {
    this.cv = cv; this.onSeek = null; this.mx = -1; this.my = -1;
    cv.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(); this.mx = e.clientX - r.left; this.my = e.clientY - r.top; });
    cv.addEventListener("mouseleave", () => { this.mx = -1; });
    cv.addEventListener("click", () => { const c = this.hitCell(); if (c) this.onSeek?.(c.i0); });
  }
  setScenario(sc, model, colors) {
    this.sc = sc; this.model = model; this.colors = colors;
    const nL = (model.layers || []).length || 1 + Math.max(...sc.launches.map((L) => L.part.layer));
    this.nL = nL;
    const cols = [];
    for (let i = 0; i < nL; i++) cols.push({ key: `L${i}`, label: `${i}`, layer: i, kind: model.layers?.[i] || "" });
    const mtps = [...new Set(sc.launches.filter((L) => L.part.mtp).map((L) => L.part.mtp))].sort();
    for (const m of mtps) cols.push({ key: `M${m}`, label: `M${m}`, mtp: m, kind: "mtp" });
    cols.push({ key: "H", label: "head", kind: "head" });
    this.cols = cols;
    const cells = {};
    for (const [li, L] of sc.launches.entries()) {
      const p = L.part;
      const ck = p.mtp ? `M${p.mtp}` : p.layer >= 0 ? `L${p.layer}` : "H";
      const row = p.part === "head" ? "mixer" : p.part;
      const k = `${ck}|${row}`;
      const c = cells[k] = cells[k] || { t: 0, t0: L.t0, t1: L.t1, fam: {}, n: 0, ops: new Set(), i0: li, i1: li };
      c.t += L.dur; c.t0 = Math.min(c.t0, L.t0); c.t1 = Math.max(c.t1, L.t1); c.n++; c.i1 = Math.max(c.i1, li);
      c.fam[L.family] = (c.fam[L.family] || 0) + L.dur; c.ops.add(L.op);
    }
    for (const c of Object.values(cells)) c.family = Object.entries(c.fam).sort((a, b) => b[1] - a[1])[0][0];
    this.cells = cells;
    this.tmax = Math.max(...Object.values(cells).map((c) => c.t));
    this.rows = ROWS.filter((r) => cols.some((c) => cells[`${c.key}|${r}`]));
  }
  hitCell() {
    if (this.mx < 0 || !this.geo) return null;
    const g = this.geo;
    const ci = Math.floor((this.mx - g.x0) / g.cw), ri = Math.floor((this.my - g.y0) / g.ch);
    if (ci < 0 || ci >= this.cols.length || ri < 0 || ri >= this.rows.length) return null;
    const c = this.cells[`${this.cols[ci].key}|${this.rows[ri]}`];
    return c ? { ...c, col: this.cols[ci], row: this.rows[ri] } : null;
  }
  draw(t, j, D) {
    const { ctx, W, H } = fitCanvas(this.cv);
    ctx.clearRect(0, 0, W, H);
    if (!this.sc) return;
    const x0 = 58, y0 = 16;
    const cw = (W - x0 - 6) / this.cols.length;
    const ch = Math.min(18, (H * 0.55 - y0) / this.rows.length);
    this.geo = { x0, y0, cw, ch };
    const cur = j >= 0 ? this.sc.launches[j] : null;
    const curKey = cur ? `${cur.part.mtp ? "M" + cur.part.mtp : cur.part.layer >= 0 ? "L" + cur.part.layer : "H"}|${cur.part.part === "head" ? "mixer" : cur.part.part}` : "";
    // column headers
    ctx.font = "8px Inter, sans-serif";
    for (let i = 0; i < this.cols.length; i++) {
      const c = this.cols[i];
      const x = x0 + i * cw;
      if (c.kind === "attn" || c.kind === "attention") { ctx.fillStyle = "rgba(255,159,67,.25)"; ctx.fillRect(x, 2, cw - 1, 10); }
      if (c.kind === "mtp") { ctx.fillStyle = "rgba(243,104,224,.22)"; ctx.fillRect(x, 2, cw - 1, 10); }
      ctx.fillStyle = "#7d89a0";
      if (c.layer === undefined || c.layer % 4 === 0 || cw > 14) { ctx.textAlign = "center"; ctx.fillText(c.label, x + cw / 2, 10); ctx.textAlign = "left"; }
    }
    // rows
    for (let r = 0; r < this.rows.length; r++) {
      const row = this.rows[r];
      const y = y0 + r * ch;
      ctx.fillStyle = "#8f9bb3"; ctx.font = "10px Inter, sans-serif"; ctx.fillText(ROW_LABEL[row], 4, y + ch * 0.7);
      for (let i = 0; i < this.cols.length; i++) {
        const c = this.cells[`${this.cols[i].key}|${row}`];
        const x = x0 + i * cw;
        if (!c) { ctx.fillStyle = "#121722"; ctx.fillRect(x, y, cw - 1, ch - 1); continue; }
        const col = this.colors[c.family] || "#888888";
        const inten = 0.25 + 0.75 * Math.sqrt(c.t / this.tmax);
        const done = j > c.i1, active = j >= c.i0 && j <= c.i1;
        ctx.fillStyle = hexA(col, done ? inten : inten * 0.32);
        ctx.fillRect(x, y, cw - 1, ch - 1);
        if (active || `${this.cols[i].key}|${row}` === curKey) {
          ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.strokeRect(x - 0.5, y - 0.5, cw, ch);
          ctx.fillStyle = "rgba(255,255,255,.25)"; ctx.fillRect(x, y, (cw - 1) * clamp((j - c.i0 + 0.5) / (c.i1 - c.i0 + 1), 0, 1), ch - 1);
        }
      }
    }
    // dataflow strip of the current layer
    const yy = y0 + this.rows.length * ch + 10;
    this.drawFlow(ctx, 6, yy, W - 12, H - yy - 4, cur, t);
    // hover
    const hc = this.hitCell();
    if (hc) {
      const txt = `${hc.col.key} ${ROW_LABEL[hc.row]} · ${fmtT(hc.t)} · ${hc.n} kernel${hc.n > 1 ? "s" : ""} · ${[...hc.ops].slice(0, 2).join(", ")}`;
      ctx.font = "10px Inter, sans-serif"; const w = ctx.measureText(txt).width + 10;
      const x = clamp(this.mx + 8, 0, W - w);
      ctx.fillStyle = "rgba(10,13,19,.95)"; ctx.fillRect(x, this.my + 10, w, 16);
      ctx.fillStyle = "#fff"; ctx.fillText(txt, x + 5, this.my + 22);
    }
  }
  drawFlow(ctx, x, y, w, h, L, t) {
    if (!L || h < 30) return;
    const p = L.part;
    const kind = p.mtp ? "mtp" : (this.model.layers?.[p.layer] || "");
    const isAttn = kind === "attn" || kind === "attention" || (L.op || "").endsWith(".attn");
    const dec = this.sc.kind === "decode";
    const c = this.model.config || {};
    const d = c.hidden_size || 2560, H = c.num_attention_heads || 16, Hk = c.num_key_value_heads || 4, D = c.head_dim || 256;
    const nk = c.linear_num_key_heads || 16, dk = c.linear_key_head_dim || 128, nv = c.linear_num_value_heads || 32, dv = c.linear_value_head_dim || 128;
    const moe = !!c.num_experts;
    const f = c.intermediate_size || 9216;
    const ffn = moe ? [
      ["gate_up", `RMSNorm → router (${c.num_experts} experts) → top-${c.num_experts_per_tok} + shared · gate/up`, `${d} → 2×${c.moe_intermediate_size} per expert`],
      ["down", "expert down · weighted combine + residual", `${c.moe_intermediate_size} → ${d}`],
    ] : [
      ["gate_up", "RMSNorm → gate/up · SwiGLU", `${d} → 2×${f}`],
      ["down", "down + residual", `${f} → ${d}`],
    ];
    const stages = isAttn ? [
      ["in_proj", "RMSNorm → q,k,v proj", `q·gate ${H * D * (c.attn_output_gate ? 2 : 1)}, k/v ${Hk * D}`],
      ["mixer", "QK-norm · RoPE · attention", dec ? `${H} q / ${Hk} kv heads × ${D}, ctx ${this.sc.depth}` : "causal flash attention"],
      ["out_proj", "gate · o_proj + residual", `${H * D} → ${d}`],
      ...ffn,
    ] : [
      ["in_proj", "RMSNorm → in_proj qkv,z,a,b", `${d} → ${2 * nk * dk + nv * dv}+${nv * dv}+${2 * nv}`],
      ["mixer", "conv1d · gated delta rule", dec ? `state ${nv} heads × ${dk}×${dv} fp32` : "chunked GDN (FLA kernels)"],
      ["out_proj", "gated RMSNorm · out_proj + res.", `${nv * dv} → ${d}`],
      ...ffn,
    ];
    const title = p.mtp ? `MTP draft step ${p.mtp} (one extra layer + draft head)` : p.layer >= 0 ? `layer ${p.layer} · ${isAttn ? "full attention" : "Gated DeltaNet"} block` : "embedding / lm_head / sampling";
    ctx.fillStyle = "#aeb9cc"; ctx.font = "600 10px Inter, sans-serif"; ctx.fillText(title, x, y + 8);
    if (p.layer < 0 && !p.mtp) return;
    const bw = (w - 4 * 10) / 5, by = y + 14, bh = Math.max(40, Math.min(h - 16, 58));
    for (let i = 0; i < stages.length; i++) {
      const [key, a, b] = stages[i];
      const bx = x + i * (bw + 10);
      const on = p.part === key;
      ctx.fillStyle = on ? "#24406f" : "#171d29"; ctx.strokeStyle = on ? "#6aa8ff" : "#2a3346";
      ctx.beginPath(); ctx.rect(bx, by, bw, bh); ctx.fill(); ctx.stroke();
      ctx.fillStyle = on ? "#fff" : "#9aa6bb"; ctx.font = `${on ? "600 " : ""}9.5px Inter, sans-serif`;
      wrap(ctx, a, bx + 4, by + 12, bw - 8, 11);
      ctx.fillStyle = "#6e7a90"; ctx.font = "8.5px Inter, sans-serif"; wrap(ctx, b, bx + 4, by + bh - 6, bw - 8, 10, true);
      if (i < stages.length - 1) {
        ctx.fillStyle = "#4b566b"; ctx.beginPath();
        ctx.moveTo(bx + bw + 2, by + bh / 2 - 4); ctx.lineTo(bx + bw + 8, by + bh / 2); ctx.lineTo(bx + bw + 2, by + bh / 2 + 4); ctx.fill();
      }
    }
  }
}
function wrap(ctx, s, x, y, w, lh, bottom = false) {
  const words = s.split(" "); const lines = []; let cur = "";
  for (const wd of words) { const tst = cur ? cur + " " + wd : wd; if (ctx.measureText(tst).width > w && cur) { lines.push(cur); cur = wd; } else cur = tst; }
  if (cur) lines.push(cur);
  const ls = lines.slice(0, 2);
  ls.forEach((l, i) => ctx.fillText(l, x, bottom ? y - (ls.length - 1 - i) * lh : y + i * lh));
}
