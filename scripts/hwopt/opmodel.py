"""Op-level co-design model for the RTX 3090 Ti (plan/OP_LEVEL_MODEL.md).

Two halves, both analytic (no simulator, no training):
  * Hardware: a decode cycle is a chain of dependent stages (per layer: mixer, FFN; then LM head and drafts). Each stage is
    a warp-specialised persistent-kernel step whose time is max(DRAM bytes / BW, tensor FLOPs / TC, CUDA-core FLOPs / FP32,
    t_min). Resources are the card's: 930 GB/s sustained DRAM, 141 TFLOP/s fp16-acc32 mma, 39.6 TFLOP/s fp32 CUDA cores,
    ~30 MB on-chip (registers 21.5 MB, shared 8.4 MB, L2 6 MB). Two stacks: `current` (t_min and DRAM efficiency fitted to
    our measured 0.8B/2B/4B decode steps) and `mega` (a PTX-level persistent megakernel: grid-barrier-limited t_min).
  * Intelligence ("IPM"): two latent skills from op-level quantities. Knowledge = unique weights (2 bits/param, any
    precision >= int8, loops and streams add nothing); reasoning = unique weights × depth-at-fixed-params × loops × parallel
    streams. Converted to the archdb predictor's 8-target score with its own points-per-decade, relative to Qwen3.5-4B.

    python scripts/hwopt/opmodel.py calibrate     # fit the `current` stack to measured steps
    python scripts/hwopt/opmodel.py search [--minutes 20] [--stack mega]
    python scripts/hwopt/opmodel.py explain <json design>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/hwopt/opmodel"

# ------------------------------------------------------------------ the card (RTX 3090 Ti, 1860 MHz locked)
F_CLK = 1.86e9
SMS = 84
HW = dict(
    dram=930e9,                         # B/s sustained (simulator fit B_dram 929.6; datasheet 1008)
    tc=141e12,                          # FLOP/s fp16 mma, fp32 accumulate (measured after gpu-unlock)
    cuda=2 * 128 * SMS * F_CLK,         # FLOP/s fp32 FMA on CUDA cores = 39.99e12
    onchip=21.5e6 + 8.4e6,              # bytes registers + shared (L2 6 MB is a cache, not addressable)
)
EFF = dict(tc=0.77, cuda=0.70)          # measured on this card (data/hwopt/rows_power.json): 128-row weight pass 109 TFLOP/s
# board power, fitted on this card at 1860 MHz (data/hwopt/rows_power.json, concurrency.json): idle 38 W; streaming weights
# 0.234 W per GB/s (1-row pass: 915 GB/s, 253 W); tensor 2.8 W per TFLOP/s (8192³ GEMM: 130 TFLOP/s, 403 W); when both run in
# one weight pass they share load/store power: minus 0.79 × the smaller part (128 rows: 852 GB/s + 109 TFLOP/s = 385 W);
# CUDA-core FP32 4.0 W per TFLOP/s (FMA burn: 39 TFLOP/s, 194 W). Limit 450 W.
POWER = dict(idle=38.0, dram_w_per_gbs=0.234, tc_w_per_tflops=2.8, overlap=0.79, cuda_w_per_tflops=4.0, limit=450.0)
ISSUE = dict(slots=4 * SMS * F_CLK * 0.9, mma_flops=4096, slots_per_mma=3.0, ffma_flops=64)
STACKS = {
    # what-if stacks: one fix at a time on top of today's kernels (for ranking the remaining kernel work)
    "rows75": dict(t_min=None, eff_dram=None, eff_tc=0.75, ovl=0.25, base="current"),     # row GEMM at 75 % of mma peak
    "fused": dict(t_min=None, eff_dram=None, eff_tc=0.45, ovl=0.5, base="current", fuse=True),  # one kernel per stage
    # today's kernels: per-kernel floor + DRAM efficiency fitted to measured steps; row-batched passes measured on the
    # full 96-layer op-best stack (data/hwopt/e1/rows_stack2.log): R = 16 / 32 / 64 / 128 rows took 6.8 / 9.4 / 11.9 /
    # 19.1 ms vs 5.6 ms at 1 row -> int8 row GEMMs reach ~45 % of mma peak and overlap memory only ~half
    "current": dict(t_min=None, eff_dram=None, eff_tc=0.45, ovl=0.5),
    "mega": dict(t_min=2.0e-6, eff_dram=0.95, eff_tc=0.77, ovl=0.0),  # hypothetical persistent megakernel (not built)
    "v2": dict(),                                                      # kernel-level model, rtmodel.cycle_v2
}
CAL = OUT / "calibration.json"


@dataclasses.dataclass(frozen=True)
class Design:
    d: int = 2560
    L: int = 32
    k_attn: int = 4          # one full-attention layer every k_attn layers, the rest GDN
    nq: int = 16
    nkv: int = 4
    hd: int = 256
    nv: int = 32             # GDN value heads (key heads = nv / 2), head dims 128
    dff: int = 9216
    vocab: int = 248320
    tied: bool = True
    wbits: int = 8           # weight precision streamed from DRAM (8 or 4)
    P: int = 1               # parallel streams (ParScale)
    K: int = 1               # loops, cross-loop parallel (PLT)
    k: int = 3               # draft depth verified per cycle (MTP)
    b: int = 1               # draft tree branching per level (1 = chain); rows verified = 1 + b·k
    E: int = 0               # MoE experts per FFN (0 = dense FFN of width dff)
    topk: int = 0
    de: int = 0              # expert width
    mem: int = 0             # memory layers (product-key) replacing that many FFNs, spread evenly
    memM: int = 0            # memory slots (values of width d) per memory layer
    ctx: int = 4096

    # ---------------- structure
    @property
    def n_att(self):
        return self.L // self.k_attn

    @property
    def n_gdn(self):
        return self.L - self.n_att

    def p_att(self):
        return self.d * (2 * self.nq * self.hd + 2 * self.nkv * self.hd) + self.nq * self.hd * self.d

    def p_gdn(self):
        nk = max(1, self.nv // 2)
        return self.d * (2 * nk * 128 + 2 * self.nv * 128 + 2 * self.nv) + self.nv * 128 * self.d

    def p_ffn(self):
        return 3 * self.d * self.dff

    def p_expert(self):
        return 3 * self.d * self.de

    def ffn_total(self):              # params of one FFN slot (dense or all experts)
        return self.E * self.p_expert() if self.E else self.p_ffn()

    def ffn_active(self):
        return self.topk * self.p_expert() if self.E else self.p_ffn()

    def p_mem(self):                  # values M x d + two sub-key tables sqrt(M) x d/2 each
        return self.memM * self.d + 2 * int(math.isqrt(max(self.memM, 1))) * self.d // 2

    @property
    def rows_spec(self):
        return 1 + self.b * self.k

    def n_nonemb(self):
        return self.n_att * self.p_att() + self.n_gdn * self.p_gdn() + (self.L - self.mem) * self.ffn_total() + self.mem * self.p_mem()

    def n_active(self):
        return self.n_att * self.p_att() + self.n_gdn * self.p_gdn() + (self.L - self.mem) * self.ffn_active()

    def n_emb(self):
        return self.vocab * self.d * (1 if self.tied else 2)

    def gdn_state_bytes(self):          # fp32 state per GDN layer per stream
        return self.nv * 128 * 128 * 4

    def kv_bytes(self):                 # fp16 KV of all attention layers per stream at ctx
        return self.n_att * 2 * self.nkv * self.hd * self.ctx * 2

    def vram(self):
        w = (self.n_nonemb() + 2 * self.d * self.d + self.p_att() + self.ffn_active()) * self.wbits / 8 + self.vocab * self.d * (self.wbits / 8 + 2)
        kv32 = self.n_att * 2 * self.nkv * self.hd * 32768 * 2 * self.P
        st = self.n_gdn * self.gdn_state_bytes() * self.P
        return (w + kv32 + st) / 1e9 + 1.5


# ------------------------------------------------------------------ hardware: stage chain
KERNELS = dict(gdn=3, attn=4, ffn=2, moe=5, mem=6, head=2, draft=12)


def stage_kinds(D: Design):
    """Kernel-count class of every stage of stages(D), same order."""
    mem_layers = set(round((j + 0.5) * D.L / D.mem) for j in range(D.mem)) if D.mem else set()
    out = []
    for i in range(D.L):
        out.append("attn" if (i + 1) % D.k_attn == 0 else "gdn")
        out.append("mem" if i in mem_layers else ("moe" if D.E else "ffn"))
    out.append("head")
    out += ["draft"] * D.k
    return out


def stage_splits(D: Design):
    """Byte share of each kernel inside each stage (today's runner launches these separately)."""
    nk = max(1, D.nv // 2)
    gdn_in = D.d * (2 * nk * 128 + 2 * D.nv * 128 + 2 * D.nv)
    gdn_st = 2 * D.gdn_state_bytes() * D.P
    gdn_out = D.nv * 128 * D.d
    att_in = D.d * (2 * D.nq * D.hd + 2 * D.nkv * D.hd)
    att_kv = 2 * D.nkv * D.hd * D.ctx * 2 * D.P
    att_out = D.nq * D.hd * D.d
    out = []
    for kd in stage_kinds(D):
        if kd == "gdn":
            t = gdn_in + gdn_st + gdn_out
            out.append([gdn_in / t, gdn_st / t, gdn_out / t])
        elif kd == "attn":
            t = att_in + att_kv + att_out
            out.append([att_in / t, att_kv / t, 0.0, att_out / t])
        elif kd == "ffn":
            out.append([2 / 3, 1 / 3])
        elif kd == "head":
            out.append([1.0, 0.0])
        else:
            n = KERNELS[kd]
            out.append([1.0 / n] * n)
    return out


def stages(D: Design):
    """Per-cycle dependent stages as (bytes, tensor FLOPs, CUDA FLOPs). Rows: layer weights see R = (k+1)·P·K rows
    (drafts × streams × cross-loop-parallel loops share each weight pass); LM head sees k+1 aggregated rows."""
    R = D.rows_spec * D.P * D.K
    wb = D.wbits / 8
    mem_layers = set(round((j + 0.5) * D.L / D.mem) for j in range(D.mem)) if D.mem else set()
    res_budget = 0.6 * HW["onchip"]          # leave 40 % for weight tiles in flight, activations, rows
    state_total = D.n_gdn * D.gdn_state_bytes() * D.P
    state_resident = state_total <= res_budget
    out = []
    for i in range(D.L):
        attn = (i + 1) % D.k_attn == 0
        pm = D.p_att() if attn else D.p_gdn()
        # mixer stage: projections (tensor), then attention (tensor, KV per stream) or GDN state update (CUDA cores)
        byt = pm * wb
        tc = 2 * R * pm
        cu = pm * 1.0                         # int8 -> fp16 dequant, once per weight per pass
        cu += 12 * D.d * R                    # norms, residual, rope, gates
        if attn:
            byt += 2 * D.nkv * D.hd * D.ctx * 2 * D.P          # KV read once per stream (loops share KV, PLT)
            tc += 4 * D.nq * D.hd * D.ctx * R                  # q·K and p·V for every row
            cu += 6 * D.nq * D.ctx * R                         # softmax
        else:
            if not state_resident:
                byt += 2 * D.gdn_state_bytes() * D.P           # read + write state per stream
            cu += 8 * D.nv * 128 * 128 * R                     # decay, outer product k vᵀ, readout S q per row
        out.append((byt, tc, cu))
        # FFN stage: dense, MoE (experts touched = union over the R rows' routes) or a product-key memory layer
        if i in mem_layers:
            sq = int(math.isqrt(max(D.memM, 1)))
            heads, topv = 4, 32
            byt_m = (2 * sq * D.d // 2) * wb + R * heads * topv * D.d * wb       # sub-keys + the selected values
            tc_m = 2 * R * heads * 2 * sq * (D.d // 2)                              # q · sub-keys
            cu_m = R * heads * (2 * sq * 8 + topv * D.d * 2)                        # top-k over sub-key scores, weighted sum
            out.append((byt_m, tc_m, cu_m))
        elif D.E:
            union = D.E * (1 - (1 - D.topk / D.E) ** R)                              # independent routes: upper bound
            pe = D.p_expert()
            out.append((union * pe * wb, 2 * R * D.topk * pe, union * pe * 1.0 + 6 * D.topk * D.de * R + 4 * D.E * R))
        else:
            pf = D.p_ffn()
            out.append((pf * wb, 2 * R * pf, pf * 1.0 + 6 * D.dff * R))
    # LM head on the verified tree nodes (streams aggregated) and sampling
    ph = D.vocab * D.d
    rs = D.rows_spec
    out.append((ph * wb, 2 * rs * ph, ph * 1.0 + 4 * D.vocab * rs))
    # drafts: k sequential passes of one attention block + draft head (98k ids), b branches per level
    for _ in range(D.k):
        pd_ = 2 * D.d * D.d + D.p_att() + D.ffn_active()
        dh = 0.25 * min(98304, D.vocab) * D.d          # measured: draft head 63 MB at d 2560 (4B), 140 MB/draft op-best
        out.append((pd_ * wb + dh, 2 * D.b * (pd_ + dh), (pd_ + dh) * 1.0 + 4 * min(98304, D.vocab) * D.b))
    return out, dict(R=R, state_resident=state_resident, state_total_mb=state_total / 1e6)


def cycle(D: Design, stack="mega", cal=None):
    if stack == "v2":                      # kernel-level model of today's runner (scripts/hwopt/rtmodel.py, 2026-11-19)
        import rtmodel
        return rtmodel.cycle_v2(D)
    st = dict(STACKS[stack])
    if stack == "current" or st.get("base") == "current":
        cal = cal or json.loads(CAL.read_text())
        keep = {k: st[k] for k in ("eff_tc", "ovl") if k in st}
        st.update(cal)
        st.update(keep)
        if st.get("fuse"):                     # fused stage kernels: today's floor once per stage, not per kernel
            st["per_kernel"] = False
    tot_t = tot_b = tot_tc = tot_cu = 0.0
    bound = {"dram": 0.0, "tensor": 0.0, "cuda": 0.0, "latency": 0.0}
    S, info = stages(D)
    kinds = stage_kinds(D)
    splits = stage_splits(D)
    per_kernel = st.get("per_kernel", False)   # today's runner: floor per kernel; megakernel: one floor per stage
    clk = 1.0                                  # compute clock factor after the 450 W power cap
    for _ in range(8):
        tot_t = tot_b = tot_tc = tot_cu = 0.0
        bound = {"dram": 0.0, "tensor": 0.0, "cuda": 0.0, "issue": 0.0, "latency": 0.0}
        for (byt, tc, cu), kd, spl in zip(S, kinds, splits):
            tb = byt / (st["eff_dram"] * HW["dram"])
            tt = tc / (st.get("eff_tc", EFF["tc"]) * HW["tc"] * clk)
            tcu = cu / (EFF["cuda"] * HW["cuda"] * clk)
            ti = (tc / ISSUE["mma_flops"] * ISSUE["slots_per_mma"] + cu / ISSUE["ffma_flops"]) / (ISSUE["slots"] * clk)
            if kd == "mem" and st.get("per_kernel"):   # product-key memory layer, measured (memory_layer.log):
                rows_ = D.rows_spec * D.P * D.K           # 160 / 167 / 273 us at 4 / 16 / 64 rows
                tb, tt, tcu, ti = (158e-6 + 1.8e-6 * rows_), 0.0, 0.0, 0.0
            ov = st.get("ovl", 0.0)
            if per_kernel:   # each kernel of the stage: max(its share of every resource, the per-kernel floor)
                parts = [(max(tb * f, tt * f, tcu * f, ti * f) + ov * min(tb * f, tt * f), st["t_min"]) for f in spl]
                t = sum(max(a, b) for a, b in parts)
                lat = sum(max(0.0, b - a) for a, b in parts)
                which = "latency" if lat > t / 2 else max((("dram", tb), ("tensor", tt), ("cuda", tcu), ("issue", ti)), key=lambda x: x[1])[0]
            else:
                t = max(tb, tt, tcu, ti, st["t_min"])
                which = max((("dram", tb), ("tensor", tt), ("cuda", tcu), ("issue", ti), ("latency", st["t_min"])), key=lambda x: x[1])[0]
            bound[which] += t
            tot_t += t
            tot_b += byt
            tot_tc += tc
            tot_cu += cu
        p_d = POWER["dram_w_per_gbs"] * tot_b / tot_t / 1e9
        p_t = POWER["tc_w_per_tflops"] * tot_tc / tot_t / 1e12
        pw = POWER["idle"] + p_d + p_t - POWER["overlap"] * min(p_d, p_t) + POWER["cuda_w_per_tflops"] * tot_cu / tot_t / 1e12
        if pw <= POWER["limit"] + 1:
            break
        clk *= max(0.5, (POWER["limit"] - POWER["idle"]) / (pw - POWER["idle"]))
    p = 0.71
    pb = 1 - (1 - p) ** (D.b ** 0.35)            # per-level acceptance of a b-branch tree (EAGLE-2-calibrated prior)
    tpc = sum(pb ** i for i in range(D.k + 1))
    return dict(cycle_us=tot_t * 1e6, tok_s=tpc / tot_t, tpc=tpc, R=info["R"], state_resident=info["state_resident"],
                util_dram=tot_b / tot_t / HW["dram"], util_tensor=tot_tc / tot_t / HW["tc"], util_cuda=tot_cu / tot_t / HW["cuda"],
                power_w=pw, clk=clk, time_share={k: v / tot_t for k, v in bound.items()}, bytes_gb=tot_b / 1e9)


def calibrate():
    """Fit the current stack's DRAM efficiency and per-stage floor to the measured clean steps (GPU·viz captures)."""
    meas = {  # ms, plain and MTP-3, 1860 MHz (data/hwopt/arch/validate.json)
        "0.8B": (Design(d=1024, L=24, nq=8, nkv=2, nv=16, dff=3584, k=0), 1.2386),
        "2B": (Design(d=2048, L=24, nq=8, nkv=2, nv=16, dff=6144, k=0), 2.4221),
        "4B": (Design(k=0), 5.1618),
        "4B-k3": (Design(k=3), 6.5559),
    }
    extra = OUT / "calibration_points.json"         # later measured shapes (e.g. the op-best after kernel fixes)
    if extra.exists():
        for name, r in json.loads(extra.read_text()).items():
            meas[name] = (Design(**r["design"]), r["ms"])
    best = None
    for eff in np.linspace(0.80, 1.0, 41):
        for tmin in np.linspace(0.5e-6, 12e-6, 47):
            err = 0.0
            for name, (D, ms) in meas.items():
                c = cycle(D, "current", dict(eff_dram=eff, t_min=tmin, per_kernel=True))
                err += math.log(c["cycle_us"] / 1e3 / ms) ** 2
            if best is None or err < best[0]:
                best = (err, eff, tmin)
    cal = dict(eff_dram=float(best[1]), t_min=float(best[2]), per_kernel=True)
    OUT.mkdir(parents=True, exist_ok=True)
    CAL.write_text(json.dumps(cal, indent=1))
    print("calibrated current stack:", cal)
    for name, (D, ms) in meas.items():
        c = cycle(D, "current", cal)
        print(f"  {name:6s} measured {ms:.3f} ms  model {c['cycle_us'] / 1e3:.3f} ms ({c['cycle_us'] / 1e3 / ms - 1:+.1%})  "
              f"dram {c['util_dram']:.0%} tensor {c['util_tensor']:.1%} cuda {c['util_cuda']:.0%}")
    return cal


# ------------------------------------------------------------------ intelligence production model
PARENT = Design()
# predictor (M24) points per decade of params on the Qwen3.5 family, knowledge vs reasoning targets (arch_search2 slopes)
SLOPE_K = (21.2 + 22.5 + 23.1) / 3          # pool_mmlu_pro, pool_mmlu, oll2_mmlu_pro
SLOPE_R = (24.4 + 23.8 + 7.7 + 6.0) / 4     # bbh, math_l5, gpqa, musr
SLOPE_I = 17.5                              # ifeval
W_K, W_R, W_I = 3 / 8, 4 / 8, 1 / 8         # share of the 8 targets
Q_PARENT = 43.4                             # M24 mean of 8 targets for Qwen3.5-4B (2026.5, Qwen lab)
ASPECT_REF = 80.0                           # Qwen3.5-4B d/L; data range ~40-200
ASPECT_MIN = 32.0                           # depth gains capped here (outside the data / MobileLLM's deep-thin optimum)
DEPTH_EXP = math.log2(2.69)                 # archdb exchange rate: halving d/L at fixed params ≈ 2.69x params


def ipm(D: Design):
    """Equivalent-parameter multipliers per skill -> predicted mean of the 8 targets relative to Qwen3.5-4B."""
    n0 = PARENT.n_nonemb() + 0.5 * PARENT.n_emb()
    # knowledge params: dense + experts/1.3 (MoE capacity, Physics of LMs 3.3) + memory values/1.3 (Memory Layers at Scale:
    # beats MoE at matched params -> at least MoE efficiency); reasoning params: sqrt(active x total) for MoE (archdb α≈0.5),
    # memory layers add no reasoning
    dense_part = D.n_att * D.p_att() + D.n_gdn * D.p_gdn() + 0.5 * D.n_emb()
    ffn_tot = (D.L - D.mem) * D.ffn_total()
    ffn_act = (D.L - D.mem) * D.ffn_active()
    n_know = dense_part + (ffn_tot / 1.3 if D.E else ffn_tot) + D.mem * D.p_mem() / 1.3
    n_reason = dense_part + (math.sqrt(ffn_act * ffn_tot) if D.E else ffn_tot)
    n = n_reason
    aspect = max(D.d / D.L, ASPECT_MIN)
    m_depth = (ASPECT_REF / aspect) ** DEPTH_EXP / (ASPECT_REF / max(PARENT.d / PARENT.L, ASPECT_MIN)) ** DEPTH_EXP
    lnK, lnP = math.log(min(D.K, 4)), math.log(D.P)
    loopx = 1 + 0.1 * math.log(D.K / 4) if D.K > 4 else 1.0
    m_loop_R = (1 + 0.9 * 1.08 * lnK) * loopx       # Ouro / Saunshi: loops ≈ depth for reasoning
    m_loop_K = (1 + 0.9 * 0.36 * lnK) * loopx       # knowledge manipulation only, storage unchanged
    m_par_R, m_par_K = 1 + 0.39 * lnP, 1 + 0.33 * lnP  # ParScale Eq. 5
    # weight precision: Physics of LMs 3.3 - int8 keeps 2 bits/param, int4 drops capacity to 0.7 bits/param (0.35x);
    # applied in full to knowledge and as half the log-penalty to reasoning (computation, not storage)
    cap_K = 0.35 if D.wbits == 4 else 1.0
    cap_R = 0.35 ** 0.5 if D.wbits == 4 else 1.0
    dK = math.log10(n_know * cap_K / n0) + math.log10(m_loop_K * m_par_K)    # knowledge: storage-bound, no depth term
    dR = math.log10(n * cap_R / n0) + math.log10(m_depth * m_loop_R * m_par_R)
    dI = math.log10(n * cap_R / n0) + 0.5 * math.log10(m_depth * m_loop_R * m_par_R)
    q = Q_PARENT + W_K * SLOPE_K * dK + W_R * SLOPE_R * dR + W_I * SLOPE_I * dI
    return dict(q=q, knowledge_gbit=2 * n_know * cap_K / 1e9, m_depth=m_depth, m_loop=m_loop_R, m_par=m_par_R, dK=dK, dR=dR)


# ------------------------------------------------------------------ search
SPACE = dict(d=list(range(512, 6145, 128)), L=list(range(8, 97, 2)), k_attn=[2, 3, 4, 6], nq=[4, 8, 16, 32], nkv=[1, 2, 4, 8], hd=[128, 256],
             nv=[4, 8, 16, 32, 48, 64], dffr=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0], vocab=[65536, 98304, 151936, 248320],
             tied=[True, False], wbits=[8, 4], P=[1, 2, 4, 8, 16], K=[1, 2, 3, 4, 6, 8], k=[0, 1, 3, 5, 7], b=[1, 2, 4, 8],
             E=[0, 0, 8, 16, 32, 64, 128], topk=[1, 2, 4, 8], der=[0.25, 0.5, 1.0, 2.0], mem=[0, 0, 1, 2, 4], memM=[2 ** 18, 2 ** 20, 2 ** 22])


def mk(g):
    nkv = min(g["nkv"], g["nq"])
    dff = max(256, int(round(g["d"] * g["dffr"] / 128)) * 128)
    E = g["E"]
    topk = min(g["topk"], E) if E else 0
    de = max(128, int(round(g["d"] * g["der"] / 128)) * 128) if E else 0
    mem = min(g["mem"], g["L"] // 4)
    return Design(d=g["d"], L=g["L"], k_attn=g["k_attn"], nq=g["nq"], nkv=nkv, hd=g["hd"], nv=g["nv"], dff=dff, vocab=g["vocab"],
                  tied=g["tied"], wbits=g["wbits"], P=g["P"], K=g["K"], k=g["k"], b=g["b"] if g["k"] else 1, E=E, topk=topk, de=de,
                  mem=mem, memM=g["memM"] if mem else 0)


def genes(D):
    return dict(d=D.d, L=D.L, k_attn=D.k_attn, nq=D.nq, nkv=D.nkv, hd=D.hd, nv=D.nv, dffr=min(SPACE["dffr"], key=lambda r: abs(r - D.dff / D.d)),
                vocab=D.vocab, tied=D.tied, wbits=D.wbits, P=D.P, K=D.K, k=D.k, b=D.b, E=D.E, topk=max(D.topk, 1),
                der=min(SPACE["der"], key=lambda r: abs(r - (D.de / D.d if D.de else 1.0))), mem=D.mem, memM=D.memM or 2 ** 20)


def evaluate(D, stack):
    if D.vram() > 22.0:
        return None
    c = cycle(D, stack)
    q = ipm(D)
    return dict(**dataclasses.asdict(D), **{k: v for k, v in c.items() if k != "time_share"}, **{"share_" + k: v for k, v in c["time_share"].items()},
                q=q["q"], m_depth=q["m_depth"], m_loop=q["m_loop"], m_par=q["m_par"], N=D.n_nonemb(), vram=D.vram(),
                N_active=D.n_active(),
                balance=min(c["util_dram"] / 0.95, c["util_tensor"] / EFF["tc"]),
                balance3=min(c["util_dram"] / 0.95, c["util_tensor"] / EFF["tc"], c["util_cuda"] / EFF["cuda"]))


ROBUST = False


def search(minutes=20, stack="mega", seed=0, speeds=(194, 393, 600, 800), tag=""):
    import pandas as pd
    rng = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    seen, rows = set(), []
    t0 = time.time()

    def add(D):
        if D in seen:
            return
        seen.add(D)
        r = evaluate(D, stack)
        if r:
            rows.append(r)

    add(PARENT)
    for _ in range(20000):
        add(mk({k: rng.choice(v) for k, v in SPACE.items()}))
    gen = 0
    while time.time() - t0 < minutes * 60:
        df = pd.DataFrame(rows)
        # parents: Pareto front of (tok/s, q) plus the best-balanced designs at each speed target
        d2 = df.sort_values(["tok_s", "q"], ascending=False)
        best, front = -1e9, []
        for i, q in zip(d2.index, d2.q.values):
            if q > best:
                front.append(i)
                best = q
        bal = [df[df.tok_s >= s].sort_values("q", ascending=False).head(30).index.tolist() for s in speeds]
        pool = df.loc[sorted(set(front) | {i for b in bal for i in b})]
        par = [Design(**{f: (bool(r[f]) if f == "tied" else int(r[f])) for f in dataclasses.asdict(PARENT)}) for _, r in pool.iterrows()]
        for _ in range(4000):
            g = genes(rng.choice(par))
            for key in rng.sample(list(SPACE), rng.choice([1, 1, 2, 3])):
                vals = SPACE[key]
                if key in ("tied",) or isinstance(vals[0], bool):
                    g[key] = rng.choice(vals)
                else:
                    i = vals.index(g[key]) if g[key] in vals else 0
                    g[key] = vals[max(0, min(len(vals) - 1, i + rng.choice([-2, -1, 1, 2])))]
            add(mk(g))
        gen += 1
        if gen % 5 == 0:
            print(json.dumps(dict(gen=gen, t=round(time.time() - t0), evaluated=len(seen), front=len(front))), flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"archive_{stack}{tag}.parquet")
    d2 = df.sort_values(["tok_s", "q"], ascending=False)
    best, front = -1e9, []
    for i, q in zip(d2.index, d2.q.values):
        if q > best:
            front.append(i)
            best = q
    fr = df.loc[front].sort_values("tok_s")
    fr.to_json(OUT / f"front_{stack}{tag}.json", orient="records", indent=1)
    col = "tok_s_p10" if ROBUST and "tok_s_p10" in df else "tok_s"     # robust: the p10 of the measured error distribution
    picks = {s: df[df[col] >= s].sort_values("q", ascending=False).iloc[0].to_dict() for s in speeds}
    (OUT / f"picks_{stack}{tag}.json").write_text(json.dumps(picks, indent=1, default=float))
    print(f"\n{stack}: {len(seen)} designs, front {len(fr)}")
    show(picks, stack)
    return df


def show(picks, stack):
    cols = ["tok_s", "q", "R", "tpc", "util_dram", "util_tensor", "util_cuda", "power_w", "clk", "share_dram", "share_tensor", "share_cuda", "share_issue",
            "share_latency", "N", "N_active", "vram", "d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied", "wbits", "P", "K", "k", "b",
            "E", "topk", "de", "mem", "memM"]
    for s, r in picks.items():
        print(f"\n>= {s} tok/s ({stack}):", {c: (round(r[c], 3) if isinstance(r[c], float) else r[c]) for c in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "search", "explain"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--stack", default="mega", choices=list(STACKS))
    ap.add_argument("--loop-kv", default="per_loop", choices=["per_loop", "shared"], help="v2: loop-stage KV / GDN state")
    ap.add_argument("--temp", type=float, default=0.0, help="v2: sampling temperature of the acceptance curve")
    ap.add_argument("--tag", default="", help="output name suffix (archive/front/picks_<stack><tag>)")
    ap.add_argument("--robust", action="store_true", help="v2: speed targets on the p10 tok/s (measured runtime + acceptance error)")
    a = ap.parse_args()
    import rtmodel as _rt
    _rt.LOOP_KV, _rt.TEMPERATURE = a.loop_kv, a.temp
    global ROBUST
    ROBUST = a.robust
    if a.cmd == "calibrate":
        calibrate()
    elif a.cmd == "search":
        search(a.minutes, a.stack, tag=a.tag)
    else:
        D = Design(**json.loads(a.arg))
        for st in ("current", "mega"):
            print(st, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in cycle(D, st).items()}))
        print("ipm", json.dumps({k: round(v, 3) for k, v in ipm(D).items()}))


if __name__ == "__main__":
    main()
