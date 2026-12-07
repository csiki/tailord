"""Kernel-level runtime model v2 for today's decode runner on the RTX 3090 Ti (2026-11-19).

The op-level model (`opmodel.py`, stack `current`) predicts a decode cycle from per-stage roofline terms with two global
constants. This module predicts the same cycle kernel by kernel, with switchable upgrades so each can be ablated:

  kernels   explicit launch list of the runner (per layer: in_proj, mixer, out_proj, gate_up, down; LM head, sampling;
            MTP drafts) with exact shapes, bytes, FLOPs and rows                                    (structure)
  family    per-kernel-family DRAM efficiency eta_f and latency floor t0_f, fitted on captures     (KernelSight tier B)
  additive  t = t0_f + work / rate_f instead of max(t0, work / rate)  (latency + bandwidth, Little's law)
  waves     CTA count from the GEMV config heuristic -> waves and SMs in use; bandwidth limited to n_SM x per-SM rate,
            tail wave counted                                                                      (Habitat / WaveTune / NeuSight)
  mixer     GDN recurrence and decode attention from fitted per-family models of (heads, rows, context, CTAs)
  resid     bounded gradient-boosted residual per kernel (log ratio clipped to +-35 %)             (HYMELL / DNNPerf-style corrector)

Fitting uses only training captures (real Qwen3.5 checkpoints, pilot variants, the op-best); held-out = data/gpuviz/rt_*.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "data/hwopt/rt/rtmodel_params.json"
BW = 930e9
SMS = 84
EPW8 = 4                          # int8 elements per 32-bit word
DRAFT_HEAD_IDS = 98304            # MTP draft head: ids < 98304, 2-bit packed (bytes = ids * d / 4)
FAMS = ["gemv_cc", "gemv_ccB", "gemv_tc", "gdn", "attn", "attn_reduce", "lm_head", "draft_head", "small", "router",
        "moe_gemv_up", "moe_gemv_down", "moe_mma_up", "moe_mma_down"]
MOE_FAMS = ("moe_gemv_up", "moe_gemv_down", "moe_mma_up", "moe_mma_down")
GEMV_FAMS = ("gemv_cc", "gemv_ccB", "gemv_tc", "lm_head", "draft_head")
CRATE0 = dict(gemv_cc=28.0, gemv_ccB=28.0, gemv_tc=63.0, lm_head=63.0, draft_head=28.0)   # TFLOP/s defaults (CUDA-core dot, 45 % mma)


@dataclasses.dataclass
class Dims:
    d: int
    nq: int
    nkv: int
    hd: int
    nv: int
    nk: int
    dff: int
    vocab: int
    layer_types: list            # "attn" / "gdn" per layer
    tied: bool = False
    E: int = 0                   # MoE: experts, top-k, expert width, shared-expert width (0 = dense FFN)
    topk: int = 0
    de: int = 0
    ds: int = 0

    @staticmethod
    def from_design(D) -> "Dims":
        return Dims(d=D.d, nq=D.nq, nkv=D.nkv, hd=D.hd, nv=D.nv, nk=max(1, D.nv // 2), dff=D.dff, vocab=D.vocab, tied=D.tied,
                    layer_types=["attn" if (i + 1) % D.k_attn == 0 else "gdn" for i in range(D.L)],
                    E=D.E, topk=D.topk, de=D.de, ds=D.de if D.E else 0)


@dataclasses.dataclass
class K:
    op: str
    fam: str
    N: int = 0
    Kd: int = 0
    B: int = 1                    # activation rows
    bytes: float = 0.0
    flops: float = 0.0
    ncta: int = 0
    heads: int = 0
    ctx: int = 0
    norm: bool = False


# ------------------------------------------------------------------ GEMV config -> CTAs (mirrors oops/kernels/gemv.py)
@functools.lru_cache(maxsize=200000)
def gemv_cfg(N: int, Kd: int, B: int, norm: bool):
    from oops.kernels.gemv import default_config
    cfg = default_config("int8", N, Kd, B=B, rmsnorm=norm, wa3=True)
    mma = cfg["MMA"]
    R, V, nw = cfg["R"], cfg["V"], cfg["num_warps"]
    TR, TC = (8, 4) if mma else (cfg["TR"], cfg["TC"])
    wa = mma and bool(cfg.get("WA", 0))
    wk = int(cfg.get("WK", 1)) if wa else 1
    BN, CW = R * TR * (nw // wk) * (2 if wa else 1), V * TC * wk
    words = Kd // EPW8
    ntile = -(-N // BN)
    KT = max(1, words // CW)
    split = min(cfg["SPLIT_K"], KT)
    tps = -(-KT // split)
    split = -(-KT // tps)
    hn = -(-B // 8) if B > 8 else 1
    return ("gemv_tc" if mma else ("gemv_cc" if B == 1 else "gemv_ccB")), hn * ntile * split


def gemv(op, N, Kd, B, norm=False, fam=None):
    f, ncta = gemv_cfg(N, Kd, B, norm)
    return K(op=op, fam=fam or f, N=N, Kd=Kd, B=B, bytes=N * Kd + 4 * N, flops=2.0 * B * N * Kd, ncta=ncta, norm=norm)


# ------------------------------------------------------------------ launch list of the fast runner
MOE_RHO = 1.0          # routing correlation: union = k + rho * (independent union - k); random weights ~1, real 35B ~0.6


MOE_GROUPS = 1   # independent row groups (streams x loop stages; gap 4: different contexts route ~independently)


def moe_union(E, k, rows, rho=None, groups=None):
    """Expected distinct experts over `rows` rows: `groups` independent groups of rows / groups correlated rows each
    (rho = 1 independent, 0 identical; drafts of one context: rho ~ 0.6, 35B routing log)."""
    rho = MOE_RHO if rho is None else rho
    G = max(1, min(rows, MOE_GROUPS if groups is None else groups))
    r = rows / G
    u = k + rho * (E * (1 - (1 - k / E) ** r) - k) if r > 1 else k * r
    return E * (1 - (1 - min(u, E) / E) ** G)


def moe_block(pfx: str, dm: Dims, r: int, wb: float = 1.0):
    """MoE FFN of the runner (fast_moe graph path): add+RMSNorm, fp16 router (E + shared gate), top-k union, grouped
    expert GEMVs over the union slots + the shared expert (slot 0), combine. r = rows through the layer."""
    d, de, ds = dm.d, dm.de, dm.ds or dm.de
    u = moe_union(dm.E, dm.topk, r)
    slots = u + 1
    fam = "moe_mma" if r > 1 else "moe_gemv"
    eb_up, eb_dn = 2 * de * d * wb, d * de * wb
    out = [K(pfx + "moe_norm", "small", B=r), K(pfx + "router", "router", N=dm.E + 1, Kd=d, B=r, bytes=2 * (dm.E + 1) * d,
                                                 flops=2.0 * r * (dm.E + 1) * d, ncta=0),
           K(pfx + "topk", "small", B=r, N=dm.E),
           K(pfx + "moe_up", fam + "_up", N=int(round(slots * 2 * de)), Kd=d, B=r, bytes=u * eb_up + 2 * ds * d * wb,
             flops=2.0 * r * (dm.topk + 1) * 2 * de * d, heads=int(round(slots))),
           K(pfx + "moe_down", fam + "_down", N=d, Kd=int(round(slots * de)), B=r, bytes=u * eb_dn + d * ds * wb,
             flops=2.0 * r * (dm.topk + 1) * de * d, heads=int(round(slots))),
           K(pfx + "combine", "small", B=r, N=int(round(slots)), bytes=2 * slots * r * d)]
    return out


def kernels(dm: Dims, sc: str = "plain", ctx: int = 4096, k: int | None = None, rows_main: int | None = None, head_rows: int | None = None,
            streams: int = 1):
    """Launch list of one decode cycle: sc = 'plain' (1 row) or 'k3' (verify k+1 rows, then k MTP drafts).
    rows_main overrides the rows through every layer (drafts x streams x loops); streams multiply KV / GDN state traffic."""
    if k is None:
        k = 0 if sc == "plain" else int(sc[1:])
    rows = 1 if sc == "plain" else k + 1
    hrows = head_rows or rows
    rows = rows_main or rows
    d = dm.d
    gin = 2 * dm.nk * 128 + 2 * dm.nv * 128 + 2 * dm.nv
    ain = 2 * dm.nq * dm.hd + 2 * dm.nkv * dm.hd
    out = [K("embed", "small", bytes=2 * d * rows)]

    def attn_block(pfx, r):
        L_ = [gemv(f"{pfx}in_proj", ain, d, r, norm=True)]
        L_.append(K(f"{pfx}attn", "attn", B=r, heads=dm.nkv, ctx=ctx, bytes=2 * dm.nkv * dm.hd * ctx * 2 * (streams if pfx[0] == "L" else 1),
                    flops=4.0 * dm.nq * dm.hd * ctx * r, N=dm.nq, Kd=dm.hd))
        L_.append(K(f"{pfx}attn_reduce", "attn_reduce", B=r, heads=dm.nq, bytes=0))
        L_.append(gemv(f"{pfx}out_proj", d, dm.nq * dm.hd, r))
        return L_

    for i, t in enumerate(dm.layer_types):
        if t == "attn":
            out += attn_block(f"L{i}.", rows)
        else:
            out.append(gemv(f"L{i}.in_proj", gin, d, rows, norm=True))
            out.append(K(f"L{i}.gdn", "gdn", B=rows, heads=dm.nv, bytes=2 * dm.nv * 128 * 128 * 4 * streams,
                         flops=8.0 * dm.nv * 128 * 128 * rows, N=dm.nv))
            out.append(gemv(f"L{i}.out_proj", d, dm.nv * 128, rows))
        if dm.E:
            out += moe_block(f"L{i}.", dm, rows)
        else:
            out.append(gemv(f"L{i}.gate_up", 2 * dm.dff, d, rows, norm=True))
            out.append(gemv(f"L{i}.down", d, dm.dff, rows))
    out.append(gemv("lm_head", dm.vocab, d, hrows, norm=True, fam="lm_head"))
    out.append(K("sample", "small", B=hrows, N=dm.vocab, bytes=2 * dm.vocab * hrows))
    if sc == "plain":
        out.append(K("finalize", "small"))
        return out
    out.append(K("verify", "small", B=hrows))
    dh = min(DRAFT_HEAD_IDS, dm.vocab)
    for j in range(1, k + 1):
        r = hrows if j == 1 else 1
        p = "mtp." if j == 1 else f"mtp{j}."
        out.append(K(p + "prep", "small", B=r))
        out.append(gemv(p + "fc", d, 2 * d, r))
        out += attn_block(p, r)
        if j == 1:
            out += [K("mtp.gather", "small"), K("mtp.gather", "small")]
        if dm.E:
            out += moe_block(p, dm, 1)
        else:
            out.append(gemv(p + "gate_up", 2 * dm.dff, d, 1, norm=True))
            out.append(gemv(p + "down", d, dm.dff, 1))
        g = gemv(f"mtp{j}.lm_head", dh, d, 1, norm=True, fam="draft_head")
        g.bytes = dh * d / 4 + 4 * dh
        out.append(g)
        out.append(K(f"mtp{j}.sample", "small", N=dh, bytes=2 * dh))
        out.append(K(f"mtp{j}.finalize", "small"))
    # the first draft's attention block runs on all verified rows, its out_proj and later ops on the gathered row
    for x in out:
        if x.op == "mtp.out_proj":
            x.B, x.flops = 1, 2.0 * x.N * x.Kd
            x.fam, x.ncta = gemv_cfg(x.N, x.Kd, 1, False)
    return out


# ------------------------------------------------------------------ per-kernel time
FEATURES = ["kernels", "family", "additive", "waves", "mixer", "resid"]
BASE = dict(eff=0.905, t0=7.25)          # opmodel `current` calibration: global DRAM efficiency, per-kernel floor (us)


def n_sm(x: K, P: dict):
    """SMs that receive at least one CTA (CTAs per SM from the family's typical occupancy)."""
    cps = P.get("cps", {}).get(x.fam, 4)
    return min(SMS, max(1, x.ncta)) if x.ncta else SMS, cps


def k_time(x: K, feats: set, P: dict) -> float:
    """Predicted kernel time in microseconds."""
    tab = P["fam_add"] if "additive" in feats else P["fam"]
    f = tab.get(x.fam) if "family" in feats else None
    eff, t0 = (f["eff"], f["t0"]) if f else (BASE["eff"], BASE["t0"])
    if x.fam == "small" and "family" in feats:
        s = P["small"].get(x.op.split(".")[-1], P["small"]["_default"])
        return s["a"] + s.get("b", 0.0) * x.bytes / 1e6
    byt = x.bytes
    rate = eff * BW
    crate = P.get("crate_fam_add" if "additive" in feats else "crate_fam", {}).get(x.fam, CRATE0.get(x.fam, 63.0)) if "family" in feats else 63.0
    t_tc = x.flops / (crate * 1e12) if x.fam in GEMV_FAMS else 0.0
    if "waves" in feats and x.ncta and x.fam in P.get("wv", {}):
        w = P["wv"][x.fam]
        rate, t0 = w["eff"] * BW, max(0.8, w["t0"] + w.get("s", 0.0) * math.log2(max(byt, 1e4) / 1e6))  # size-dependent floor
        rate *= min(1.0, x.ncta / SMS) ** w["alpha"]                     # under-filled grid: fewer SMs pull bytes
        waves = x.ncta / (SMS * P["cps"].get(x.fam, 4))
        if waves > 1:                                                    # partial last wave
            rate *= 1 - w["beta"] * (1 - waves / math.ceil(waves))
    if "mixer" in feats and x.fam in MOE_FAMS and x.fam in P.get("moe", {}):
        c = P["moe"][x.fam]                          # MoE grouped GEMV: floor + per-MB + per-slot + per-row
        return float(max(0.5, np.dot(c, moe_feats(x))))
    if "mixer" in feats and x.fam in P.get("mixer", {}):
        c = P["mixer"][x.fam]
        return float(max(0.5, np.dot(c, mixer_feats(x))))
    t_mem = byt / rate * 1e6
    t_work = max(t_mem, t_tc * 1e6)
    if "additive" in feats:
        t = t0 + t_work
    else:
        t = max(t0, t_work)
    return t


def predict(dm: Dims, sc="plain", ctx=4096, feats=frozenset(FEATURES), P=None, resid=None, return_kernels=False):
    P = P or load_params()
    ks = kernels(dm, sc, ctx)
    ts = np.array([k_time(x, feats, P) for x in ks])
    if "resid" in feats and resid is not None:
        ts = ts * np.exp(np.clip(resid.predict(feature_matrix(ks)), -0.3, 0.3))
    if return_kernels:
        return ts.sum() / 1e3, ks, ts
    return ts.sum() / 1e3


def moe_feats(x: K):
    return [1.0, x.bytes / 1e6, x.heads, x.B, x.flops / 1e9]


def mixer_feats(x: K):
    """Linear features of the mixer kernels (fitted coefficients in P['mixer'])."""
    if x.fam == "gdn":         # per value head: state tile read/write + recurrence per row; grid of heads x V-blocks
        return [1.0, x.heads, x.heads * x.B, x.B, x.bytes / 1e6]
    if x.fam == "attn":        # KV stream, q.K/p.V work, rows per kv head (G x T), kv-head count
        return [1.0, x.bytes / 1e6, x.flops / 1e9, x.B * x.N / max(1, x.heads), x.heads]
    return [1.0, x.heads * x.B, x.heads, 0.0, 0.0]


def feature_matrix(ks):
    fi = {f: i for i, f in enumerate(FAMS)}
    return np.array([[fi.get(x.fam, len(FAMS)), math.log1p(x.bytes), math.log1p(x.flops), math.log1p(x.N), math.log1p(x.Kd), x.B,
                      math.log1p(x.ncta), x.heads, math.log1p(x.ctx), (x.Kd // EPW8) % 512 if x.Kd else 0, x.N % 256 if x.N else 0,
                      int(x.norm)] for x in ks], dtype=float)


def load_params():
    return json.loads(PARAMS.read_text())


# ------------------------------------------------------------------ op-model stack "v2": the search's view of a design
def _gemv_rows(x: K, R: int, P: dict, feats, clk: float = 1.0):
    """Weight GEMM at R rows: calibrated kernel model up to 8 rows, measured eta(R) table above (Tier B)."""
    if R <= 8 or ("eta_R" not in P and "rows3" not in P):
        return k_time(x, feats, P)
    if "rows3" in P:                      # shape-aware: floor + per-MB + per-1k (64 x 256) tiles, coefficients interpolated in log R
        Rs = sorted(int(r) for r in P["rows3"])
        C = np.array([P["rows3"][str(r)] for r in Rs])
        c = [float(np.interp(np.log(R), np.log(Rs), C[:, j])) for j in range(3)]
        t = c[0] + c[1] * x.bytes / 1e6 + c[2] * math.ceil(x.N / 64) * math.ceil(x.Kd / 256) / 1e3
        return max(t, x.bytes / (0.95 * BW) * 1e6, x.flops / (0.77 * 141e12 * clk) * 1e6)     # physical bounds
    Rs = sorted(int(r) for r in P["eta_R"])
    bw = float(np.exp(np.interp(np.log(R), np.log(Rs), np.log([P["eta_R"][str(r)] for r in Rs]))))
    return P["eta_t0"] + x.bytes / bw * 1e6


def _moe_rows(x: K, P: dict, feats):
    """MoE expert GEMVs at > 8 rows (sparse slots of <= 8 rows, bench_moe_rows layout): measured per-R table if fitted,
    else the <= 8-row model with the slot count grown by the row chunks; never below the byte / mma bound."""
    t = None
    if "moe_rows" in P:
        Rs = sorted(int(r) for r in P["moe_rows"])
        C = np.array([P["moe_rows"][str(r)] for r in Rs])
        c = [float(np.interp(np.log(x.B), np.log(Rs), C[:, j])) for j in range(C.shape[1])]
        t = c[0] + c[1] * x.bytes / 1e6 + c[2] * x.heads
    if t is None:
        t = k_time(x, feats, P) * math.ceil(x.B / 8)
    return max(t, x.bytes / (0.95 * BW) * 1e6, x.flops / (0.77 * 141e12) * 1e6)


def cycle_v2(D, P=None, feats=frozenset(FEATURES[:5])):
    """Decode cycle of an op-model Design on today's kernels, kernel by kernel. Streams (P), loops (K), trees (b) set the
    rows per weight pass; MoE FFNs stream the expert union; product-key memory layers use their measured cost; int4
    scales bytes (uncalibrated). Returns the same keys as opmodel.cycle."""
    import opmodel as om
    global MOE_RHO
    P = P or load_params()
    rho_s = P.get("moe_rho_search", 0.6)          # real routing is correlated (35B captures: union ~0.6 of independent extra)
    R = D.rows_spec * D.P * D.K
    dm = Dims.from_design(D)
    sc = "k3" if D.k else "plain"
    global MOE_GROUPS
    rho0, MOE_RHO = MOE_RHO, rho_s
    g0, MOE_GROUPS = MOE_GROUPS, D.P * D.K       # streams and loop stages: independent routing groups (rho_loop = 1)
    try:
        ks = kernels(dm, sc, D.ctx, k=max(D.k, 1), rows_main=R, head_rows=D.rows_spec, streams=D.P * (D.K if LOOP_KV == "per_loop" else 1))
    finally:
        MOE_RHO, MOE_GROUPS = rho0, g0
    mem_layers = set(round((j + 0.5) * D.L / D.mem) for j in range(D.mem)) if D.mem else set()
    wb = D.wbits / 8
    import copy
    ks0, clk = ks, 1.0
    for _ in range(6):
        ks = copy.deepcopy(ks0)
        tot_t, tot_b, tot_tc, tot_cu = _cycle_sum(D, ks, R, P, feats, mem_layers, wb, clk)
        p_d = om.POWER["dram_w_per_gbs"] * tot_b / tot_t / 1e9
        p_t = om.POWER["tc_w_per_tflops"] * tot_tc / tot_t / 1e12
        pw = om.POWER["idle"] + p_d + p_t - om.POWER["overlap"] * min(p_d, p_t) + om.POWER["cuda_w_per_tflops"] * tot_cu / tot_t / 1e12
        if pw <= om.POWER["limit"] + 1:
            break
        clk *= max(0.5, (om.POWER["limit"] - om.POWER["idle"]) / (pw - om.POWER["idle"]))
    tot_t += group_corr_us(D, R, rho_s) * 1e-6     # grouped-cycle correction (gap 1, fitted on calibration harness runs)
    ha, hb = P.get("host", (11.5, 0.0027))       # host gap per cycle (gap 8, 2026-11-21: 197 capture runs, wall vs GPU)
    tot_t = tot_t * (1 + hb) + ha * 1e-6
    tpc = tokens_per_cycle(D.k, D.b, TEMPERATURE)
    bias, sig = runtime_sigma(D, R)
    sig = math.sqrt(sig ** 2 + tpc_cv(D.k, TEMPERATURE) ** 2)
    tok_p10 = tpc / (tot_t / math.exp(bias)) * math.exp(-1.2816 * sig)
    return dict(cycle_us=tot_t * 1e6, tok_s=tpc / tot_t, tpc=tpc, tok_s_p10=tok_p10, sig_log=sig, R=R, state_resident=False, util_dram=tot_b / tot_t / om.HW["dram"],
                util_tensor=tot_tc / tot_t / om.HW["tc"], util_cuda=tot_cu / tot_t / om.HW["cuda"], power_w=pw, clk=clk,
                time_share={"dram": 1.0, "tensor": 0.0, "cuda": 0.0, "issue": 0.0, "latency": 0.0}, bytes_gb=tot_b / 1e9)


LOOP_KV = "per_loop"      # "per_loop": every loop stage its own KV / GDN state (Inkling-2-mini); "shared": PLT-style
TEMPERATURE = 0.0          # sampling temperature for the acceptance curve
_ACC = None
_ACC_M = None
ACC_MODEL = None       # parent whose measured MTP acceptance curve to use ("0.8B" / "2B" / "4B"); None / unmeasured: pooled
_CORR = None


def group_corr_us(D, R, rho=1.0):
    """Gap 1 step-level terms (scripts/hwopt/rt_group_corr.py): dense row-GEMM path at R > 8 (unfused epilogues, wide
    GEMMs) and MoE expert-union growth beyond the R <= 4 captures (rows <= 8)."""
    global _CORR
    if _CORR is None:
        f = PARAMS.parent / "group_corr.json"
        _CORR = json.loads(f.read_text())["coef"] if f.exists() else [0.0, 0.0, 0.0]
    c1, c3 = _CORR[:2]
    c4 = _CORR[2] if len(_CORR) > 2 else 0.0
    t = 0.0
    if R > 8 and c4:                                   # GDN state passes beyond the 8-row chunk (wide GDN at R = 32)
        T_ = max(1, D.rows_spec)
        Gs, Rg = (D.P * D.K, T_) if LOOP_KV == "per_loop" else (D.P, D.K * T_)
        t += c4 * (D.L - D.L // D.k_attn) * D.nv * Gs * math.ceil(Rg / 8) / 1e4
    if D.E:
        E, k = D.E, max(1, D.topk)
        rr = 2 + rho * (min(R, 8) - 2) if R > 2 else R
        t += c3 * D.L * E * ((1 - k / E) ** 2 - (1 - k / E) ** rr) / 10
    elif R > 8:
        t += c1 * D.L * R * (D.d + D.dff) / 1e6
    return t * 1e3


def tokens_per_cycle(k, b=1, T=0.0):
    """Expected tokens per MTP cycle: measured per-depth acceptance (gap 3, data/hwopt/acc/acc_fit.json, pooled over the
    Qwen3.5/3.6 checkpoints at temperature T); fallback: the old prior p = 0.71 per level."""
    global _ACC, _ACC_M
    if _ACC is None:
        f = PARAMS.parent.parent / "acc" / "acc_fit.json"
        J = json.loads(f.read_text()) if f.exists() else {}
        _ACC = J.get("pooled", {})
        _ACC_M = {}
        for key, c in J.get("curves", {}).items():               # per measured model; depth > 5 too noisy: hold
            c = list(c[:5])
            _ACC_M[key] = c + [min(c[-2:])] * 3
    cur = None
    if ACC_MODEL:                                               # per-parent curve (2026-12-03): pooled over-predicts
        cur = _ACC_M.get(f"{ACC_MODEL}|{float(T)}")             # the 0.8B at k >= 2 by 15 % (weak deep MTP drafts)
    cur = cur or _ACC.get(str(float(T)), {}).get("curve")
    if not cur or b != 1:
        pb = 1 - (1 - 0.71) ** (b ** 0.35)
        return sum(pb ** i for i in range(k + 1))
    out, c = 1.0, 1.0
    for i in range(k):
        c *= cur[min(i, len(cur) - 1)]
        out += c
    return out


_UNC = None


def _unc():
    global _UNC
    if _UNC is None:
        f = PARAMS.parent.parent / "q3" / "uncertainty.json"
        _UNC = json.loads(f.read_text()) if f.exists() else {}
    return _UNC


def runtime_sigma(D, R):
    """(bias, sigma) of log(predicted / measured cycle) for the design's regime (held-out residuals, uncertainty.py)."""
    u = _unc().get("runtime", {})
    if D.P * D.K > 1:
        reg = "grouped_R>8" if R > 8 else "grouped_R<=8"
    else:
        reg = "step_moe" if D.E else "step_dense"
    r = u.get(reg)
    return (r["bias"], r["sd"]) if r else (0.0, 0.05)


def tpc_cv(k, T=0.0):
    """Spread of tokens per cycle across checkpoints (acceptance of an untrained design is not known better)."""
    if not k:
        return 0.0
    t = _unc().get("tpc", {}).get(f"T{float(T)}_k{k}")
    return t["cv_models"] if t else 0.1 * k ** 0.5


def mem_layer_us(D, R, P):
    """Product-key memory layer (oops/kernels/pkm.py, H = 4, sub-key dim 256, top-32): a + b * key MB + c * R * d / 1e3
    (scripts: memory_layer_bench.py over d 896-3072, slots 2^18-2^22, rows 1-64; LOSO 7.9 %, old constant 22.7 %)."""
    a, b, c = P.get("mem", (105.0, 1.724, 0.813))
    H, dk = 4, 256
    S = math.isqrt(max(1, D.memM))
    key_mb = (H * 2 * dk * D.d * 2 + 2 * H * S * dk * 2) / 1e6
    return a + b * key_mb + c * R * D.d / 1e3


def _cycle_sum(D, ks, R, P, feats, mem_layers, wb, clk):
    tot_t = tot_b = tot_tc = tot_cu = 0.0
    for x in ks:
        layer = int(x.op[1:].split(".")[0]) if x.op.startswith("L") else -1
        ffn_op = x.op.rsplit(".", 1)[-1] in ("gate_up", "down", "moe_norm", "router", "topk", "moe_up", "moe_down", "combine")
        if layer in mem_layers and ffn_op:
            if x.op.endswith(("gate_up", "moe_up")):
                tot_t += mem_layer_us(D, R, P)      # product-key memory layer (gap 6 fit, 4 shapes x 7 rows)
            continue
        if x.fam in MOE_FAMS:
            x.bytes *= wb
            t = _moe_rows(x, P, feats) if x.B > 8 else k_time(x, feats, P)
        elif x.fam in GEMV_FAMS:
            x.bytes *= wb
            t = _gemv_rows(x, R if layer >= 0 else x.B, P, feats, clk)
        else:
            t = k_time(x, feats, P)
        tot_t += t
        tot_b += x.bytes
        tot_tc += x.flops if x.fam in GEMV_FAMS else 0.0
        tot_cu += x.flops if x.fam in ("gdn",) else 0.0
    return tot_t * 1e-6, tot_b, tot_tc, tot_cu
