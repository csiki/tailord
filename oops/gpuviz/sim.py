"""Predictive model of kernel execution on the RTX 3090 Ti (no measured timing as input).

Inputs per kernel launch: grid, block, registers, shared memory (-> occupancy), DRAM bytes, FLOPs, and for Triton
kernels the SASS-derived per-CTA warp-instruction counts per pipe and the bytes each CTA keeps in flight per loop
iteration. Output: kernel start/end and a per-CTA placement (SM, start, end) that the visualiser can animate.

Model (wave-level fluid model, all CTAs of a launch are statistically identical):
  slots S = 84 x CTAs/SM; CTAs are dispatched in the measured order (SM 0, 2, ..., 82, 1, 3, ..., 83; refilled as
  slots free up). With `a` CTAs resident (k = a / 84 per SM):
    memory rate per CTA   r = min(inflight / L_mem, R_sm / k)  and  a * r <= B_dram      (Little's law + caps)
    issue time per CTA    t_i = I_cta * k / (4 SMSP * f * eta_issue)  (resident CTAs share the 4 schedulers)
    pipe time per CTA     t_p = max_pipe(cycles_cta) * k / (4 * f)
    tensor (closed-source GEMM) t_tc = FLOP_cta * k / (2 * 512 FMA/clk * f * eta_tc)
    CTA time  d = t_cta0 + max(t_mem, t_i, t_p, t_tc) + ovl * min(t_mem, max(t_i, t_p))
  waves: floor(N/S) full waves at a = S, then a partial wave at a = N mod S (the tail, with fewer streams);
  kernel = t_launch + sum(waves) + t_drain; next kernel starts after a fixed gap (graph) or after the host has issued
  it (eager: host issue cost h per launch, overlapped with GPU execution).
Global parameters (9) are fitted on ONE scenario (decode plain step) and evaluated held-out on the others.
"""
from __future__ import annotations

import math

import numpy as np

SMS = 84
DISPATCH = [i for i in range(0, SMS, 2)] + [i for i in range(1, SMS, 2)]

PARAMS0 = {
    "L_mem": 700.0,      # ns, loaded DRAM latency seen by a streaming CTA
    "R_sm": 60.0,        # GB/s, max DRAM read rate of one SM (L1/LSU fill path)
    "B_dram": 929.6,     # GB/s, sustained streaming read BW, MEASURED (hw/3090ti dram_vs_ctas plateau) - not fitted
    "t_cta0": 900.0,     # ns, per-CTA fixed latency (index math, first-load latency, epilogue, store)
    "t_launch": 1500.0,  # ns, kernel start-up until the first CTA runs + drain after the last
    "eta_issue": 0.6,    # achieved fraction of 1 warp-instr / SMSP / clk
    "eta_tc": 0.85,      # achieved fraction of dense MMA peak in closed-source GEMMs
    "ovl": 0.3,          # imperfect overlap of memory and compute inside a CTA
    "cpi_dep": 6.0,      # cycles between dependent instructions of one warp (ALU/LSU latency chain)
    "gap": -60.0,        # ns between graph nodes (measured overlap of consecutive nodes)
    "host_us": 4.0,      # µs host issue cost per eager launch (prefill)
    "split": 1,          # loop-structured CTA model (serial prologue/epilogue + overlapped main loop)
    "bench": 1,          # aten GEMM / conv: use the standalone microbenchmark of the exact shapes (shapes.py)
    "cpi_ser": 8.0,      # cycles between dependent instructions in the serial prologue/epilogue (incl. load use)
    "sync_us": 0.0,      # µs of host work between a host sync (D2H copy / stream sync) and the next launch (fitted)
}
FIT_KEYS = ["L_mem", "R_sm", "t_cta0", "t_launch", "eta_issue", "eta_tc", "ovl", "cpi_dep", "cpi_ser"]


def cta_time(L, a, P, f_ghz):
    """Duration (ns) of one CTA of launch L when `a` CTAs of it are resident GPU-wide."""
    k = max(1.0, a / SMS)
    b = (L.get("bytes") or 0.0) / max(1, L["ncta"])
    infl = L.get("inflight_cta") or max(1.0, L["threads"] * 16.0)
    r = min(infl / P["L_mem"], P["R_sm"] / k)            # bytes/ns == GB/s
    if a * r > P["B_dram"]:
        r = P["B_dram"] / a
    t_mem = b / r if b > 0 else 0.0
    ic = L.get("instr_cta") or {}
    pc = L.get("pipes_cta") or {}
    I = sum(ic.values())
    wps = k * L["warps_per_cta"] / 4.0                     # warps per scheduler (SMSP)
    hide = min(1.0, wps / P["cpi_dep"])                    # latency hiding: dependent instr every cpi_dep cycles
    t_i = I * k / (4 * f_ghz * P["eta_issue"] * hide) if I else 0.0
    t_p = (max(pc.values()) * k / (4 * f_ghz)) if (pc and L.get("kid") is not None) else 0.0
    t_tc = 0.0
    if L.get("kid") is None and L.get("flops"):
        t_tc = L["flops"] / max(1, L["ncta"]) * k / (2 * 512 * 2 * f_ghz * P["eta_tc"]) * 2
    if P.get("split") and L.get("instr_loop_cta") is not None and I:
        # loop-structured CTA: only the repeated main loop overlaps with the streamed loads; the prologue and
        # epilogue (q / state setup, reductions, stores) run serially before / after the stream
        fl = L["instr_loop_cta"] / I
        t_rest = (1.0 - fl) * max(t_i * P.get("cpi_ser", P["cpi_dep"]) / P["cpi_dep"] if hide < 1 else t_i, t_p)
        comp = max(fl * t_i, fl * t_p, t_tc)
        # while a CTA is in its prologue/epilogue it does not stream, so the CTAs that do stream share the SM's and
        # the DRAM's bandwidth with fewer others: fixed point on the streaming fraction s of a CTA's lifetime
        s = 1.0
        d = P["t_cta0"] + t_rest + max(t_mem, comp) + P["ovl"] * min(t_mem, comp)
        if b > 0 and t_rest > 0:
            for _ in range(6):
                r = min(infl / P["L_mem"], P["R_sm"] / max(1.0, k * s))
                if a * s * r > P["B_dram"]:
                    r = P["B_dram"] / (a * s)
                t_mem = b / r
                t_st = max(t_mem, comp) + P["ovl"] * min(t_mem, comp)
                d = P["t_cta0"] + t_rest + t_st
                s = max(0.05, t_st / d)
        return d
    comp = max(t_i, t_p, t_tc)
    return P["t_cta0"] + max(t_mem, comp) + P["ovl"] * min(t_mem, comp)


def kernel(L, P, f_ghz):
    """-> (duration ns, list of waves (start offset, duration, n_ctas))."""
    d, waves = _kernel_phys(L, P, f_ghz)
    if P.get("bench") and L.get("kid") is None and L.get("bench_cold_ns") and \
            (P["bench"] == 2 or L.get("aten_op") in ("mm", "bmm", "addmm", "convolution")):
        # closed-source aten kernel with a standalone microbenchmark of its exact shapes (scripts/gpuviz/shapes.py):
        # its measured isolated duration replaces the physics estimate; the waves keep their relative shape
        b = max(200.0, L["bench_cold_ns"] - P.get("bench_off", 0.0))
        c = b / max(d, 1.0)
        return b, [(o * c, dd * c, n) for (o, dd, n) in waves]
    return d, waves


def _kernel_phys(L, P, f_ghz):
    N = L["ncta"]
    S = SMS * L["ctas_per_sm"]
    waves = []
    t = P["t_launch"] * 0.5
    full, rem = divmod(N, S)
    if full:
        d = cta_time(L, S, P, f_ghz)
        for _ in range(full):
            waves.append((t, d, S))
            t += d
    if rem:
        d = cta_time(L, rem, P, f_ghz)
        waves.append((t, d, rem))
        t += d
    return t + P["t_launch"] * 0.5, waves


def simulate(launches, P, f_ghz, eager=False):
    """Predict start/end of every launch in order. Returns list of dicts {t0, t1, waves}."""
    out = []
    t_gpu = 0.0
    t_host = 0.0
    for L in launches:
        dur, waves = kernel(L, P, f_ghz)
        if eager:
            if L.get("sync_before"):   # host blocked on the GPU, then runs Python until the next launch
                t_host = max(t_host, t_gpu) + P.get("sync_us", 0.0) * 1e3
            t_host += P["host_us"] * 1e3
            t0 = max(t_gpu + max(P["gap"], 0.0), t_host)
        else:
            t0 = t_gpu + P["gap"] if out else 0.0
        t1 = t0 + dur
        out.append({"t0": t0, "t1": t1, "waves": waves})
        t_gpu = t1
    return out


def placement(L, pred, max_seg=None):
    """Per-CTA (smid, start, end) for the predicted waves, dispatch order measured on this card."""
    S = SMS * L["ctas_per_sm"]
    sm, s, e = [], [], []
    n = 0
    merged = max_seg is not None and L["ncta"] > max_seg
    for (off, d, cnt) in pred["waves"]:
        if merged and n >= S:  # extra waves of very large grids: extend the first wave's segments
            continue
        for i in range(cnt):
            slot = i % S
            sm.append(DISPATCH[slot % SMS])
            s.append(pred["t0"] + off)
            e.append(pred["t0"] + off + d)
        n += cnt
    if merged:
        e = [pred["t1"] - 200.0] * len(e)
    return np.array(sm, np.uint8), np.array(s), np.array(e)


def fit(launches, f_ghz, eager=False, keys=FIT_KEYS, P0=None, groups=None):
    """Least squares on log kernel durations (each kernel weighted by sqrt of its share of time, so that the
    many tiny kernels and the few big ones both matter)."""
    from scipy.optimize import minimize
    P0 = dict(P0 or PARAMS0)
    meas = np.array([L["dur"] for L in launches], float)
    groups = np.zeros(len(launches), int) if groups is None else np.asarray(groups)
    w = np.zeros(len(launches))
    for g in np.unique(groups):  # every training scenario gets the same total weight
        m = groups == g
        wg = np.sqrt(meas[m] / meas[m].sum())
        w[m] = wg / wg.sum()
    w /= w.sum()
    # physical bounds: L_mem >= the measured idle DRAM latency; R_sm around the measured single-SM read rate
    # (56 GB/s from L2, 59 from DRAM, data/gpuviz/topo) -- without them the fit trades R_sm against L_mem freely
    lo = {"L_mem": 265, "R_sm": 50, "B_dram": 800, "t_cta0": 0, "t_launch": 0, "eta_issue": 0.1, "eta_tc": 0.3,
          "ovl": 0.0, "cpi_dep": 1.0, "cpi_ser": 1.0}
    hi = {"L_mem": 3000, "R_sm": 80, "B_dram": 1008, "t_cta0": 5000, "t_launch": 6000, "eta_issue": 1.0,
          "eta_tc": 1.0, "ovl": 1.0, "cpi_dep": 30.0, "cpi_ser": 60.0}

    def unpack(x):
        P = dict(P0)
        for k, v in zip(keys, x):
            P[k] = float(np.clip(v, lo[k], hi[k]))
        return P

    def loss(x):
        P = unpack(x)
        pred = np.array([kernel(L, P, f_ghz)[0] for L in launches])
        return float(np.sum(w * np.log(pred / meas) ** 2))

    x0 = np.array([P0[k] for k in keys])
    best = None
    for start in (x0, x0 * 0.7, x0 * 1.3):
        start = np.array([np.clip(v, lo[k], hi[k]) for k, v in zip(keys, start)])
        r = minimize(loss, start, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-3, "fatol": 1e-9})
        r2 = minimize(loss, np.array([np.clip(v, lo[k], hi[k]) for k, v in zip(keys, r.x)]), method="Powell",
                      bounds=[(lo[k], hi[k]) for k in keys], options={"maxiter": 4000, "xtol": 1e-4, "ftol": 1e-10})
        if r2.fun < r.fun:
            r = r2
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x), float(best.fun)


def evaluate(launches, P, f_ghz, eager=False, cal=None):
    pred = simulate_cal(launches, P, f_ghz, eager, cal)
    meas = np.array([L["dur"] for L in launches], float)
    pd = np.array([p["t1"] - p["t0"] for p in pred])
    ape = np.abs(pd / meas - 1)
    w = meas / meas.sum()
    step_meas = launches[-1]["t1"] - launches[0]["t0"]
    step_pred = pred[-1]["t1"] - pred[0]["t0"]
    fam = {}
    for L, a, p in zip(launches, ape, pd):
        f = fam.setdefault(L["family"], {"n": 0, "meas": 0.0, "pred": 0.0, "ape": []})
        f["n"] += 1
        f["meas"] += L["dur"]
        f["pred"] += p
        f["ape"].append(float(a))
    fam = {k: {"n": v["n"], "meas_ns": v["meas"], "pred_ns": v["pred"], "err": v["pred"] / v["meas"] - 1,
               "mape": float(np.mean(v["ape"]))} for k, v in fam.items()}
    try:
        from scipy.stats import spearmanr
        rho = float(spearmanr(meas, pd).correlation)
    except Exception:  # noqa: BLE001
        rho = float("nan")
    # naive roofline baseline: bytes / 951.5 GB/s or flops / peak, plus nothing
    roof = np.array([max((L.get("bytes") or 0) / 951.5, (L.get("flops") or 0) / (2 * 512 * 2 * f_ghz * SMS) * 2, 1.0)
                     for L in launches])
    return pred, {"kernel_mape": float(np.mean(ape)), "kernel_wmape": float(np.sum(w * ape)),
                  "kernel_p90_ape": float(np.percentile(ape, 90)), "step_meas_ns": step_meas, "step_pred_ns": step_pred,
                  "step_err": step_pred / step_meas - 1, "spearman": rho, "families": fam,
                  "roofline_kernel_mape": float(np.mean(np.abs(roof / meas - 1))),
                  "roofline_step_err": float((roof.sum() + 0.0) / step_meas - 1)}


def class_key(L):
    # the specialisation (registers, block; in decode also the grid, which is fixed per program) separates e.g. the
    # 1-query and the 4-query attention kernels, which share a name and an op but have different prologues.
    # Prefill grids scale with the prompt length, so there the grid is not part of the class.
    g = "" if L.get("kind") == "prefill" else f"g{L['ncta']}"
    return f"{L['kernel']}|{L.get('op_generic', L['family'])}|{L.get('op_seq', 0)}|r{L.get('regs')}b{L['threads']}{g}"


def kernel_cal(L, P, f_ghz, cal):
    d, w = kernel(L, P, f_ghz)
    c = (cal or {}).get(class_key(L), 1.0)
    if isinstance(c, (list, tuple)):  # power law: meas = exp(a) * pred^alpha  -> factor = exp(a) * pred^(alpha-1)
        a, al = c
        c = math.exp(a + (al - 1.0) * math.log(max(d, 1.0)))
    if c != 1.0:
        w = [(o * c, dd * c, n) for (o, dd, n) in w]
    return d * c, w


def fit_classes(launch_lists, P, f_ghz, shrink=2.0, power=True):
    """Tier-B/C correction per kernel class (kernel x generic op x position in op).
    B: shrunk geometric mean of measured/predicted.  C (power=True, when the training data spans sizes, e.g. two
    prompt lengths): log meas = a + alpha log pred, alpha shrunk towards 1 (ridge, prior weight `shrink`).
    Returns {class: factor | (a, alpha)}."""
    acc = {}
    for ls in launch_lists:
        for L in ls:
            d, _ = kernel(L, P, f_ghz)
            acc.setdefault(class_key(L), []).append((math.log(max(d, 1.0)), math.log(L["dur"])))
    out = {}
    for k, v in acc.items():
        x = np.array([a for a, _ in v])
        y = np.array([b for _, b in v])
        r = y - x
        if power and len(v) >= 4 and x.max() - x.min() > 0.4:
            xm = x.mean()
            sxx = float(((x - xm) ** 2).sum())
            # ridge towards alpha = 1:  minimise sum (y - a - al x)^2 + lam (al - 1)^2
            lam = shrink * 0.05
            al = (float(((x - xm) * (y - y.mean())).sum()) + lam) / (sxx + lam)
            al = float(np.clip(al, 0.5, 2.5))
            a = float(y.mean() - al * xm)
            out[k] = (a, al)
        else:
            out[k] = float(math.exp(r.mean() * len(v) / (len(v) + shrink)))
    return out


def simulate_cal(launches, P, f_ghz, eager=False, cal=None):
    out = []
    t_gpu = t_host = 0.0
    for L in launches:
        dur, waves = kernel_cal(L, P, f_ghz, cal)
        if eager:
            if L.get("sync_before"):
                t_host = max(t_host, t_gpu) + P.get("sync_us", 0.0) * 1e3
            t_host += P["host_us"] * 1e3
            t0 = max(t_gpu + max(P["gap"], 0.0), t_host)
        else:
            t0 = t_gpu + P["gap"] if out else 0.0
        out.append({"t0": t0, "t1": t0 + dur, "waves": waves})
        t_gpu = t0 + dur
    return out
