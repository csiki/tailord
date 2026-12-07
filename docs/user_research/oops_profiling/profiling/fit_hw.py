"""Fit the hardware model from microbenchmark results -> hw_measured.json.

Output has two parts:
  gpu    scalar constants that replace ASSUMED fields of hw.GPU (eta_stream, cap_sm, t_sync, t_task, t_launch,
         attn_eff, clock_hz, tc_flops_fp32acc, cuda_flops, iss_cuda, iss_tc, iss_byte)
  tables lookup curves the simulator / op-cost model can interpolate (bw vs SMs, bw vs task size, gemv per format
         & n, attn_eff vs ctx, DeltaNet step costs, L2 bw vs footprint, latency ladder, PCIe, pipe overlap matrix)
Every fitted value carries its residual (rms log error) so we know which constants are trustworthy.
"""
import json, math, os
from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares
from common import load, RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
DRAM_PEAK = 1008e9


def ok(r):
    """Reject throttled / errored samples."""
    if "error" in r:
        return False
    thr = r.get("clk", {}).get("throttle", 0)
    return not (thr & (0x8 | 0x40 | 0x80))             # hw slowdown / hw thermal / power brake


def best_by(rows, key, val="GBps", agg=max):
    d = defaultdict(list)
    for r in rows:
        if ok(r) and val in r:
            d[r[key] if not isinstance(key, tuple) else tuple(r[k] for k in key)].append(r[val])
    return {k: agg(v) for k, v in sorted(d.items())}


def fit_stream(out, G, T):
    rows = load("stream")
    if not rows:
        return
    bw = best_by(rows, "P")                               # GB/s, best config per #programs
    P = np.array(list(bw)); B = np.array(list(bw.values())) * 1e9
    lo = P <= 168

    def res(x):
        cap, k, bm = x[0] * 1e9, x[1], x[2] * 1e9
        pred = (P[lo] * cap) * bm / ((P[lo] * cap) ** k + bm ** k) ** (1 / k)      # soft min: asymptote = sustained BW
        return np.log(pred / B[lo])
    s = least_squares(res, [20, 4.0, B.max() / 1e9], bounds=([1, 1.0, 100], [200, 50.0, 1008]))
    Bmax = s.x[2] * 1e9
    s.x[0] *= 1e9
    G["eta_stream"] = float(Bmax / DRAM_PEAK)
    G["cap_sm"] = float(s.x[0])
    T["bw_vs_programs"] = {int(p): float(b) for p, b in zip(P, B)}
    T["stream_knee_k"] = float(s.x[1])
    out["stream_rms"] = float(np.sqrt(np.mean(s.fun ** 2)))
    # Little's law: per-program bytes in flight / per-program bandwidth at low P = load latency
    lat = []
    for r in rows:
        if ok(r) and r["P"] <= 8:
            infl = r["block_bytes"] * r["stages"]
            lat.append((infl, infl / (r["GBps"] * 1e9 / r["P"])))
    if lat:
        T["littles_latency_s"] = float(np.median([l for _, l in lat]))
    by_cfg = best_by(rows, ("block_bytes", "stages", "warps"))
    T["stream_best_cfg"] = dict(zip(["block_bytes", "stages", "warps"], max(by_cfg, key=by_cfg.get)))


def fit_tasks(out, G, T):
    rows = [r for r in load("tasks") if ok(r) and r["P"] == 84]
    if not rows:
        return
    # time per task per program = T / b_sm + t_ovh  -> linear in task bytes
    x = np.array([r["task_bytes"] for r in rows], float)
    y = np.array([r["t_s"] * r["P"] / (r["bytes"] / r["task_bytes"]) for r in rows])
    A = np.vstack([x, np.ones_like(x)]).T
    (inv_b, ovh), *_ = np.linalg.lstsq(A, y, rcond=None)
    T["task_eff"] = {int(r["task_bytes"]): float(r["GBps"] * 1e9 / (G.get("eta_stream", .87) * DRAM_PEAK)) for r in rows}
    T["task_overhead_s"] = float(ovh)                     # pipeline fill per task (no prefetch across tasks)
    out["task_rms"] = float(np.sqrt(np.mean((A @ [inv_b, ovh] - y) ** 2)) / np.mean(y))


def fit_launch_sync(out, G, T):
    L = [r for r in load("launch") if "t_s" in r]
    if L:
        e = [r["t_s"] for r in L if r["graph"] == 0 and r["grid"] == 1]
        g = [r["t_s"] for r in L if r["graph"] == 1 and r["grid"] == 1]
        if e: G["t_launch"] = float(np.median(e))
        if g: T["graph_kernel_gap_s"] = float(np.median(g))
    S = load("sync")
    hop = [r["t_hop_s"] for r in S if r.get("kind") == "ring" and r["P"] >= 21]
    if hop:
        G["t_sync"] = float(np.median(hop))
        T["ring_hop_by_P"] = best_by([r for r in S if r.get("kind") == "ring"], "P", "t_hop_s", np.median)
        T["barrier_by_P"] = best_by([r for r in S if r.get("kind") == "barrier"], "P", "t_barrier_s", np.median)


def fit_gemv(out, G, T):
    rows = [r for r in load("gemv") if ok(r) and "t_s" in r]
    if not rows:
        return
    tab = {}
    for fmt in sorted({r["fmt"] for r in rows}):
        for ls in sorted({r.get("lut_sel", 0) for r in rows if r["fmt"] == fmt}):
            key = fmt + ("_sel" if ls else "")
            sub = [r for r in rows if r["fmt"] == fmt and r.get("lut_sel", 0) == ls]
            per_n = {}
            for n in sorted({r["n"] for r in sub}):
                cand = [r for r in sub if r["n"] == n]
                b = min(cand, key=lambda r: r["t_s"])
                bd = [r for r in cand if r["dot"]]
                bf = [r for r in cand if not r["dot"]]
                per_n[n] = dict(t_s=b["t_s"], GBps=b["GBps"], dot=b["dot"], BN=b["BN"], warps=b["warps"], stages=b["stages"],
                                t_dot=min(r["t_s"] for r in bd) if bd else None, t_fma=min(r["t_s"] for r in bf) if bf else None)
            p = sub[0]["params"]
            t1 = per_n[min(per_n)]["t_s"]
            # cost model per format: t(n) = max(bytes/bw_eff, params*(c_dec + 2n)/cuda_rate) on the FMA path
            tab[key] = dict(per_n=per_n, bw_eff=float(sub[0]["bytes"] / t1 / (G.get("eta_stream", .87) * DRAM_PEAK)),
                            ops_per_weight_at_n1=float(t1 * 40e12 / p),
                            n_star=next((n for n, v in per_n.items() if v["t_dot"] and v["t_fma"] and v["t_dot"] < v["t_fma"]), None))
    T["gemv"] = tab
    moe = [r for r in load("moe") if ok(r)]
    if moe:
        T["moe"] = {f"{r['fmt']}_f{r['f']}_k{r['k_active']}_n{r['n']}": r["GBps"] for r in
                    sorted(moe, key=lambda r: -r["GBps"])[::-1]}


def fit_attn(out, G, T):
    rows = [r for r in load("attn") if ok(r)]
    if not rows:
        return
    peak = G.get("eta_stream", .87) * DRAM_PEAK
    eff = best_by(rows, ("hkv", "n_tok", "T", "kv8"))
    T["attn_eff"] = {"%d_%d_%d_%d" % k: v * 1e9 / peak for k, v in eff.items()}
    big = [v * 1e9 / peak for k, v in eff.items() if k[2] >= 32768 and k[3] == 1]
    if big:
        G["attn_eff"] = float(np.median(big))


def fit_deltanet(out, G, T):
    rows = [r for r in load("deltanet") if ok(r)]
    if not rows:
        return
    best = {}
    for r in rows:
        k = (r["hv"], r["dk"], r["bf16"], r["resident"], r["steps"])
        if k not in best or r["t_s"] < best[k]["t_s"]:
            best[k] = r
    T["deltanet"] = {"hv%d_dk%d_bf%d_res%d_T%d" % k: dict(t_step_s=v["t_s"] / v["steps"], BV=v["BV"],
                                                          GFps=v["flops"] / v["t_s"] / 1e9) for k, v in best.items()}


def fit_mem_misc(out, G, T):
    l2 = [r for r in load("l2") if ok(r)]
    if l2:
        T["l2_bw_by_ws"] = {int(r["ws_bytes"]): r["GBps"] * 1e9 for r in l2}
    lat = load("latency")
    if lat:
        T["latency_cycles"] = {f"{r['footprint_kb']}kb_{'cg' if r['bypass_l1'] else 'ca'}": r["cycles_per_load"] for r in lat}
    tm = load("timers")
    if tm:
        G["clock_hz"] = float(np.median([r["sm_clock_hz"] for r in tm]))
        T["globaltimer_res_ns"] = float(np.median([r["globaltimer_res_ns"] for r in tm]))
    sm = load("smem")
    if sm:
        T["smem_bytes_per_clk_sm"] = {f"s{r['stride']}_t{r['threads']}": r["bytes_per_clk_sm"] for r in sm}
    for name in ["h2d", "zerocopy", "cpu_gather", "pcie_overlap", "gather", "write"]:
        rr = load(name)
        if rr:
            T[name] = [{k: v for k, v in r.items() if k not in ("bench", "clk")} for r in rr]


def fit_pipes(out, G, T):
    solo = [r for r in load("pipe_solo") if ok(r)]
    if not solo:
        return
    peak = defaultdict(float)
    for r in solo:
        peak[r["type"]] = max(peak[r["type"]], r["units_per_s"])
    T["pipe_peak_units_per_s"] = dict(peak)
    if "mma_bf16_f32" in peak:
        G["tc_flops_fp32acc"] = float(peak["mma_bf16_f32"])
    if "ffma" in peak:
        G["cuda_flops"] = float(peak["ffma"])
    mix = [r for r in load("pipe_mix") if ok(r)]
    if not mix:
        return
    T["pipe_overlap"] = {f"{r['a']}|{r['b']}|{r['wa']}x{r['wb']}": r["overlap"] for r in mix}
    # issue model: t_ab = max(t_a, t_b, (Ua*ca + Ub*cb) / issue_rate); fit c per type (warp-instr per unit)
    types = sorted({r["a"] for r in mix} | {r["b"] for r in mix})
    ix = {t: i for i, t in enumerate(types)}
    clk = G.get("clock_hz", 1.86e9)
    rate = 4 * clk * 84

    def res(lc, p=12.0):
        c = np.exp(lc)
        e = []
        for r in mix:                                  # smooth max (p-norm) so the issue term has a gradient
            ti = (r["units_a"] * c[ix[r["a"]]] + r["units_b"] * c[ix[r["b"]]]) / rate
            pred = (r["t_a"] ** p + r["t_b"] ** p + ti ** p) ** (1 / p)
            e.append(math.log(pred / r["t_ab"]))
        return np.array(e)
    # multi-start: issue costs are only identifiable from mixes where issue binds; keep the best fit
    s = min((least_squares(res, np.log(np.full(len(types), c0))) for c0 in (1 / 8192, 1 / 1024, 1 / 128, 1 / 16)),
            key=lambda z: float(np.sum(z.fun ** 2)))
    c = dict(zip(types, np.exp(s.x).tolist()))
    T["issue_cost"] = c
    out["issue_rms"] = float(np.sqrt(np.mean(s.fun ** 2)))
    if "ffma" in c: G["iss_cuda"] = c["ffma"]
    if "mma_bf16_f32" in c: G["iss_tc"] = c["mma_bf16_f32"]
    if "ldg" in c: G["iss_byte"] = c["ldg"]


def fit_mk(out, G, T):
    """In-situ constants from megakernel traces (override microbench values: they include real contention)."""
    import glob
    S = [json.load(open(p)) for p in glob.glob(os.path.join(RESULTS, "mk_*.json"))]
    if not S:
        return
    T["mk_runs"] = [{k: s.get(k) for k in ["tag", "t_meas_s", "t_sim_s", "ratio", "task_gap_med_us", "dep_latency_med_us",
                                             "gemv_GBps_per_task_med"]} for s in S]
    gaps = [s["task_gap_med_us"] for s in S if "task_gap_med_us" in s]
    if gaps:
        G["t_task"] = float(np.median(gaps) * 1e-6 + T.get("task_overhead_s", 0.0))
    dl = [s["dep_latency_med_us"] for s in S if "dep_latency_med_us" in s]
    if dl:
        G["t_sync"] = float(np.median(dl) * 1e-6)


def main():
    G, T, out = {}, {}, {}
    for f in [fit_mem_misc, fit_stream, fit_tasks, fit_launch_sync, fit_gemv, fit_attn, fit_deltanet, fit_pipes, fit_mk]:
        try:
            f(out, G, T)
        except Exception as e:                       # one broken bench must not block the rest
            out[f.__name__ + "_error"] = repr(e)
    res = dict(gpu=G, tables=T, fit=out)
    json.dump(res, open(os.path.join(RESULTS, "hw_measured.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(gpu=G, fit=out), indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
