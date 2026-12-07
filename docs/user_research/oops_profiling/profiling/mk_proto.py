"""Persistent Triton megakernel prototype that EXECUTES sim3's task graph on the real GPU and traces it.

Same input as the simulator (graph3.build -> sim3.build_tasks), so measured and simulated runs are task-for-task
comparable. This is the calibration bridge: microbenchmarks give primitive constants, this gives the
in-situ truth (contention, sync, setup gaps, prefetch effect) on the exact schedule the sim predicts.

Task table (device int64 arrays), one row per task:
  kind      0 GEMV (real dequant + dot/FMA on a row tile, format = FMT constexpr)
            1 STREAM (attention KV / recurrent state bytes: read+reduce)
            2 ALU (CUDA-core FMA work, e.g. DeltaNet update, core, sampling)
  off, nbytes, rows, alu_iters, op
Queues: per program (= virtual SM lane), task ids in sim3 order. Programs = 84 x LANES (LANES ~ sim3 K).
Dependencies: CSR list of (counter, target). counters[0:n_ops] = finished tasks per op; counters[n_ops+t] = task flag.
Protocol per task:  [prefetch first PAGE bytes to L2] -> spin on deps (acquire) -> t0 -> body -> barrier ->
                    release-add op counter + task flag -> t1 -> trace(task, kind, smid, t0, t1, t_wait_start)
Knobs (all constexpr -> one compile each): FMT, PAGE (0 = no prefetch), LANES, BN, NP, TRACE.

Run:  python mk_proto.py --model main --ctx 131072 --lanes 3 --page 65536
Out:  results/mk_<tag>.json (summary), traces/mk_<tag>.json (Perfetto/Chrome trace: measured + simulated tracks)
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
HERE = os.path.dirname(__file__)

GEMM_NAMES = {"qkv", "o_proj", "lin_in", "lin_out", "ffn_up", "ffn_down", "router", "shared_up", "shared_dn",
              "exp_up", "exp_down", "engram_proj", "lm_head", "mtp_blk", "draft_head"}
STREAM_NAMES = {"attn", "lin_rec", "lin_rollback"}
KDIM = 2048                      # inner dim used for GEMV tiles (rows = bytes / (KDIM*bits/8))


# ===================================================================== host: task table
FMT_BITS = {0: 16, 1: 8, 2: 4, 3: 3, 4: 3}


def build_table(ops, gpu, lanes=3, bits=3, alu_flops_per_iter=8 * 2 * 128, arena_bytes=2 << 30, attn_eff=0.8):
    from sim3 import build_tasks
    tasks, op_tasks = build_tasks(ops, gpu, attn_eff=1.0)       # attn_eff applied by the hardware, not the table
    n_ops, n = len(ops), len(tasks)
    kind = np.zeros(n, np.int64); off = np.zeros(n, np.int64); nbytes = np.zeros(n, np.int64)
    rows = np.zeros(n, np.int64); alu = np.zeros(n, np.int64); opid = np.zeros(n, np.int64)
    cursor = 0
    align = 4096
    for i, t in enumerate(tasks):
        name = ops[t.op]["name"]
        opid[i] = t.op
        if name in GEMM_NAMES and t.W > 0:
            kind[i] = 0
            r = max(16, int(round(t.W / (KDIM * bits / 8) / 16)) * 16)
            rows[i] = r
            nbytes[i] = int(r * KDIM * bits / 8)
        elif t.B > 0:
            kind[i] = 1
            nbytes[i] = max(512, int(t.B) // 512 * 512)
        else:
            kind[i] = 2
        alu[i] = int(math.ceil(t.Fc / alu_flops_per_iter)) if kind[i] != 0 else 0
        if nbytes[i]:
            if cursor + nbytes[i] > arena_bytes:
                cursor = 0                                  # wrap: arena >> L2, still DRAM traffic
            off[i] = cursor
            cursor += (nbytes[i] + align - 1) // align * align
    # dependencies -> (counter, target)
    dptr = [0]; didx = []; dtgt = []
    for i, t in enumerate(tasks):
        for k, d in t.deps:
            if k == "o":
                didx.append(d); dtgt.append(len(op_tasks[d]))
            else:
                didx.append(n_ops + d); dtgt.append(1)
        dptr.append(len(didx))
    # queues: per SM in sim3 order, split round-robin over lanes
    P = gpu.n_sm * lanes
    qs = [[] for _ in range(P)]
    per_sm = [[] for _ in range(gpu.n_sm)]
    for i, t in enumerate(tasks):
        per_sm[t.sm].append(i)
    for sm, q in enumerate(per_sm):
        for j, i in enumerate(q):
            qs[sm * lanes + j % lanes].append(i)
    qstart = np.cumsum([0] + [len(q) for q in qs])[:-1].astype(np.int64)
    qlen = np.array([len(q) for q in qs], np.int64)
    queue = np.array([i for q in qs for i in q], np.int64)
    return dict(kind=kind, off=off, nbytes=nbytes, rows=rows, alu=alu, op=opid, dptr=np.array(dptr, np.int64),
                didx=np.array(didx or [0], np.int64), dtgt=np.array(dtgt or [0], np.int64), qstart=qstart, qlen=qlen,
                queue=queue, n_ops=n_ops, n_tasks=n, P=P, lanes=lanes, tasks=tasks, op_tasks=op_tasks)


def check_table(tb):
    """CPU executor of the exact device protocol (round-robin over programs, blocking spin = skip turn).
    Proves the table is deadlock-free for ANY interleaving that is fair, given all programs co-resident."""
    cnt = np.zeros(tb["n_ops"] + tb["n_tasks"], np.int64)
    head = tb["qstart"].copy()
    end = tb["qstart"] + tb["qlen"]
    done = 0
    while done < tb["n_tasks"]:
        prog = False
        for p in range(tb["P"]):
            while head[p] < end[p]:
                t = tb["queue"][head[p]]
                ok = all(cnt[tb["didx"][k]] >= tb["dtgt"][k] for k in range(tb["dptr"][t], tb["dptr"][t + 1]))
                if not ok:
                    break
                cnt[tb["op"][t]] += 1
                cnt[tb["n_ops"] + t] = 1
                head[p] += 1
                done += 1
                prog = True
        if not prog:
            stuck = [(p, int(tb["queue"][head[p]])) for p in range(tb["P"]) if head[p] < end[p]][:5]
            raise RuntimeError(f"deadlock: {done}/{tb['n_tasks']} done, stuck heads {stuck}")
    return True


# ===================================================================== device kernel
def _kernel():
    from mk_kernel import k_mega
    return k_mega


# ===================================================================== run + compare
def run(ops, gpu, lanes=3, page=65536, fmt=3, n_tok=4, bn=32, trace=True, tag="run", reps=5, arena_gb=2.0, ctx=None,
        maxnreg=None):
    import torch
    from common import RESULTS, NVML, Nvml, env_record
    from sim3 import simulate3
    env_record()
    tb = build_table(ops, gpu, lanes=lanes, bits=FMT_BITS[fmt], arena_bytes=int(arena_gb * 2**30))
    check_table(tb)
    dev = lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda()
    T = {k: dev(tb[k]) for k in ["kind", "off", "nbytes", "rows", "alu", "op", "dptr", "didx", "dtgt", "qstart", "qlen", "queue"]}
    arena = torch.randint(-2**31, 2**31 - 1, (int(arena_gb * 2**30) // 4 + (1 << 20),), dtype=torch.int32, device="cuda")
    NP = 16
    xbuf = torch.randn(NP, KDIM, device="cuda", dtype=torch.bfloat16)
    YN = 1 << 22
    ybuf = torch.empty(YN * NP, device="cuda", dtype=torch.float32)
    counters = torch.zeros(tb["n_ops"] + tb["n_tasks"], dtype=torch.int32, device="cuda")
    tr = torch.zeros(tb["n_tasks"] * 5, dtype=torch.int64, device="cuda")
    k = _kernel()
    const = dict(FMT=fmt, PAGE=page, BN=bn, NP=NP, K=KDIM, SBLOCK=2048, TRACE=trace)
    from compile_check import mk_residency
    rz = mk_residency(const, 4, maxnreg)
    if rz["ctas_per_sm"] < lanes:
        raise RuntimeError(f"only {rz['ctas_per_sm']} CTAs/SM resident ({rz['regs']} regs, {rz['smem']} B smem) < lanes={lanes}: "
                           f"persistent spin-waits would deadlock. Use --lanes {rz['ctas_per_sm']} or --maxnreg "
                           f"{65536 // (lanes * 128) // 8 * 8}")

    def launch():
        counters.zero_()
        k[(tb["P"],)](arena, xbuf, ybuf, YN, T["kind"], T["off"], T["nbytes"], T["rows"], T["alu"], T["op"],
                      T["dptr"], T["didx"], T["dtgt"], T["qstart"], T["qlen"], T["queue"], counters, tb["n_ops"], tr,
                      n_tok, **const, num_warps=4, **({"maxnreg": maxnreg} if maxnreg else {}))
    launch(); torch.cuda.synchronize()
    times = []
    with NVML.record() as nb:
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); launch(); b.record(); b.synchronize()
            times.append(a.elapsed_time(b) / 1e3)
    times.sort()
    t_meas = times[len(times) // 2]
    ev = tr.view(-1, 5).cpu().numpy() if trace else None
    sim = simulate3(ops, gpu, K=lanes, page=page, trace=True)
    summ = dict(tag=tag, ctx=ctx, lanes=lanes, page=page, fmt=fmt, n_tok=n_tok, n_tasks=tb["n_tasks"], n_ops=tb["n_ops"],
                t_meas_s=t_meas, t_sim_s=sim["time"], ratio=t_meas / sim["time"], sim_util=sim["util"],
                bytes=int(tb["nbytes"].sum()), GBps_meas=float(tb["nbytes"].sum() / t_meas / 1e9),
                clocks=Nvml.summarize(nb))
    if trace:
        summ.update(trace_stats(ev, tb, ops))
        os.makedirs(os.path.join(HERE, "traces"), exist_ok=True)
        from mk_trace import to_chrome
        to_chrome(os.path.join(HERE, "traces", f"mk_{tag}.json"), ev, tb, ops, sim)
        np.save(os.path.join(RESULTS, f"mk_{tag}_events.npy"), ev)
    json.dump(summ, open(os.path.join(RESULTS, f"mk_{tag}.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in summ.items() if not isinstance(v, (list, dict))}, default=float))
    return summ


def trace_stats(ev, tb, ops):
    """Decompose measured time per task: wait (deps), body, and per-SM gaps; derive in-situ constants."""
    tid, smp, tw, t0, t1 = ev.T
    base = t0.min()
    wait = (t0 - tw) * 1e-9
    body = (t1 - t0) * 1e-9
    kinds = tb["kind"]
    out = dict(span_s=float((t1.max() - base) * 1e-9))
    for k, nm in enumerate(["gemv", "stream", "alu"]):
        m = kinds == k
        if m.any():
            by = tb["nbytes"][m]
            out[f"{nm}_n"] = int(m.sum())
            out[f"{nm}_body_med_us"] = float(np.median(body[m]) * 1e6)
            if by.sum():
                out[f"{nm}_GBps_per_task_med"] = float(np.median(by / np.maximum(body[m], 1e-9)) / 1e9)
    # per-program idle: gap between consecutive tasks of the same program, minus explicit waits
    gaps = []
    for p in range(tb["P"]):
        qs, ql = tb["qstart"][p], tb["qlen"][p]
        ids = tb["queue"][qs:qs + ql]
        if len(ids) > 1:
            gaps.extend(((tw[ids[1:]] - t1[ids[:-1]]) * 1e-9).tolist())
    gaps = np.array(gaps) if gaps else np.zeros(1)
    out["task_gap_med_us"] = float(np.median(gaps) * 1e6)       # bookkeeping + table loads: in-situ t_task part
    out["wait_med_us"] = float(np.median(wait) * 1e6)
    # cross-SM dependency latency: for tasks whose last dep finished elsewhere, t0 - max(dep t1)
    lat = []
    for t in range(tb["n_tasks"]):
        dp = range(tb["dptr"][t], tb["dptr"][t + 1])
        if not len(dp):
            continue
        ends = []
        for d in dp:
            ci = tb["didx"][d]
            if ci >= tb["n_ops"]:
                ends.append(t1[ci - tb["n_ops"]])
            else:
                ends.append(t1[tb["op_tasks"][ci]].max())
        last = max(ends)
        if t0[t] > last and tw[t] < last:              # was really waiting on it
            lat.append((t0[t] - last) * 1e-9)
    if lat:
        out["dep_latency_med_us"] = float(np.median(lat) * 1e6)
        out["dep_latency_p90_us"] = float(np.percentile(lat, 90) * 1e6)
    return out


def ops_for(model, ctx, scale=1.0, tile=32768, cap=336, parallel=True, n_units=None):
    from hw import measured
    import perf, graph3
    G = measured()
    final = json.load(open(os.path.join(HERE, "..", "final_two.json")))
    g = perf.from_genes(final[model]["genes"]).copy(ctx=ctx, ctx_max=ctx)
    if n_units:
        g = g.copy(n_units=n_units)
    graph3.TILE, graph3.TILE_CAP = tile, cap
    ops = graph3.build(g, G, parallel=parallel)
    if scale != 1.0:
        for o in ops:
            o["w"] *= scale; o["s"] *= scale
    return ops, G


def synthetic_chain(n_layers=8, w=6 << 20, s=0, ntiles=168):
    """Minimal graph: n dependent GEMVs (and optional stream op) -> isolates sync + pipeline-fill costs."""
    ops = []
    for i in range(n_layers):
        ops.append(dict(name="ffn_up", w=float(w), s=0.0, ft=2.0 * w / 0.375 * 8, fc=w / 0.375 * 3, ntiles=ntiles,
                        deps=[i - 1] if i else [], local=False, nopf=False))
    if s:
        ops.append(dict(name="attn", w=0.0, s=float(s), ft=0, fc=0, ntiles=84, deps=[len(ops) - 1], local=False))
    return ops


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="main")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--synthetic", type=int, default=0, help="N-layer GEMV chain instead of a model")
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--page", type=int, default=65536)
    ap.add_argument("--fmt", type=int, default=3, help="0 bf16 1 int8 2 int4 3 int3 4 lut3")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--tile", type=int, default=32768)
    ap.add_argument("--cap", type=int, default=336)
    ap.add_argument("--serial-blocks", action="store_true")
    ap.add_argument("--n-units", type=int, default=0)
    ap.add_argument("--maxnreg", type=int, default=0)
    ap.add_argument("--check-only", action="store_true", help="build + deadlock-check the table on CPU")
    a = ap.parse_args()
    if a.synthetic:
        from hw import measured
        ops, G = synthetic_chain(a.synthetic), measured()
    else:
        ops, G = ops_for(a.model, a.ctx, a.scale, a.tile, a.cap, not a.serial_blocks, a.n_units or None)
    if a.check_only:
        tb = build_table(ops, G, lanes=a.lanes)
        check_table(tb)
        print(f"table ok: {tb['n_tasks']} tasks, {tb['n_ops']} ops, {tb['P']} programs, "
              f"{tb['nbytes'].sum()/2**30:.2f} GiB streamed")
    else:
        run(ops, G, lanes=a.lanes, page=a.page, fmt=a.fmt,
            tag=f"{'syn%d' % a.synthetic if a.synthetic else a.model}_L{a.lanes}_P{a.page}_F{a.fmt}_T{a.tile}_C{a.cap}"
                f"{'_S' if a.serial_blocks else ''}{'_U%d' % a.n_units if a.n_units else ''}_X{a.ctx}", ctx=a.ctx,
            maxnreg=a.maxnreg or None)
