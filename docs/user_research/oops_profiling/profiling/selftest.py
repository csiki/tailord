"""CPU self-test of the fitting pipeline: generate synthetic benchmark results from a KNOWN hardware truth (+noise),
run fit_hw, and check every constant is recovered. Also builds + deadlock-checks megakernel tables.
Run anywhere (no GPU):  OOPS_RESULTS=/tmp/oops_selftest python selftest.py
"""
import json, math, os, random, shutil, sys

TMP = os.environ.setdefault("OOPS_RESULTS", "/tmp/oops_selftest_results")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import Writer  # noqa: E402

TRUTH = dict(eta_stream=0.91, cap_sm=21e9, t_sync=0.7e-6, t_launch=4.1e-6, clock_hz=1.755e9, attn_eff=0.83,
             tc=71e12, ffma=37e12, c_mma=1 / 4096 * 1.3, c_ffma=1 / 64 * 1.1, c_ldg=1 / 512 * 0.9, task_ovh=1.6e-6)
rng = random.Random(0)
nz = lambda: math.exp(rng.gauss(0, 0.02))
CLK = dict(sm_mhz=1755, throttle=0)


def gen():
    B = TRUTH["eta_stream"] * 1008e9
    w = Writer("stream")
    for P in [1, 2, 4, 8, 16, 32, 48, 64, 84, 168]:
        for st in [1, 3]:
            bw = min(P * TRUTH["cap_sm"] * (0.7 if st == 1 else 1.0), B) * nz()
            by = 1 << 30
            w(clocks=CLK, P=P, block_bytes=8192, warps=8, stages=st, bytes=by, t_s=by / bw, GBps=bw / 1e9)
    w = Writer("tasks")
    for T in [4096, 16384, 65536, 262144]:
        n = (1 << 30) // T
        per_task = T / (B / 84) + TRUTH["task_ovh"]
        t = per_task * n / 84 * nz()
        w(clocks=CLK, task_bytes=T, P=84, bytes=n * T, t_s=t, GBps=n * T / t / 1e9)
    w = Writer("launch")
    w(graph=0, grid=1, t_s=TRUTH["t_launch"] * nz()); w(graph=1, grid=1, t_s=1.2e-6 * nz())
    w = Writer("sync")
    for P in [21, 42, 84]:
        w(kind="ring", P=P, iters=2000, t_hop_s=TRUTH["t_sync"] * nz())
    w = Writer("timers")
    w(globaltimer_res_ns=32, sm_clock_hz=TRUTH["clock_hz"] * nz())
    w = Writer("attn")
    for T in [4096, 65536, 131072]:
        by = 2 * T * 128
        bw = B * TRUTH["attn_eff"] * (0.6 if T == 4096 else 1) * nz()
        w(clocks=CLK, hkv=1, hq=8, n_tok=1, T=T, kv8=1, chunks=84, bytes=by, t_s=by / bw, GBps=bw / 1e9)
    # pipes: solo + mix generated from the issue model we want to recover
    rate = 4 * TRUTH["clock_hz"] * 84
    peak = dict(mma_bf16_f32=TRUTH["tc"], ffma=TRUTH["ffma"], ldg=B)
    cost = dict(mma_bf16_f32=TRUTH["c_mma"], ffma=TRUTH["c_ffma"], ldg=TRUTH["c_ldg"])
    w = Writer("pipe_solo")
    for ty in peak:
        U = 1e12 if ty != "ldg" else 1e9
        t = max(U / peak[ty], U * cost[ty] / rate)
        w(clocks=CLK, type=ty, warps=8, t_s=t, units_per_s=U / t)
    w = Writer("pipe_mix")
    for a, b in [("mma_bf16_f32", "ffma"), ("mma_bf16_f32", "ldg"), ("ffma", "ldg")]:
        for sa, sb in [(1, 1), (1, 3), (3, 1), (2, 2)]:
            Ua = (1e12 if a != "ldg" else 1e9) * sa
            Ub = (1e12 if b != "ldg" else 1e9) * sb
            ta = max(Ua / peak[a], Ua * cost[a] / rate)
            tb = max(Ub / peak[b], Ub * cost[b] / rate)
            tab = max(ta, tb, (Ua * cost[a] + Ub * cost[b]) / rate) * nz()
            w(clocks=CLK, a=a, b=b, wa=4 * sa, wb=4 * sb, t_a=ta, t_b=tb, t_ab=tab, units_a=Ua, units_b=Ub,
              overlap=(ta + tb - tab) / min(ta, tb))


def check(res):
    G, ok = res["gpu"], True
    pairs = [("eta_stream", "eta_stream", .03), ("cap_sm", "cap_sm", .15), ("t_sync", "t_sync", .05),
             ("t_launch", "t_launch", .05), ("clock_hz", "clock_hz", .05), ("attn_eff", "attn_eff", .05),
             ("tc_flops_fp32acc", "tc", .05), ("cuda_flops", "ffma_eff", .05)]
    # solo FFMA is issue-bound in this truth: the observable peak is min(pipe, issue rate / cost)
    TRUTH["ffma_eff"] = min(TRUTH["ffma"], 4 * TRUTH["clock_hz"] * 84 / TRUTH["c_ffma"])
    print(f"\n{'constant':18s} {'truth':>10s} {'fitted':>10s}  err")
    for g, t, tol in pairs:
        v, tv = G.get(g), TRUTH[t]
        e = abs(v / tv - 1) if v else float("inf")
        ok &= e <= tol
        print(f"{g:18s} {tv:10.4g} {v if v is None else float(v):10.4g}  {e*100:5.1f}%  {'ok' if e <= tol else 'FAIL'}")
    tov = res["tables"].get("task_overhead_s")
    e = abs(tov / TRUTH["task_ovh"] - 1)
    print(f"{'task_overhead_s':18s} {TRUTH['task_ovh']:10.4g} {tov:10.4g}  {e*100:5.1f}%")
    ok &= e < 0.2
    ic = res["tables"].get("issue_cost", {})
    ok &= res["fit"].get("issue_rms", 1) < 0.03          # mix times reproduced to noise level
    print("issue model fitted (only identifiable where issue binds):", {k: round(v, 6) for k, v in ic.items()},
          "rms", res["fit"].get("issue_rms"))
    return ok


if __name__ == "__main__":
    gen()
    import fit_hw
    res = fit_hw.main()
    ok = check(res)
    import mk_proto
    from hw import RTX3090TI
    for n in [1, 8, 32]:
        tb = mk_proto.build_table(mk_proto.synthetic_chain(n), RTX3090TI, lanes=3)
        mk_proto.check_table(tb)
    print("\nmegakernel tables: deadlock-free")
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
