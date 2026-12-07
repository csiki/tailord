"""Op-level microbenchmarks (Triton): the real building blocks of the OOpS decode step.

  gemv      weight formats bf16 / int8 / int4 / int3 (bit-plane) / lut3 (gather | select-tree)
            x paths: 'fma' (CUDA cores, n<=8) vs 'dot' (tensor cores, mma, n padded to 16)
            x n tokens 1..16 x tile configs.  -> per-format decode cost (ops/weight), BW efficiency,
            TC-vs-CUDA crossover n*, best tile per shape
  moe       routed experts: k_active experts gathered by id from E (expert-sized tiles)  -> small-op efficiency
  attn      flash-decode split-K, GQA group folded into M, KV int8/bf16, ctx 1k..128k -> attn_eff(ctx)
  deltanet  gated-delta-rule step, state streamed from DRAM vs resident in registers (T steps in-kernel)
  launch    empty-kernel cost: eager launch vs CUDA-graph replay  -> t_launch
  sync      persistent ring (hop latency) and grid barrier via L2 atomics  -> t_sync
"""
import argparse, math, os
import torch, triton
import triton.language as tl
from common import Writer, measure, bench, env_record
from tl_hooks import globaltimer

# compute dtype for tensor-core operands (bf16 on GPU; fp16 under the CPU interpreter, whose bf16 dot is broken)
CDT = tl.constexpr(tl.float16 if os.environ.get("TRITON_INTERPRET") == "1" else tl.bfloat16)
TDT = torch.float16 if os.environ.get("TRITON_INTERPRET") == "1" else torch.bfloat16

# ============================================================== GEMV / weight formats
FMT_BITS = dict(bf16=16, int8=8, int4=4, int3=3, lut3=3)


@triton.jit
def _decode(wp, sp, cbp, rows, k0, K, BN: tl.constexpr, BK: tl.constexpr, FMT: tl.constexpr, LUT_SEL: tl.constexpr):
    """Return a [BN, BK] bf16 weight tile for rows `rows`, columns k0..k0+BK. Group size = BK = 128."""
    r = rows[:, None].to(tl.int64)
    if FMT == 0:                                           # bf16
        w = tl.load(wp + r * K + k0 + tl.arange(0, BK)[None, :])
    elif FMT == 1:                                         # int8 + per-group scale
        q = tl.load(wp + r * K + k0 + tl.arange(0, BK)[None, :])
        s = tl.load(sp + rows * (K // BK) + k0 // BK)
        w = (q.to(tl.float32) * s[:, None].to(tl.float32)).to(CDT)
    elif FMT == 2:                                         # int4, 2 per byte
        p = tl.load(wp + r * (K // 2) + k0 // 2 + tl.arange(0, BK // 2)[None, :]).to(tl.int32)
        q = tl.reshape(tl.join(p & 15, p >> 4), [BN, BK])
        s = tl.load(sp + rows * (K // BK) + k0 // BK)
        w = ((q - 8).to(tl.float32) * s[:, None].to(tl.float32)).to(CDT)
    else:                                                  # int3 / lut3: 3 bit-planes of 32 weights per int32
        NW: tl.constexpr = BK // 32
        base = wp + r * (K // 32 * 3) + (k0 // 32) * 3 + tl.arange(0, NW)[None, :] * 3
        sh = tl.arange(0, 32)[None, None, :]
        b0 = (tl.load(base + 0)[:, :, None] >> sh) & 1
        b1 = (tl.load(base + 1)[:, :, None] >> sh) & 1
        b2 = (tl.load(base + 2)[:, :, None] >> sh) & 1
        q = tl.reshape(b0 | (b1 << 1) | (b2 << 2), [BN, BK])
        if FMT == 3:
            s = tl.load(sp + rows * (K // BK) + k0 // BK)
            w = ((q - 4).to(tl.float32) * s[:, None].to(tl.float32)).to(CDT)
        elif LUT_SEL:                                      # per-row 8-entry codebook held in registers
            cb = cbp + rows * 8
            c0 = tl.load(cb + 0)[:, None]; c1 = tl.load(cb + 1)[:, None]; c2 = tl.load(cb + 2)[:, None]
            c3 = tl.load(cb + 3)[:, None]; c4 = tl.load(cb + 4)[:, None]; c5 = tl.load(cb + 5)[:, None]
            c6 = tl.load(cb + 6)[:, None]; c7 = tl.load(cb + 7)[:, None]
            lo = tl.where((q & 1) != 0, tl.where((q & 2) != 0, c3, c1), tl.where((q & 2) != 0, c2, c0))
            hi = tl.where((q & 1) != 0, tl.where((q & 2) != 0, c7, c5), tl.where((q & 2) != 0, c6, c4))
            w = tl.where((q & 4) != 0, hi, lo).to(CDT)
        else:                                              # codebook gather (L1-resident)
            w = tl.load(cbp + r * 8 + q).to(CDT)
    return w


@triton.jit
def k_gemv(wp, sp, cbp, x, y, N, K, n_tok, eid, E_ROWS,
           BN: tl.constexpr, BK: tl.constexpr, NP: tl.constexpr, FMT: tl.constexpr, DOT: tl.constexpr,
           LUT_SEL: tl.constexpr, STAGES: tl.constexpr, MOE: tl.constexpr):
    pid = tl.program_id(0)
    if MOE:   # program -> (active expert slot, row block); expert rows live at eid*E_ROWS
        nb = E_ROWS // BN
        e = tl.load(eid + pid // nb)
        rows = e * E_ROWS + (pid % nb) * BN + tl.arange(0, BN)
        orow = (pid // nb) * E_ROWS + (pid % nb) * BN + tl.arange(0, BN)
    else:
        rows = pid * BN + tl.arange(0, BN)
        orow = rows
    tok = tl.arange(0, NP)
    tmask = tok < n_tok
    acc = tl.zeros([BN, NP], dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        w = _decode(wp, sp, cbp, rows, k0, K, BN, BK, FMT, LUT_SEL)
        xt = tl.load(x + tok[None, :] * K + k0 + tl.arange(0, BK)[:, None], mask=tmask[None, :], other=0.0)  # [BK, NP]
        if DOT:
            acc = tl.dot(w, xt, acc)
        else:
            acc += tl.sum(w.to(tl.float32)[:, :, None] * xt.to(tl.float32)[None, :, :], axis=1)
    tl.store(y + tok[None, :] * N + orow[:, None], acc, mask=tmask[None, :])


def make_weights(fmt, N, K, dev="cuda"):
    g = K // 128
    s = (torch.rand(N, g, device=dev) * 0.02).half()
    cb = torch.randn(N, 8, device=dev).half()
    if fmt == "bf16":
        w = torch.randn(N, K, device=dev, dtype=TDT)
    elif fmt == "int8":
        w = torch.randint(-127, 127, (N, K), dtype=torch.int8, device=dev)
    elif fmt == "int4":
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
    else:
        w = torch.randint(-2**31, 2**31 - 1, (N, K // 32 * 3), dtype=torch.int32, device=dev)
    return w, s, cb


FMT_ID = dict(bf16=0, int8=1, int4=2, int3=3, lut3=4)


def gemv_call(fmt, w, s, cb, x, y, N, K, n, cfg, moe=None):
    BN, BK, warps, stages, dot, lutsel = cfg
    NP = 16 if dot else max(1, 1 << (n - 1).bit_length())
    if moe is None:
        grid, eid, er = (N // BN,), s, 0
    else:
        eid, er = moe
        grid = (eid.numel() * (er // BN),)
    return lambda: k_gemv[grid](w, s, cb, x, y, N, K, n, eid, er, BN=BN, BK=BK, NP=NP, FMT=FMT_ID[fmt], DOT=dot,
                                LUT_SEL=lutsel, STAGES=stages, MOE=moe is not None, num_warps=warps)


def configs(quick):
    out = []
    for BN in ([32, 64] if quick else [16, 32, 64, 128]):
        for warps in ([4] if quick else [2, 4, 8]):
            for stages in ([3] if quick else [1, 2, 3, 4]):
                out.append((BN, 128, warps, stages))
    return out


def run_gemv(quick):
    w_ = Writer("gemv")
    N, K = 16384, 4096
    x = torch.randn(16, K, device="cuda", dtype=torch.bfloat16)
    y = torch.empty(16, N, device="cuda", dtype=torch.float32)
    for fmt in FMT_BITS:
        w, s, cb = make_weights(fmt, N, K)
        wbytes = w.numel() * w.element_size() + (s.numel() * 2 if fmt not in ("bf16", "lut3") else 0) + \
            (cb.numel() * 2 if fmt == "lut3" else 0)
        for lutsel in ([0, 1] if fmt == "lut3" else [0]):
            for n in [1, 2, 3, 4, 6, 8, 12, 16]:
                for dot in [0, 1]:
                    if not dot and n > 8:
                        continue
                    for (BN, BK, warps, stages) in configs(quick):
                        if dot and BN < 16:
                            continue
                        f = gemv_call(fmt, w, s, cb, x, y, N, K, n, (BN, BK, warps, stages, dot, lutsel))
                        try:
                            measure(w_, f, reps=5, trials=9, fmt=fmt, lut_sel=lutsel, n=n, dot=dot, BN=BN, warps=warps,
                                    stages=stages, N=N, K=K, params=N * K, bytes=wbytes, flops=2 * N * K * n)
                        except Exception as e:      # resource limits for big tiles: record and move on
                            w_(fmt=fmt, n=n, dot=dot, BN=BN, warps=warps, stages=stages, error=type(e).__name__)
        del w, s, cb


def run_moe(quick):
    """Expert up-proj tiles: E experts of (2f x d), k_active gathered by id. Sweeps expert size = tile size."""
    w_ = Writer("moe")
    d = 2048
    x = torch.randn(16, d, device="cuda", dtype=torch.bfloat16)
    for f in [256, 512, 768, 1024]:
        E = 512 if f <= 512 else 256
        rows = 2 * f
        for fmt in ["int4", "int3", "lut3"]:
            w, s, cb = make_weights(fmt, E * rows, d)
            for kact in [8, 16, 32, 64]:
                eid = torch.randperm(E, device="cuda")[:kact].int()
                y = torch.empty(16, kact * rows, device="cuda", dtype=torch.float32)
                for n in [1, 4, 8, 16]:
                    for (BN, BK, warps, stages) in configs(True):
                        dot = 1 if n > 2 else 0
                        fn = gemv_call(fmt, w, s, cb, x, y, E * rows, d, n, (BN, BK, warps, stages, dot, 1), moe=(eid, rows))
                        by = kact * rows * d * FMT_BITS[fmt] / 8
                        measure(w_, fn, reps=10, trials=9, flush=False, fmt=fmt, f=f, d=d, k_active=kact, n=n, BN=BN,
                                warps=warps, dot=dot, bytes=by, tiles=kact * rows // BN)


# ============================================================== flash-decode attention
@triton.jit
def k_attn_part(q, kc, vc, ks, vs, mo, lo, ao, T, chunk, scale,
                G: tl.constexpr, R: tl.constexpr, HD: tl.constexpr, BT: tl.constexpr, KV8: tl.constexpr):
    h = tl.program_id(0)
    c = tl.program_id(1)
    nch = tl.num_programs(1)
    rr = tl.arange(0, R)
    d = tl.arange(0, HD)
    qv = tl.load(q + (h * G + rr[:, None]) * HD + d[None, :], mask=rr[:, None] < G, other=0.0)   # [R, HD]
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, HD], tl.float32)
    t0 = c * chunk
    for t in range(t0, tl.minimum(t0 + chunk, T), BT):
        tt = t + tl.arange(0, BT)
        msk = tt < T
        off = (h.to(tl.int64) * T + tt[:, None]) * HD + d[None, :]
        kk = tl.load(kc + off, mask=msk[:, None], other=0)
        vv = tl.load(vc + off, mask=msk[:, None], other=0)
        if KV8:
            kk = (kk.to(tl.float32) * tl.load(ks + h * T + tt, mask=msk, other=0.0)[:, None]).to(CDT)
            vv = (vv.to(tl.float32) * tl.load(vs + h * T + tt, mask=msk, other=0.0)[:, None]).to(CDT)
        s = tl.dot(qv, tl.trans(kk)) * scale
        s = tl.where(msk[None, :], s, -1e30)
        mn = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - mn[:, None])
        a = tl.exp(m - mn)
        l = l * a + tl.sum(p, 1)
        acc = acc * a[:, None] + tl.dot(p.to(CDT), vv)
        m = mn
    o = (h * nch + c) * R + rr
    tl.store(mo + o, m)
    tl.store(lo + o, l)
    tl.store(ao + o[:, None] * HD + d[None, :], acc)


@triton.jit
def k_attn_reduce(mo, lo, ao, out, NCH, G: tl.constexpr, R: tl.constexpr, HD: tl.constexpr):
    h = tl.program_id(0)
    r = tl.program_id(1)
    d = tl.arange(0, HD)
    M = -1e30
    for c in range(NCH):
        M = tl.maximum(M, tl.load(mo + (h * NCH + c) * R + r))
    L = 0.0
    acc = tl.zeros([HD], tl.float32)
    for c in range(NCH):
        o = (h * NCH + c) * R + r
        a = tl.exp(tl.load(mo + o) - M)
        L += tl.load(lo + o) * a
        acc += tl.load(ao + o * HD + d) * a
    tl.store(out + (h * G + r) * HD + d, acc / L, mask=r < G)


def run_attn(quick):
    w_ = Writer("attn")
    HD = 128
    for hkv, hq in [(1, 8), (2, 16), (4, 32), (8, 32)]:
        G = hq // hkv
        for n_tok in [1, 4]:
            R = max(16, 1 << (G * n_tok - 1).bit_length())
            for T in [1024, 4096, 16384, 32768, 65536, 131072]:
                for kv8 in [1, 0]:
                    dt = torch.int8 if kv8 else torch.bfloat16
                    kc = torch.randint(-100, 100, (hkv, T, HD), device="cuda").to(dt)
                    vc = torch.randint(-100, 100, (hkv, T, HD), device="cuda").to(dt)
                    ks = torch.rand(hkv, T, device="cuda") * 0.01
                    vs = torch.rand(hkv, T, device="cuda") * 0.01
                    q = torch.randn(hq * n_tok, HD, device="cuda", dtype=torch.bfloat16)
                    out = torch.empty(hq * n_tok, HD, device="cuda", dtype=torch.float32)
                    for nch in sorted({max(1, 84 // hkv), max(1, 168 // hkv), max(1, 42 // hkv)}):
                        chunk = -(-T // nch)
                        chunk = -(-chunk // 64) * 64
                        nch_eff = -(-T // chunk)
                        mo = torch.empty(hkv * nch_eff * R, device="cuda")
                        lo = torch.empty_like(mo)
                        ao = torch.empty(hkv * nch_eff * R, HD, device="cuda")

                        def f():
                            k_attn_part[(hkv, nch_eff)](q, kc, vc, ks, vs, mo, lo, ao, T, chunk, 0.088,
                                                        G=G * n_tok, R=R, HD=HD, BT=64, KV8=kv8, num_warps=8)
                            k_attn_reduce[(hkv, G * n_tok)](mo, lo, ao, out, nch_eff, G=G * n_tok, R=R, HD=HD)
                        by = 2 * hkv * T * HD * (1 if kv8 else 2) + (2 * hkv * T * 4 if kv8 else 0)
                        measure(w_, f, reps=5, trials=9, flush=True, hkv=hkv, hq=hq, n_tok=n_tok, T=T, kv8=kv8,
                                chunks=nch_eff, bytes=by, flops=4 * hq * n_tok * HD * T)
                    del kc, vc


# ============================================================== DeltaNet step
@triton.jit
def k_delta(S, q, k, v, ab, o, n_steps, DK: tl.constexpr, BV: tl.constexpr, DV: tl.constexpr,
            RESIDENT: tl.constexpr, BF16: tl.constexpr):
    h = tl.program_id(0)
    vb = tl.program_id(1)
    i = tl.arange(0, DK)
    j = vb * BV + tl.arange(0, BV)
    sp = S + h.to(tl.int64) * DK * DV + i[:, None] * DV + j[None, :]
    st = tl.load(sp).to(tl.float32)
    for t in range(n_steps):
        kk = tl.load(k + (t * tl.num_programs(0) + h) * DK + i).to(tl.float32)
        qq = tl.load(q + (t * tl.num_programs(0) + h) * DK + i).to(tl.float32)
        vv = tl.load(v + (t * tl.num_programs(0) + h) * DV + j).to(tl.float32)
        al = tl.load(ab + (t * tl.num_programs(0) + h) * 2)
        be = tl.load(ab + (t * tl.num_programs(0) + h) * 2 + 1)
        if not RESIDENT:
            st = tl.load(sp).to(tl.float32)
        sk = tl.sum(st * kk[:, None], 0)                                   # S^T k   [BV]
        st = al * (st - be * kk[:, None] * sk[None, :]) + be * kk[:, None] * vv[None, :]
        tl.store(o + (t * tl.num_programs(0) + h) * DV + j, tl.sum(st * qq[:, None], 0))
        if not RESIDENT:
            if BF16:
                tl.store(sp, st.to(CDT))
            else:
                tl.store(sp, st)
    if RESIDENT:
        if BF16:
            tl.store(sp, st.to(CDT))
        else:
            tl.store(sp, st)


def run_deltanet(quick):
    w_ = Writer("deltanet")
    for hv in [16, 32]:
        for dk in [64, 128, 256]:
            dv = dk
            for bf16 in [1, 0]:
                S = torch.randn(hv, dk, dv, device="cuda").to(torch.bfloat16 if bf16 else torch.float32)
                for BV in [16, 32, 64]:
                    if BV > dv or dk * BV > 128 * 64 * (2 if bf16 else 1):
                        continue
                    for resident, steps in [(0, 1), (1, 1), (1, 16), (1, 64)]:
                        q = torch.randn(steps, hv, dk, device="cuda")
                        k = torch.nn.functional.normalize(torch.randn(steps, hv, dk, device="cuda"), dim=-1)
                        v = torch.randn(steps, hv, dv, device="cuda")
                        ab = torch.rand(steps, hv, 2, device="cuda")
                        o = torch.empty(steps, hv, dv, device="cuda")
                        f = lambda: k_delta[(hv, dv // BV)](S, q, k, v, ab, o, steps, DK=dk, BV=BV, DV=dv,
                                                             RESIDENT=resident, BF16=bf16, num_warps=4)
                        sb = S.numel() * S.element_size()
                        r = measure(w_, f, reps=10, trials=9, hv=hv, dk=dk, bf16=bf16, BV=BV, resident=resident,
                                    steps=steps, state_bytes=sb, flops=6 * hv * dk * dv * steps,
                                    bytes=2 * sb * (1 if resident else steps))


# ============================================================== launch + sync
@triton.jit
def k_empty(x):
    pass


@triton.jit
def k_ring(flags, tout, iters, P):
    pid = tl.program_id(0)
    t0 = globaltimer()
    for it in range(iters):
        if pid != 0 or it != 0:
            tgt = it + 1 if pid != 0 else it
            v = tl.atomic_add(flags + pid, 0, sem="acquire", scope="gpu")
            while v < tgt:
                v = tl.atomic_add(flags + pid, 0, sem="acquire", scope="gpu")
        tl.atomic_add(flags + (pid + 1) % P, 1, sem="release", scope="gpu")
    t1 = globaltimer()
    tl.store(tout + pid * 2, t0)
    tl.store(tout + pid * 2 + 1, t1)


@triton.jit
def k_barrier(cnt, tout, iters, P):
    pid = tl.program_id(0)
    t0 = globaltimer()
    for it in range(iters):
        tl.atomic_add(cnt, 1, sem="release", scope="gpu")
        v = tl.atomic_add(cnt, 0, sem="acquire", scope="gpu")
        while v < P * (it + 1):
            v = tl.atomic_add(cnt, 0, sem="acquire", scope="gpu")
    t1 = globaltimer()
    tl.store(tout + pid * 2, t0)
    tl.store(tout + pid * 2 + 1, t1)


def run_launch_sync(quick):
    w_ = Writer("launch")
    x = torch.empty(1, device="cuda")
    for graph in [0, 1]:
        r = bench(lambda: k_empty[(1,)](x), reps=200, trials=9, graph=bool(graph))
        w_(graph=graph, grid=1, **r)
        r = bench(lambda: k_empty[(84 * 4,)](x), reps=200, trials=9, graph=bool(graph))
        w_(graph=graph, grid=336, **r)
    w_ = Writer("sync")
    iters = 2000
    tout = torch.zeros(84 * 2, dtype=torch.int64, device="cuda")
    for P in [2, 8, 21, 42, 84]:
        for _ in range(5):
            flags = torch.zeros(P, dtype=torch.int32, device="cuda")
            k_ring[(P,)](flags, tout, iters, P, num_warps=1)
            torch.cuda.synchronize()
            tt = tout[:2 * P].view(P, 2).cpu()
            span = (tt[:, 1].max() - tt[:, 0].min()).item() * 1e-9
            w_(kind="ring", P=P, iters=iters, t_hop_s=span / (iters * P))
            cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
            k_barrier[(P,)](cnt, tout, iters // 4, P, num_warps=1)
            torch.cuda.synchronize()
            tt = tout[:2 * P].view(P, 2).cpu()
            span = (tt[:, 1].max() - tt[:, 0].min()).item() * 1e-9
            w_(kind="barrier", P=P, iters=iters // 4, t_barrier_s=span / (iters // 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="launch,sync,gemv,moe,attn,deltanet")
    a = ap.parse_args()
    env_record()
    only = a.only.split(",")
    if "launch" in only or "sync" in only:
        run_launch_sync(a.quick)
    if "gemv" in only:
        run_gemv(a.quick)
    if "moe" in only:
        run_moe(a.quick)
    if "attn" in only:
        run_attn(a.quick)
    if "deltanet" in only:
        run_deltanet(a.quick)
