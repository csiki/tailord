"""Exact bound-pruned lm_head (docs/head_pruned.md): proxy GEMV + rigorous per-row error bound + exact recompute of the
rows that can still win. The argmax / Gumbel sample of the masked logits equals that of the full head bit for bit.

Per step (T verify rows, all CUDA-graph safe: fixed buffers, device-side counts):
  1. proxy logits  pl = fp16(fp16(P1 x') + P2 x')   (two `gemv` calls: P1 = int4 RTN of the int8 head W, P2 = int2 RTN of
     the residual W - P1; RMSNorm fused as in the head GEMV)
  2. `_bound_kernel`: per (row t, chunk) max of the lower bounds  lo = pl - e,  e_i = c_i ||x*_t|| + 2^-10 |pl| + ABS
     (greedy: fp16(lo); sampling: the Gumbel score of fp16(lo) minus a rounding margin)
  3. `_select_kernel`: threshold = global max lower bound per row; candidates = rows whose upper bound reaches it in
     any of the T rows (union); compact list via one atomic per CTA; fills logits[:T] with -inf
  4. `exact_rows`: persistent copies of the three `oops.kernels.gemv` kernels with a row indirection: the candidate
     rows are computed with the *same* per-row arithmetic (same config, same helpers, same reduction trees) and
     written to their own columns of logits.
  5. the unchanged argmax_partial / sample_partial + finalize kernels.

c_i = r_i + alpha * ||w_i|| + beta * (||p1_i|| + ||p2_i||), r_i = ||w_i - p1_i - p2_i||_2 (fp64-exact on the kernels'
fp16 dequantized proxy weights), alpha / beta from the kernels' floating-point error (docs section 3).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .gemv import (EPW, FMT_ID, SMS, _dequant, _dot, _epilogue, _flush16, _half2, _mma, _rstd, _stage_x, _wa_reduce,
                   _wa_step, _wload, _wprep, _xk, _xpair, _xpairs, default_config)
from .quant import QWeight, quantize, unpack_q
from .step import _gumbel

U16 = 2.0 ** -11
THETA = 1.6e-3      # |x'_k / x*_k - 1| for the kernels' fp16 RMSNorm prologue (rstd rounded to fp16, 2 fp16 products)
ABS_SLACK = 2e-3    # absolute terms (fp16 subnormal products / accumulators)
SAFETY = 1.25       # on all floating-point terms
SCORE_REL = 2.0 ** -16  # Gumbel score: my evaluation vs sample_partial's (fma contraction / log implementation)


# ===================================================================================== error model
def gamma_of(fmt: str, cfg: dict) -> float:
    """Relative error bound of one GEMV row (|a - sum w x'| <= gamma * sum |w x'|) for a config of oops.kernels.gemv."""
    P = EPW[fmt] // 2
    fp32 = 2e-4  # fp32 accumulation over K <= 8192 (recursive / tree) + epilogue scale
    if not cfg.get("MMA"):
        return min(P, 4) * U16 / (1 - 4 * U16) + fp32  # f16x2 chains of <= 4 products per half, fp32 sum
    if cfg.get("WA") and cfg.get("ACC16") and not cfg.get("GP"):
        # fp16 accumulator over CH tiles x P/2 mma per tile; each mma rounds its fp16 result (RZ worst case: 2u)
        return int(cfg.get("CH", 1)) * max(1, P // 2) * 2 * U16 + fp32
    if cfg.get("GP") and cfg.get("ACC16"):
        return 2 * max(1, 2 * int(cfg.get("V", 4))) * 2 * U16 + fp32
    return 1e-3 + fp32  # fp32-accumulate mma (exact products, truncated alignment ~2^-23 per add)


def resolve_config(fmt: str, N: int, K: int, B: int, group: int, cfg: dict | None, rmsnorm=True) -> dict:
    c = dict(default_config(fmt, N, K, B, group or 128, rmsnorm=rmsnorm))
    if cfg:
        c.update(cfg)
    return c


# ===================================================================================== proxy construction
def _deq_exact(qw: QWeight) -> torch.Tensor:
    """fp32 weights exactly as the GEMV kernel uses them: int8 -> q * scale (real); int2/3/4 -> fp16(q*s + b)
    (fma.rn.f16x2: one rounding; computed in fp64)."""
    if qw.fmt == "int8":
        from .quant import deinterleave_k
        return deinterleave_k(qw.data, 2).double() * qw.scale.double()[:, None]
    q = unpack_q(qw).double().reshape(qw.N, qw.K // qw.group, qw.group)
    s, b = qw.sz[..., 0].double(), qw.sz[..., 1].double()
    return (q * s[..., None] + b[..., None]).reshape(qw.N, qw.K).half().double()


def _cat(parts: list[QWeight]) -> QWeight:
    p0 = parts[0]
    if len(parts) == 1:
        return p0
    return QWeight(p0.fmt, sum(q.N for q in parts), p0.K, torch.cat([q.data for q in parts]),
                   scale=torch.cat([q.scale for q in parts]) if p0.scale is not None else None,
                   sz=torch.cat([q.sz for q in parts]) if p0.sz is not None else None, group=p0.group, sym=p0.sym)


def parse_spec(spec: str) -> list[tuple[str, int]]:
    """"int4g256+int2g256" -> [("int4", 256), ("int2", 256)] (group default 128)."""
    out = []
    for p in spec.split("+"):
        f, g = (p.split("g") + ["128"])[:2]
        out.append((f, int(g)))
    return out


@torch.no_grad()
def build_proxy(w: QWeight, spec: str = "int4g256+int2g256", chunk: int = 8192):
    """-> (proxy QWeights [stage 1, stage 2, ...], norms dict of fp64 per-row norms: r, w, p (sum of stage norms))."""
    stages = parse_spec(spec)
    parts = [[] for _ in stages]
    r = torch.empty(w.N, dtype=torch.float64, device=w.data.device)
    wn, pn = torch.empty_like(r), torch.empty_like(r)
    for r0 in range(0, w.N, chunk):
        sub = QWeight(w.fmt, min(chunk, w.N - r0), w.K, w.data[r0:r0 + chunk],
                      scale=w.scale[r0:r0 + chunk] if w.scale is not None else None,
                      sz=w.sz[r0:r0 + chunk] if w.sz is not None else None, group=w.group, sym=w.sym)
        W = _deq_exact(sub)
        res = W.clone()
        pnorm = torch.zeros(W.shape[0], dtype=torch.float64, device=W.device)
        for k, (f, g) in enumerate(stages):
            q = quantize(res.float(), f, group=g, sym=False)
            P = _deq_exact(q)
            parts[k].append(q)
            res -= P
            pnorm += P.norm(dim=1)
            del P
        r[r0:r0 + chunk] = res.norm(dim=1)
        wn[r0:r0 + chunk] = W.norm(dim=1)
        pn[r0:r0 + chunk] = pnorm
        del W, res
    return [_cat(p) for p in parts], dict(r=r, w=wn, p=pn)


def row_coef(norms: dict, gamma_exact: float, gamma_proxy: float) -> torch.Tensor:
    """c_i (fp32, rounded up): |a_i - pl_i| <= c_i ||x*|| + 2^-10 |pl_i| + ABS_SLACK."""
    alpha = SAFETY * (THETA + gamma_exact * (1 + THETA))
    beta = SAFETY * (THETA + gamma_proxy * (1 + THETA)) + 1.01 * U16
    c = norms["r"] * (1 + 1e-6) + alpha * norms["w"] + beta * norms["p"]
    c32 = c.float()
    return torch.where(c32.double() < c, torch.nextafter(c32, torch.full_like(c32, float("inf"))), c32).contiguous()


# ===================================================================================== bound / select (Triton)
@triton.jit
def _xnorm(H, G, t, s_h, d, eps, DP: tl.constexpr):
    """||x*_t||_2 (x* = h * rsqrt(mean h^2 + eps) * g, exact-real reference vector), inflated by 1e-4."""
    k = tl.arange(0, DP)
    km = k < d
    h = tl.load(H + t * s_h + k, mask=km, other=0.0).to(tl.float32)
    g = tl.load(G + k, mask=km, other=0.0).to(tl.float32)
    rs = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / d + eps)
    x = h * rs * g
    return tl.sqrt(tl.sum(x * x, axis=0)) * 1.0001


@triton.jit
def _score(v16, invt, seed, p, n, SIGN: tl.constexpr):
    """Gumbel score of the fp16-rounded bound v16 (fp32 holding an fp16 value), widened by the rounding margin."""
    g = _gumbel(seed, p, n)
    s = v16 * invt + g
    return s + SIGN * (2.0 ** -16) * (tl.abs(v16 * invt) + tl.abs(g) + 1.0)


@triton.jit
def _bound_kernel(PL, C, H, G, PM, CNT, s_pl, s_h, V, d, eps, NCH, POSP, pos_off, SEED, INVT, ABS,
                  BLOCK: tl.constexpr, DP: tl.constexpr, SAMPLE: tl.constexpr):
    ch = tl.program_id(0)
    t = tl.program_id(1)
    if (ch == 0) & (t == 0):
        tl.store(CNT, 0)
    xn = _xnorm(H, G, t, s_h, d, eps, DP)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    nm = n < V
    lt = tl.load(PL + t * s_pl + n, mask=nm, other=0.0).to(tl.float32)
    c = tl.load(C + n, mask=nm, other=0.0)
    e = c * xn + tl.abs(lt) * (2.0 ** -10) + ABS
    lo = (lt - e).to(tl.float16).to(tl.float32)  # rounding is monotone: fp16(a) >= fp16(lo) for a >= lo
    if SAMPLE:
        lo = _score(lo, tl.load(INVT), tl.load(SEED), tl.load(POSP) + pos_off + t, n, -1.0)
    lo = tl.where(nm, lo, float("-inf"))
    tl.store(PM + t * NCH + ch, tl.max(lo, axis=0))


@triton.jit
def _select_kernel(PL, C, H, G, PM, IDX, CNT, LG, s_pl, s_h, s_lg, V, d, eps, NCH, POSP, pos_off, SEED, INVT, ABS,
                   T: tl.constexpr, BLOCK: tl.constexpr, DP: tl.constexpr, BLOCK_C: tl.constexpr,
                   SAMPLE: tl.constexpr):
    ch = tl.program_id(0)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    nm = n < V
    c = tl.load(C + n, mask=nm, other=0.0)
    cc = tl.arange(0, BLOCK_C)
    cand = n < 0
    for t in tl.static_range(T):
        lmax = tl.max(tl.load(PM + t * NCH + cc, mask=cc < NCH, other=float("-inf")), axis=0)
        xn = _xnorm(H, G, t, s_h, d, eps, DP)
        lt = tl.load(PL + t * s_pl + n, mask=nm, other=0.0).to(tl.float32)
        hi = (lt + (c * xn + tl.abs(lt) * (2.0 ** -10) + ABS)).to(tl.float16).to(tl.float32)
        if SAMPLE:
            hi = _score(hi, tl.load(INVT), tl.load(SEED), tl.load(POSP) + pos_off + t, n, 1.0)
        cand = cand | (~(hi < lmax))  # NaN anywhere -> candidate (safe)
        tl.store(LG + t * s_lg + n, tl.full([BLOCK], float("-inf"), tl.float16), mask=nm)
    cand = cand & nm
    ci = cand.to(tl.int32)
    k = tl.cumsum(ci, axis=0)
    tot = tl.sum(ci, axis=0)
    base = tl.atomic_add(CNT, tot)
    tl.store(IDX + base + k - 1, n, mask=cand)


# ===================================================================================== exact rows (Gluon, persistent)
@gluon.jit
def _phys(ROWS, cnt, l, N):
    """Logical candidate slot l -> (physical row clamped for loads, physical row or N (= masked) for stores)."""
    ok = l < cnt
    p = gl.load(ROWS + l, mask=ok, other=0)
    return gl.minimum(p, N - 1), gl.where(ok, p, N)


@gluon.jit
def exact_cc_kernel(X16, X32, NW32, W, S, Y, ROWS, CNT, STATS, B, N, K, row_stride, stride_xb, stride_yb, eps,
                    FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                    R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
                    num_warps: gl.constexpr, KP: gl.constexpr = 0, KTP: gl.constexpr = 0):
    """gemv_kernel (CUDA-core, RMSNORM, SPLIT_K = 1, no gate / bias / residual) on rows ROWS[0:CNT], persistent.
    Same layouts, prologue (KP / KTP), per-tile accumulation order and epilogue as the original: bit-identical rows."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    cnt = gl.load(CNT)
    if pid == 0:
        gl.atomic_add(STATS, cnt.to(gl.int64))
        gl.atomic_max(STATS + 1, cnt.to(gl.int64))
        gl.atomic_add(STATS + 2, 1)
    ntile = (cnt + BN - 1) // BN
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    xk = _xk(j_x, P)
    xp = X32 + bb * stride_xb + xk
    gp = NW32 + xk
    xm = bb < B
    KT = (K // (2 * P)) // CW
    r2 = gl.zeros([BB, 1], gl.int32, layout=LX)
    STAGED: gl.constexpr = KTP > 0
    XS = r2
    if STAGED:
        XS = _stage_x(X32, NW32, gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]), B, K, KT, stride_xb, eps, P,
                      CW, BB, KTP, num_warps)
        gl.thread_barrier()
    else:
        rstd = gl.convert_layout(_rstd(X16, B, K, stride_xb, eps, BB, num_warps, KP), gl.SliceLayout(1, LX))
        r2 = gl.expand_dims(_half2(rstd), 1)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    for tile in range(pid, ntile, nprog):
        n_w = tile * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
        pl_, _u = _phys(ROWS, cnt, n_w, N)
        nn = gl.expand_dims(pl_, 1)
        prep = _wprep(W, S, nn, j_w, K, row_stride, FMT, P, GROUP)
        acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
        for t in range(0, KT):
            raw = _wload(prep, t, CW, FMT, P, GROUP)
            xs = _xpairs(xp, gp, t, r2, xm, XS, P, CW, True, STAGED, LX)
            acc += _dot(_dequant(raw, FMT), xs, P)
        y = gl.sum(acc, axis=2)
        _l, ps = _phys(ROWS, cnt, tile * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), N)
        ni = gl.expand_dims(ps, 0)
        _epilogue(y, y, bi, ni, B, N, S, S, Y, Y, Y, 0, stride_yb, FMT, False, False, False)


@gluon.jit
def exact_mma_kernel(X16, X32, NW32, W, S, Y, ROWS, CNT, STATS, B, N, K, row_stride, stride_xb, stride_yb, eps,
                     FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                     R: gl.constexpr, V: gl.constexpr, num_warps: gl.constexpr):
    """gemv_mma_kernel (tensor-core, x padded as A) on rows ROWS[0:CNT], persistent; bit-identical rows."""
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [num_warps, 1], [1, 0])
    BN: gl.constexpr = R * 8 * num_warps
    CW: gl.constexpr = V * 4
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    cnt = gl.load(CNT)
    if pid == 0:
        gl.atomic_add(STATS, cnt.to(gl.int64))
        gl.atomic_max(STATS + 1, cnt.to(gl.int64))
        gl.atomic_add(STATS + 2, 1)
    ntile = (cnt + BN - 1) // BN
    i = gl.arange(0, BN, layout=gl.SliceLayout(1, L))
    gb = gl.expand_dims((i // R) % 8, 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, L)), 0)
    xk = _xk(j_w, P)
    xp = X32 + gb * stride_xb + xk
    gp = NW32 + xk
    xm = gb < B
    LQ: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
    rstd = gl.convert_layout(_rstd(X16, B, K, stride_xb, eps, BB, num_warps), gl.SliceLayout(0, LQ))
    iq = gl.arange(0, BN, layout=gl.SliceLayout(1, LQ))
    bq = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ))
    hit = gl.expand_dims((iq // R) % 8, 1) == gl.expand_dims(bq, 0)
    rrow = gl.sum(gl.where(hit, gl.expand_dims(rstd, 0), 0.0), axis=1)
    r2 = gl.expand_dims(_half2(gl.convert_layout(rrow, gl.SliceLayout(1, L))), 1)
    KT = (K // (2 * P)) // CW
    for tile in range(pid, ntile, nprog):
        pl_, _u = _phys(ROWS, cnt, tile * BN + i, N)
        nn = gl.expand_dims(pl_, 1)
        prep = _wprep(W, S, nn, j_w, K, row_stride, FMT, P, GROUP)
        a0 = gl.zeros([BN, CW], gl.float32, layout=L)
        a1 = gl.zeros([BN, CW], gl.float32, layout=L)
        for t in range(0, KT):
            raw = _wload(prep, t, CW, FMT, P, GROUP)
            xs = (_xpair(xp, gp, t, r2, xm, 0, P, CW, True),)
            for p in gl.static_range(1, P):
                xs = xs + (_xpair(xp, gp, t, r2, xm, p, P, CW, True),)
            a0, a1 = _mma(_dequant(raw, FMT), xs, a0, a1, P)
        y0 = gl.sum(gl.reshape(a0, [BN, 4, V]), axis=2)
        y1 = gl.sum(gl.reshape(a1, [BN, 4, V]), axis=2)
        y = gl.join(y0, y1)
        LO: gl.constexpr = y.type.layout
        ii = gl.arange(0, BN, layout=gl.SliceLayout(1, gl.SliceLayout(2, LO)))
        tt = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LO)))
        cc = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, LO)))
        i3 = gl.expand_dims(gl.expand_dims(ii, 1), 2)
        t3 = gl.expand_dims(gl.expand_dims(tt, 0), 2)
        c3 = gl.expand_dims(gl.expand_dims(cc, 0), 1)
        bi = (i3 // R) % 8
        nl = tile * BN + (i3 % R) + R * (2 * t3 + c3) + (i3 // (8 * R)) * (8 * R)
        _l, ni = _phys(ROWS, cnt, nl, N)
        _epilogue(y, y, bi, ni, B, N, S, S, Y, Y, Y, 0, stride_yb, FMT, False, False, False)


@gluon.jit
def exact_mmaa_kernel(X16, X32, NW32, W, S, Y, ROWS, CNT, STATS, B, N, K, row_stride, stride_xb, stride_yb, eps,
                      FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                      R: gl.constexpr, V: gl.constexpr, num_warps: gl.constexpr, ACC16: gl.constexpr = False,
                      CH: gl.constexpr = 1, XR: gl.constexpr = 0, GP: gl.constexpr = False, WK: gl.constexpr = 1):
    """gemv_mmaa_kernel (weights as A; ACC16 / CH, XR, GP, WK) on rows ROWS[0:CNT], persistent; bit-identical rows.
    (STAGES / PF / PD / PS only change how the same words reach the registers: not reproduced.)"""
    WR: gl.constexpr = num_warps // WK
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [WR, WK], [1, 0])
    BH: gl.constexpr = R * 8 * WR
    BN: gl.constexpr = 2 * BH
    CW: gl.constexpr = V * 4 * WK
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    cnt = gl.load(CNT)
    if pid == 0:
        gl.atomic_add(STATS, cnt.to(gl.int64))
        gl.atomic_max(STATS + 1, cnt.to(gl.int64))
        gl.atomic_add(STATS + 2, 1)
    ntile = (cnt + BN - 1) // BN
    i = gl.arange(0, BH, layout=gl.SliceLayout(1, L))
    gq = (i // R) % 8
    mb = (i % R) + R * (i // (8 * R))
    gb = gl.expand_dims(gq, 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, L)), 0)
    xk = _xk(j_w, P)
    xp = X32 + gb * stride_xb + xk
    gp = NW32 + xk
    xm = gb < B
    KT = (K // (2 * P)) // CW
    r2 = gl.zeros([BH, 1], gl.int32, layout=L)
    rsx = _rstd(X16, B, K, stride_xb, eps, BB, num_warps) if XR < 2 else 0.0
    if not XR:
        LQ: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
        rstd = gl.convert_layout(rsx, gl.SliceLayout(0, LQ))
        iq = gl.arange(0, BH, layout=gl.SliceLayout(1, LQ))
        bq = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ))
        hit = gl.expand_dims((iq // R) % 8, 1) == gl.expand_dims(bq, 0)
        rrow = gl.sum(gl.where(hit, gl.expand_dims(rstd, 0), 0.0), axis=1)
        r2 = gl.expand_dims(_half2(gl.convert_layout(rrow, gl.SliceLayout(1, L))), 1)
    SS: gl.constexpr = XR == 2
    zi = gl.zeros([BH, CW], gl.int32, layout=L)
    z = gl.zeros([BH, CW], gl.float32, layout=L)
    A16: gl.constexpr = ACC16 and not GP
    for tile in range(pid, ntile, nprog):
        nlo = tile * BN + 16 * mb + gq
        pl_l, _u = _phys(ROWS, cnt, nlo, N)
        pl_h, _u2 = _phys(ROWS, cnt, nlo + 8, N)
        pl = _wprep(W, S, gl.expand_dims(pl_l, 1), j_w, K, row_stride, FMT, P, GROUP)
        ph = _wprep(W, S, gl.expand_dims(pl_h, 1), j_w, K, row_stride, FMT, P, GROUP)
        c = (z, z, z, z)
        h = (zi, zi, zi, zi)
        ss = z
        for t in range(0, KT):
            rl = _wload(pl, t, CW, FMT, P, GROUP)
            rh = _wload(ph, t, CW, FMT, P, GROUP)
            if A16:
                h, ss = _wa_step(rl, rh, xp, gp, t, r2, xm, h, ss, CW, FMT, P, True, True, XR, False, V, SS)
                if (t % CH == CH - 1) | (t == KT - 1):
                    c = _flush16(c, h)
                    h = (zi, zi, zi, zi)
            else:
                c, ss = _wa_step(rl, rh, xp, gp, t, r2, xm, c, ss, CW, FMT, P, True, ACC16, XR, GP, V, SS)
        y = _wa_reduce(c, BH, V, WK)
        LO: gl.constexpr = y.type.layout
        ii = gl.arange(0, BH, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, LO))))
        tt = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, LO))))
        cc = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, LO))))
        hh = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, LO))))
        i4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(ii, 1), 2), 3)
        t4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(tt, 0), 2), 3)
        c4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(cc, 0), 1), 3)
        h4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(hh, 0), 1), 2)
        bi = 2 * t4 + c4
        if SS:
            LQ2: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
            ssr = gl.convert_layout(gl.sum(ss, axis=1), gl.SliceLayout(1, LQ2))
            iq2 = gl.arange(0, BH, layout=gl.SliceLayout(1, LQ2))
            bq2 = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ2))
            hit2 = gl.expand_dims((iq2 // R) % 8, 1) == gl.expand_dims(bq2, 0)
            ssb = gl.sum(gl.where(hit2, gl.expand_dims(ssr, 1), 0.0), axis=0) / (R * WR)
            rsl = gl.rsqrt(ssb / K + eps)
        else:
            rsl = rsx
        if XR:
            rs = gl.reshape(rsl, [4, 2])
            rs = gl.convert_layout(rs, gl.SliceLayout(0, gl.SliceLayout(3, LO)))
            rs = gl.expand_dims(gl.expand_dims(rs, 0), 3)
            y = y * rs
        nl = tile * BN + 16 * ((i4 % R) + R * (i4 // (8 * R))) + (i4 // R) % 8 + 8 * h4
        _l, ni = _phys(ROWS, cnt, nl, N)
        _epilogue(y, y, bi, ni, B, N, S, S, Y, Y, Y, 0, stride_yb, FMT, False, False, False)


def exact_rows(x, qw: QWeight, rows, cnt, out, stats, *, norm_w, eps: float = 1e-6, config: dict | None = None,
               ctas: int | None = None):
    """out[:, rows[:cnt]] = gemv(x, qw, norm_w=norm_w, config=config)[:, rows[:cnt]], bit-identical, other columns
    untouched. rows int32 [>= cnt] (device), cnt int32 [1] (device), stats int64 [>= 3] (+= cnt, max cnt, steps)."""
    B, K = x.shape
    N, fmt = qw.N, qw.fmt
    assert norm_w is not None and K == qw.K and 1 <= B <= 8 and x.stride(1) == 1
    cfg = resolve_config(fmt, N, K, B, qw.group, config)
    mma = bool(cfg["MMA"])
    P = EPW[fmt] // 2
    R, V, nw = cfg["R"], cfg["V"], cfg["num_warps"]
    TR, TC = (8, 4) if mma else (cfg["TR"], cfg["TC"])
    wa = mma and bool(cfg.get("WA", 0))
    wk = int(cfg.get("WK", 1)) if wa else 1
    BN, CW = R * TR * (nw // wk) * (2 if wa else 1), V * TC * wk
    words = K // EPW[fmt]
    assert words % CW == 0
    KT = words // CW
    split = min(cfg["SPLIT_K"], KT)
    tps = triton.cdiv(KT, split)
    assert triton.cdiv(KT, tps) == 1, "exact_rows reproduces SPLIT_K = 1 configs only"
    BB = 8 if mma else triton.next_power_of_2(B)

    def i32(t):
        return t if t.dtype == torch.int32 else t.view(torch.int32)
    data = i32(qw.data)
    S = qw.scale if fmt == "int8" else i32(qw.sz)
    G = ctas or SMS * 12
    args = (x, i32(x), i32(norm_w), data, S, out, rows, cnt, stats, B, N, K, data.stride(0), x.stride(0) // 2,
            out.stride(0), eps)
    flags = dict(FMT=FMT_ID[fmt], P=P, GROUP=qw.group or 128, BB=BB, R=R, V=V, num_warps=nw)
    if wa:
        exact_mmaa_kernel[(G,)](*args, ACC16=bool(cfg.get("ACC16", 0)), CH=int(cfg.get("CH", 1)),
                                XR=int(cfg.get("XR", 0)), GP=bool(cfg.get("GP", 0)), WK=wk, **flags)
    elif mma:
        exact_mma_kernel[(G,)](*args, **flags)
    else:
        KP = triton.next_power_of_2(K) if K <= int(cfg.get("KP_MAX", 4096)) else 0
        KTP = 0
        if cfg.get("XS", 1):
            KTP = triton.next_power_of_2(KT)
            if KTP * P * BB * CW * 4 > int(cfg.get("XS_MAX", 32768)):
                KTP = 0
        exact_cc_kernel[(G,)](*args, TR=TR, TC=TC, KP=KP, KTP=KTP, **flags)
    return out


def _tile_ok(q: QWeight, B: int, cfg: dict) -> bool:
    """The tile-shape asserts of gemv() for config cfg (overrides of the default heuristic)."""
    c = resolve_config(q.fmt, q.N, q.K, B, q.group, cfg)
    P = EPW[q.fmt] // 2
    mma, wa = bool(c["MMA"]), bool(c["MMA"]) and bool(c.get("WA", 0))
    TC = 4 if mma else c["TC"]
    CW = c["V"] * TC * (int(c.get("WK", 1)) if wa else 1)
    words = q.K // EPW[q.fmt]
    return words % CW == 0 and (P == 1 or CW % (8 if P == 8 else 16) == 0) and \
        (P < 4 or (CW * 2 * P) % (q.group or 128) == 0)


# ===================================================================================== the pruned head
class PrunedHead:
    """Opt-in exact pruned lm_head for an int8 head `w` (oops.model.fast FastModel(head="pruned"))."""
    BLOCK = 4096

    def __init__(self, w: QWeight, norm_w: torch.Tensor, eps: float, T_max: int = 8, spec: str = "int4g256+int2g256",
                 gemv_cfg: dict | None = None, device="cuda"):
        assert w.fmt == "int8", "pruned head: int8 heads only (the proxy is a 4+2-bit RTN of the int8 rows)"
        self.w, self.norm_w, self.eps, self.spec = w, norm_w, eps, spec
        self.V, self.K = w.N, w.K
        self.proxies, self.norms = build_proxy(w, spec)
        self.gemv_cfg = gemv_cfg if gemv_cfg is not None else {}
        self.nch = triton.cdiv(self.V, self.BLOCK)
        z = lambda *s, dt=torch.float16: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        self.pl = z(T_max, self.V)
        self.pm = z(T_max, self.nch, dt=torch.float32)
        self.idx = z(self.V, dt=torch.int32)
        self.cnt = z(1, dt=torch.int32)
        self.stats = z(4, dt=torch.long)   # [sum cnt, max cnt, steps, -]
        self.coef: dict = {}
        self.gamma_proxy = 0.0

    # -- floating-point coefficients per exact-kernel config
    def proxy_key(self, q: QWeight, B: int, res: bool) -> str:
        return f"{q.fmt}|g{q.group}|N{q.N}|K{q.K}|B{B}|gate0|norm1|res{int(res)}"

    def head_key(self, B: int) -> str:
        w = self.w
        return f"{w.fmt}|g{w.group}|N{w.N}|K{w.K}|B{B}|gate0|norm1|res0"

    def proxy_cfg(self, k: int, B: int) -> dict:
        q = self.proxies[k]
        c = dict(self.gemv_cfg.get(self.proxy_key(q, B, k > 0)) or {})
        c.pop("ACC16", None)  # the bound assumes fp32 accumulation in the proxy GEMVs
        if not _tile_ok(q, B, c):  # e.g. the default heuristic with a tile narrower than a g256 group
            words = q.K // EPW[q.fmt]
            for TC in (32, 16, 8, 4):
                c = dict(MMA=False, R=1 if B == 1 else 2, V=4, TC=TC, TR=32 // TC, num_warps=4, SPLIT_K=1)
                if _tile_ok(q, B, c) and words % (4 * TC) == 0:
                    break
        return c

    def c_for(self, B: int) -> torch.Tensor:
        ge = gamma_of("int8", resolve_config("int8", self.V, self.K, B, 0, self.gemv_cfg.get(self.head_key(B))))
        gp = max(gamma_of(q.fmt, resolve_config(q.fmt, q.N, q.K, B, q.group, self.proxy_cfg(k, B)))
                 for k, q in enumerate(self.proxies))
        key = (round(ge, 9), round(gp, 9))
        if key not in self.coef:
            self.coef[key] = row_coef(self.norms, ge, gp)
        return self.coef[key]

    def proxy_bytes(self) -> int:
        return sum(q.nbytes() for q in self.proxies) + 4 * self.V

    # -- step ops
    def run(self, h, logits, *, pos=None, pos_off: int = 0, seed=None, invt=None, sample: bool = False,
            gemv=None):
        """h fp16 [T, K] (final residual), logits fp16 [T, V] (row stride V): masked exact logits."""
        from .gemv import gemv as _gemv
        gemv = gemv or _gemv
        T = h.shape[0]
        pl = self.pl[:T]
        for k, q in enumerate(self.proxies):
            gemv(h, q, out=pl, norm_w=self.norm_w, eps=self.eps, residual=pl if k else None,
                 config=self.proxy_cfg(k, T))
        self.bound_select(h, logits, T, pos=pos, pos_off=pos_off, seed=seed, invt=invt, sample=sample)
        exact_rows(h, self.w, self.idx, self.cnt, logits, self.stats, norm_w=self.norm_w, eps=self.eps,
                   config=self.gemv_cfg.get(self.head_key(T)))
        return logits

    def bound_select(self, h, logits, T, *, pos=None, pos_off=0, seed=None, invt=None, sample=False):
        c = self.c_for(T)
        d = h.shape[1]
        DP = triton.next_power_of_2(d)
        dummy = self.cnt
        sargs = (pos if pos is not None else dummy, pos_off, seed if seed is not None else dummy,
                 invt if invt is not None else self.pm)
        _bound_kernel[(self.nch, T)](self.pl, c, h, self.norm_w, self.pm, self.cnt, self.pl.stride(0), h.stride(0),
                                     self.V, d, self.eps, self.nch, *sargs, ABS_SLACK, BLOCK=self.BLOCK, DP=DP,
                                     SAMPLE=sample, num_warps=8)
        _select_kernel[(self.nch,)](self.pl, c, h, self.norm_w, self.pm, self.idx, self.cnt, logits,
                                    self.pl.stride(0), h.stride(0), logits.stride(0), self.V, d, self.eps, self.nch,
                                    *sargs, ABS_SLACK, T=T, BLOCK=self.BLOCK, DP=DP,
                                    BLOCK_C=triton.next_power_of_2(self.nch), SAMPLE=sample, num_warps=8)

    def summary(self) -> dict:
        s = self.stats.tolist()
        return dict(steps=s[2], mean_candidates=s[0] / max(1, s[2]), max_candidates=s[1],
                    proxy_MB=self.proxy_bytes() / 1e6, head_MB=self.w.nbytes() / 1e6, spec=self.spec)
