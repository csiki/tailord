"""Row-batched int8 weight pass (HWOPT, 2026-11-17): Y[M, N] = X[M, K] @ W[N, K]^T * scale[N] for M = 16..128 rows.

The decode primitive the op model assumes: every int8 weight tile is read from DRAM once and multiplied with all M
rows on the tensor cores (tl.dot -> mma.sync m16n8k16, fp16 operands, fp32 accumulate). Skinny shapes (M <= 128,
N = 1–20k, K = 1–6k) leave a plain tiled GEMM with too few CTAs, so K is split across CTAs (SPLIT chosen to give
~4 CTAs per SM) and partial sums are added into an fp32 output with atomics; a tiny epilogue applies the per-channel
scale and casts to fp16. Weight tiles stream through a multi-stage cp.async pipeline (num_stages).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

SMS = 84


@triton.jit
def _rows_gemm_kernel(X, W, ACC, M, N, K, s_xm, s_wn, s_am, k_per_split,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * k_per_split
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for kk in range(k0, tl.minimum(k0 + k_per_split, K), BK):
        rk = kk + tl.arange(0, BK)
        x = tl.load(X + rm[:, None] * s_xm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(W + rn[:, None] * s_wn + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0)
        acc += tl.dot(x, tl.trans(w.to(tl.float16)))
    tl.atomic_add(ACC + rm[:, None] * s_am + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N), sem="relaxed")


@triton.jit
def _rows_gemm_wa_kernel(X, W, ACC, M, N, K, s_xm, s_wn, s_am, k_per_split,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Weights as the A operand: acc^T[BN, BM] += W[BN, BK] @ X^T[BK, BM] (no transpose of the dequantized tile)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * k_per_split
    acc = tl.zeros([BN, BM], dtype=tl.float32)
    for kk in range(k0, tl.minimum(k0 + k_per_split, K), BK):
        rk = kk + tl.arange(0, BK)
        w = tl.load(W + rn[:, None] * s_wn + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0)
        xt = tl.load(X + rm[None, :] * s_xm + rk[:, None], mask=(rm[None, :] < M) & (rk[:, None] < K), other=0.0)
        acc += tl.dot(w.to(tl.float16), xt)
    tl.atomic_add(ACC + rm[None, :] * s_am + rn[:, None], acc, mask=(rm[None, :] < M) & (rn[:, None] < N), sem="relaxed")


@triton.jit
def _scale_cast_kernel(ACC, S, Y, M, N, s_am, s_ym, BLOCK: tl.constexpr):
    """Row m, columns [pid_n * BLOCK, +BLOCK): y = acc * scale (fp16), then acc = 0 for the next call (graph-safe)."""
    m = tl.program_id(1)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = n < N
    a = tl.load(ACC + m * s_am + n, mask=msk, other=0.0)
    s = tl.load(S + n, mask=msk, other=0.0).to(tl.float32)
    tl.store(Y + m * s_ym + n, (a * s).to(tl.float16), mask=msk)
    tl.debug_barrier()
    tl.store(ACC + m * s_am + n, tl.zeros([BLOCK], dtype=tl.float32), mask=msk)


@triton.jit
def _epi_kernel(ACC, S, Y, RES, M, N, s_am, s_ym, s_rm, GLU: tl.constexpr, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    """Fused epilogue (row m, output columns [pid_n * BLOCK, +BLOCK)), then acc = 0 (graph-safe):
    GLU: acc holds [up | gate] (2N columns) -> y = silu(gate * s_g) * (up * s_u); else y = acc * s;
    HAS_RES: y += RES (may alias Y: in-place residual stream)."""
    m = tl.program_id(1)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = n < N
    a = tl.load(ACC + m * s_am + n, mask=msk, other=0.0) * tl.load(S + n, mask=msk, other=0.0).to(tl.float32)
    if GLU:
        g = tl.load(ACC + m * s_am + N + n, mask=msk, other=0.0) * tl.load(S + N + n, mask=msk, other=0.0).to(tl.float32)
        a = a * (g / (1.0 + tl.exp(-g)))
    if HAS_RES:
        a += tl.load(RES + m * s_rm + n, mask=msk, other=0.0).to(tl.float32)
    tl.store(Y + m * s_ym + n, a.to(tl.float16), mask=msk)
    tl.debug_barrier()
    tl.store(ACC + m * s_am + n, tl.zeros([BLOCK], dtype=tl.float32), mask=msk)
    if GLU:
        tl.store(ACC + m * s_am + N + n, tl.zeros([BLOCK], dtype=tl.float32), mask=msk)


def _epilogue(acc, scale, out, M, N, residual=None, glu=False):
    """out [M, N or N/2 (glu)] from the fp32 accumulator; see _epi_kernel."""
    No = N // 2 if glu else N
    if out is None:
        out = torch.empty(M, No, device=acc.device, dtype=torch.float16)
    res = residual if residual is not None else out
    blk = 1024
    _epi_kernel[(triton.cdiv(No, blk), M)](acc, scale, out, res, M, No, acc.stride(0), out.stride(0), res.stride(0),
                                           GLU=glu, HAS_RES=residual is not None, BLOCK=blk)
    return out


_ACC = {}
_TUNED = None


def _tuned(M, N, K):
    """Per-shape configs from scripts/hwopt/rows_gemm_tune.py (data/hwopt/rows_gemm_tune_M{16,64,128}_3090ti.json)."""
    global _TUNED
    if _TUNED is None:
        import json
        from pathlib import Path
        _TUNED = {}
        root = Path(__file__).resolve().parents[2] / "data/hwopt"
        for m in (16, 64, 128):
            f = root / f"rows_gemm_tune_M{m}_3090ti.json"
            if f.exists():
                _TUNED[m] = json.loads(f.read_text())
    for m in (16, 64, 128):
        if M <= m and m in _TUNED and f"{N}x{K}" in _TUNED[m]:
            c = _TUNED[m][f"{N}x{K}"]
            return {k: c[k] for k in ("wa", "BN", "BK", "num_warps", "num_stages", "ctas_per_sm")}
    return {}


def rows_gemm(x: torch.Tensor, data: torch.Tensor, scale: torch.Tensor, out: torch.Tensor | None = None,
              BN: int = 64, BK: int = 0, ctas_per_sm: int = 4, num_warps: int = 4, num_stages: int = 3, wa: bool = False,
              residual: torch.Tensor | None = None, glu: bool = False):
    """x fp16 [M, K]; data int8 [N, K] (row-major, per-output-channel symmetric); scale fp16/fp32 [N] -> fp16 [M, N].
    Fused epilogue: residual (out = x W^T + residual, may alias out); glu (data = [up; gate], out [M, N/2] =
    silu(x Wg^T) * (x Wu^T))."""
    M, K = x.shape
    N = data.shape[0]
    assert data.shape[1] == K and data.dtype == torch.int8 and M <= 128
    t = _tuned(M, N, K)
    if t:
        wa, BN, BK, num_warps, num_stages, ctas_per_sm = (t["wa"], t["BN"], t["BK"], t["num_warps"], t["num_stages"],
                                                          t["ctas_per_sm"])
    BM = max(16, triton.next_power_of_2(M))
    BK = BK or (128 if BM <= 32 else 64)       # shared memory: stages x (BM x BK fp16 + BN x BK int8) <= 99 KB
    ntile = triton.cdiv(N, BN)
    kt = triton.cdiv(K, BK)
    split = max(1, min(kt, (ctas_per_sm * SMS + ntile - 1) // ntile))
    k_per = triton.cdiv(kt, split) * BK
    split = triton.cdiv(K, k_per)
    key = (x.device, BM, N)
    acc = _ACC.get(key)
    if acc is None:
        acc = _ACC[key] = torch.zeros(BM, N, device=x.device, dtype=torch.float32)
    if out is None:
        out = torch.empty(M, N // 2 if glu else N, device=x.device, dtype=torch.float16)
    kern = _rows_gemm_wa_kernel if wa else _rows_gemm_kernel
    kern[(ntile, split)](x, data, acc, M, N, K, x.stride(0), data.stride(0), acc.stride(0), k_per,
                         BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
    if residual is not None or glu:
        return _epilogue(acc, scale, out, M, N, residual, glu)
    blk = 1024
    _scale_cast_kernel[(triton.cdiv(N, blk), M)](acc, scale, out, M, N, acc.stride(0), out.stride(0), BLOCK=blk)
    return out


# ----------------------------------------------------------------------------------- W8A8: int8 x int8 tensor cores
@triton.jit
def _quant_rows_kernel(X, X8, SX, K, s_x, s_x8, BK: tl.constexpr):
    """Per-row symmetric int8 quantisation of the activations: sx = absmax / 127, x8 = round(x / sx)."""
    r = tl.program_id(0)
    amax = tl.zeros([BK], dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        amax = tl.maximum(amax, tl.abs(tl.load(X + r * s_x + k, mask=k < K, other=0.0).to(tl.float32)))
    sx = tl.maximum(tl.max(amax, axis=0), 1e-6) / 127.0
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        v = tl.load(X + r * s_x + k, mask=k < K, other=0.0).to(tl.float32) / sx
        tl.store(X8 + r * s_x8 + k, tl.extra.cuda.libdevice.rint(v).to(tl.int8), mask=k < K)
    tl.store(SX + r, sx)


@triton.jit
def _rows_gemm_i8_kernel(X8, W, SX, SW, ACC, M, N, K, s_xm, s_wn, s_am, k_per_split,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """acc[BM, BN] += (X8[BM, BK] @ W[BN, BK]^T) as int32 on the int8 tensor cores; scaled to fp32 and added."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * k_per_split
    acc = tl.zeros([BM, BN], dtype=tl.int32)
    for kk in range(k0, tl.minimum(k0 + k_per_split, K), BK):
        rk = kk + tl.arange(0, BK)
        x = tl.load(X8 + rm[:, None] * s_xm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0)
        w = tl.load(W + rn[:, None] * s_wn + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0)
        acc += tl.dot(x, tl.trans(w))
    sx = tl.load(SX + rm, mask=rm < M, other=0.0)
    sw = tl.load(SW + rn, mask=rn < N, other=0.0).to(tl.float32)
    y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    tl.atomic_add(ACC + rm[:, None] * s_am + rn[None, :], y, mask=(rm[:, None] < M) & (rn[None, :] < N), sem="relaxed")


_Q = {}


def rows_gemm_w8a8(x: torch.Tensor, data: torch.Tensor, scale: torch.Tensor, out: torch.Tensor | None = None,
                   x8=None, sx=None, BN: int = 64, BK: int = 128, ctas_per_sm: int = 4, num_warps: int = 4,
                   num_stages: int = 3, residual: torch.Tensor | None = None, glu: bool = False):
    """W8A8 row GEMM: per-row int8 activations (quantised here unless x8 / sx are passed - one quantisation can
    feed several GEMMs of the same input), int8 weights, int32 mma, fp16 out."""
    M, K = x.shape
    N = data.shape[0]
    assert data.shape[1] == K and data.dtype == torch.int8 and M <= 128
    BM = max(16, triton.next_power_of_2(M))
    if x8 is None:
        key = (x.device, M, K)
        if key not in _Q:
            _Q[key] = (torch.empty(M, K, device=x.device, dtype=torch.int8), torch.empty(M, device=x.device, dtype=torch.float32))
        x8, sx = _Q[key]
        _quant_rows_kernel[(M,)](x, x8, sx, K, x.stride(0), x8.stride(0), BK=1024, num_warps=4)
    ntile = triton.cdiv(N, BN)
    kt = triton.cdiv(K, BK)
    split = max(1, min(kt, (ctas_per_sm * SMS + ntile - 1) // ntile))
    k_per = triton.cdiv(kt, split) * BK
    split = triton.cdiv(K, k_per)
    key = (x.device, BM, N)
    acc = _ACC.get(key)
    if acc is None:
        acc = _ACC[key] = torch.zeros(BM, N, device=x.device, dtype=torch.float32)
    if out is None:
        out = torch.empty(M, N // 2 if glu else N, device=x.device, dtype=torch.float16)
    _rows_gemm_i8_kernel[(ntile, split)](x8, data, sx, scale, acc, M, N, K, x8.stride(0), data.stride(0), acc.stride(0), k_per,
                                         BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
    ones = _ONES.get((x.device, N))
    if ones is None:
        ones = _ONES[(x.device, N)] = torch.ones(N, device=x.device, dtype=torch.float32)
    if residual is not None or glu:
        return _epilogue(acc, ones, out, M, N, residual, glu)
    blk = 1024
    _scale_cast_kernel[(triton.cdiv(N, blk), M)](acc, ones, out, M, N, acc.stride(0), out.stride(0), BLOCK=blk)
    return out


_ONES = {}


# ------------------------------------------------------------------ K-major weights (HWOPT 2026-11-17, measured faster)
# Weights repacked offline to [K, N] (int8, same per-output-channel scale): the loaded tile is directly the mma B operand
# (no transpose / layout shuffle of the dequantised tile). Measured on the 3090 Ti, 8704x2944: 32 rows 50.6 -> 36.9 µs
# (fp16 operands, lossless); 128 rows 105 -> 63 µs with int8 activations (W8A8, lossy).
@triton.jit
def _rows_gemm_kn_kernel(X, WT, SX, SW, ACC, M, N, K, s_xm, s_wk, s_am, k_per_split,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, I8: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * k_per_split
    if I8:
        acc = tl.zeros([BM, BN], dtype=tl.int32)
    else:
        acc = tl.zeros([BM, BN], dtype=tl.float32)
    for kk in range(k0, tl.minimum(k0 + k_per_split, K), BK):
        rk = kk + tl.arange(0, BK)
        x = tl.load(X + rm[:, None] * s_xm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0)
        w = tl.load(WT + rk[:, None] * s_wk + rn[None, :], mask=(rk[:, None] < K) & (rn[None, :] < N), other=0)
        if I8:
            acc += tl.dot(x, w)
        else:
            acc += tl.dot(x, w.to(tl.float16))
    if I8:
        sx = tl.load(SX + rm, mask=rm < M, other=0.0)
        sw = tl.load(SW + rn, mask=rn < N, other=0.0).to(tl.float32)
        y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    else:
        y = acc
    tl.atomic_add(ACC + rm[:, None] * s_am + rn[None, :], y, mask=(rm[:, None] < M) & (rn[None, :] < N), sem="relaxed")


_KN_TUNED = None
KN_DEFAULT = dict(BN=128, BK=64, num_warps=4, num_stages=3, ctas_per_sm=1)


def _kn_cfg(M, N, K, i8):
    """Per-shape configs from scripts/hwopt/rows_gemm_kn_tune.py (data/hwopt/rows_gemm_kn_tune_3090ti.json)."""
    global _KN_TUNED
    if _KN_TUNED is None:
        import json
        from pathlib import Path
        f = Path(__file__).resolve().parents[2] / "data/hwopt/rows_gemm_kn_tune_3090ti.json"
        _KN_TUNED = json.loads(f.read_text()) if f.exists() else {}
    for m in (16, 32, 64, 128):
        c = _KN_TUNED.get(f"{m}|{N}x{K}|{int(i8)}")
        if M <= m and c:
            return {k: c[k] for k in KN_DEFAULT}
    return dict(KN_DEFAULT)


def rows_gemm_kn(x: torch.Tensor, wt: torch.Tensor, scale: torch.Tensor, out: torch.Tensor | None = None,
                 i8: bool = False, cfg: dict | None = None):
    """x fp16 [M, K]; wt int8 [K, N] (K-major repack of a per-output-channel int8 weight); scale [N] -> fp16 [M, N].
    i8=True quantises x per row to int8 and uses the int8 tensor cores (W8A8, lossy)."""
    M, K = x.shape
    N = wt.shape[1]
    assert wt.shape[0] == K and wt.dtype == torch.int8 and M <= 128
    c = cfg or _kn_cfg(M, N, K, i8)
    BM = max(16, triton.next_power_of_2(M))
    BN, BK = c["BN"], c["BK"]
    ntile = triton.cdiv(N, BN)
    kt = triton.cdiv(K, BK)
    split = max(1, min(kt, (c["ctas_per_sm"] * SMS + ntile - 1) // ntile))
    k_per = triton.cdiv(kt, split) * BK
    split = triton.cdiv(K, k_per)
    key = (x.device, BM, N)
    acc = _ACC.get(key)
    if acc is None:
        acc = _ACC[key] = torch.zeros(BM, N, device=x.device, dtype=torch.float32)
    if out is None:
        out = torch.empty(M, N, device=x.device, dtype=torch.float16)
    if i8:
        qk = (x.device, M, K)
        if qk not in _Q:
            _Q[qk] = (torch.empty(M, K, device=x.device, dtype=torch.int8), torch.empty(M, device=x.device, dtype=torch.float32))
        x8, sx = _Q[qk]
        _quant_rows_kernel[(M,)](x, x8, sx, K, x.stride(0), x8.stride(0), BK=1024, num_warps=4)
        xin, s_out = x8, _ONES.get((x.device, N))
        if s_out is None:
            s_out = _ONES[(x.device, N)] = torch.ones(N, device=x.device, dtype=torch.float32)
    else:
        xin, sx, s_out = x, scale, scale
    _rows_gemm_kn_kernel[(ntile, split)](xin, wt, sx, scale, acc, M, N, K, xin.stride(0), wt.stride(0), acc.stride(0), k_per,
                                         BM=BM, BN=BN, BK=BK, I8=i8, num_warps=c["num_warps"], num_stages=c["num_stages"])
    _scale_cast_kernel[(triton.cdiv(N, 1024), M)](acc, s_out, out, M, N, acc.stride(0), out.stride(0), BLOCK=1024)
    return out
