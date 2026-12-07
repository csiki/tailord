"""Quantized prefill GEMMs (M = chunk tokens, 16..8192) for the QWeight formats of `oops.kernels.quant`, sm_86.

    y = qgemm(x, qw)                         # x [M, K] fp16, qw int4 g128 / int8 / fp16 -> y [M, N] fp16
    y = qgemm_grouped(xs, qw, E, Ne, ...)    # MoE experts: rows sorted by expert (see moe_prefill)

Tensor-core GEMM (Triton tl.dot -> mma.sync m16n8k16, fp16 operands, fp32 accumulate, cp.async multi-stage
pipeline via num_stages) with the weight tile dequantized in registers:

* **K order.** The packed formats store K block-interleaved (quant.py: physical (word j, pair p, half h) holds logical
  element 2*(BW p + j) + h, and int4 nibbles are permuted inside a word). A GEMM reduces over K, so instead of
  un-permuting the weights in the kernel we feed the *activations* in the physical order: `x_phys = x[:, perm]`
  (one gather per activation, `perm_k(fmt, K)`), and the kernel unpacks word w, nibble i to tile column 8 w + i
  (int4) / reads the int8 bytes as stored. Same products, different fp32 summation order.
* **int4** (asym/sym, group G >= BK, G % BK == 0): w = (q * s + b) in fp32, rounded to fp16 - bit-identical to
  `dequantize(qw).half()`, i.e. to the dense weight the reference path multiplies with.
* **int8** (per-output-channel): the int8 codes are exact in fp16; the scale is applied to the fp32 accumulator in
  the epilogue (the reference rounds q * s to fp16 first: difference = weight rounding, ~2^-12 relative).
* **fp16**: plain.

`qgemm_grouped`: one launch over all (expert, M-tile) work items of a MoE layer. Rows of `x` are sorted by
expert; `tile_e[t]`, `tile_r0[t]`, `tile_r1[t]` give tile t's expert and row range; the weight rows are
`qw` rows [e * Ne, (e + 1) * Ne). Optional fused SwiGLU (gate and up tiles in one CTA: y = silu(x Wg^T) * (x Wu^T),
rounded to fp16 at the same points as the reference: silu(g16) * u16) and a per-row output scale (routing weight).
"""
from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from .quant import PERM4, QWeight, block_words

FMT_ID = {"fp16": 0, "int8": 1, "int4": 2}


# ----------------------------------------------------------------------------- activation K permutation
@functools.lru_cache(maxsize=64)
def _perm_cpu(fmt: str, K: int) -> torch.Tensor:
    """perm [K] long: x_phys[:, p] = x[:, perm[p]] for the kernel's tile column order of format fmt."""
    if fmt == "fp16":
        return torch.arange(K)
    if fmt == "int8":
        P, epw, inv = 2, 4, list(range(4))          # 4 bytes per "word", stored in element order
    elif fmt == "int4":
        P, epw = 4, 8
        inv = [PERM4.index(i) for i in range(8)]    # nibble i holds word-local element inv[i]
    else:
        raise ValueError(fmt)
    BW = block_words(P)
    blk = 2 * P * BW
    p = torch.arange(K)
    b, r = p // blk, p % blk
    j, i = r // epw, r % epw                        # word in block, slot in word
    e = torch.tensor(inv)[i]                        # word-local element = 2 * pair + half
    return b * blk + 2 * (BW * (e // 2) + j) + e % 2


_PERM_DEV: dict = {}


def perm_k(fmt: str, K: int, device) -> torch.Tensor:
    key = (fmt, K, str(device))
    t = _PERM_DEV.get(key)
    if t is None:
        t = _PERM_DEV[key] = _perm_cpu(fmt, K).to(device)
    return t


def to_phys(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """x [..., K] -> x in the kernel's K order for weight format fmt (a copy; fp16 formats: x itself)."""
    if fmt == "fp16":
        return x
    K = x.shape[-1]
    return x.index_select(-1, perm_k(fmt, K, x.device))


# ----------------------------------------------------------------------------- kernel
@triton.jit
def _load_w(W, S, rows, rmask, k0, K, offs_k, offs_kw, FMT: tl.constexpr, GROUP: tl.constexpr, BK: tl.constexpr,
            WT: tl.constexpr, DQ16: tl.constexpr):
    """Dequantized weight tile [BK, BN] fp16 (weight rows `rows`, physical K columns k0 .. k0 + BK).
    WT = 0: load [BN, BK(/8)] (K contiguous) and transpose in registers; WT = 1: load [BK(/8), BN] directly.
    DQ16 (int4): dequantize with fp16 math (q * s + b rounded once by the fp16 FMA) instead of fp32 (exact = the
    reference's dequantize().half())."""
    if FMT == 2:
        KW = K // 8
        NG = K // GROUP
        sp = S + (rows.to(tl.int64) * NG + k0 // GROUP) * 2
        if DQ16:
            s = tl.load(sp, mask=rmask, other=0.0)
            b = tl.load(sp + 1, mask=rmask, other=0.0)
        else:
            s = tl.load(sp, mask=rmask, other=0.0).to(tl.float32)
            b = tl.load(sp + 1, mask=rmask, other=0.0).to(tl.float32)
        if WT:
            w = tl.load(W + rows[None, :].to(tl.int64) * KW + (k0 // 8 + offs_kw)[:, None], mask=rmask[None, :],
                        other=0)                                           # [BK/8, BN] int32
            sh = (tl.arange(0, 8) * 4)[None, :, None]
            q = (w[:, None, :] >> sh) & 15                                 # [BK/8, 8, BN]
            q = tl.reshape(q, (BK, w.shape[1]))
            if DQ16:
                wt = q.to(tl.float16) * s[None, :] + b[None, :]
            else:
                wt = (q.to(tl.float32) * s[None, :] + b[None, :]).to(tl.float16)
        else:
            w = tl.load(W + rows[:, None].to(tl.int64) * KW + (k0 // 8 + offs_kw)[None, :], mask=rmask[:, None],
                        other=0)                                           # [BN, BK/8] int32
            sh = (tl.arange(0, 8) * 4)[None, None, :]
            q = (w[:, :, None] >> sh) & 15                                 # [BN, BK/8, 8]
            q = tl.reshape(q, (w.shape[0], BK))
            if DQ16:
                wt = tl.trans(q.to(tl.float16) * s[:, None] + b[:, None])
            else:
                wt = tl.trans((q.to(tl.float32) * s[:, None] + b[:, None]).to(tl.float16))
    elif FMT == 1:
        if WT:
            wt = tl.load(W + rows[None, :].to(tl.int64) * K + (k0 + offs_k)[:, None], mask=rmask[None, :],
                         other=0).to(tl.float16)
        else:
            wt = tl.trans(tl.load(W + rows[:, None].to(tl.int64) * K + (k0 + offs_k)[None, :], mask=rmask[:, None],
                                  other=0).to(tl.float16))
    else:
        if WT:
            wt = tl.load(W + rows[None, :].to(tl.int64) * K + (k0 + offs_k)[:, None], mask=rmask[None, :], other=0.0)
        else:
            wt = tl.trans(tl.load(W + rows[:, None].to(tl.int64) * K + (k0 + offs_k)[None, :], mask=rmask[:, None],
                                  other=0.0))
    return wt


@triton.jit
def qgemm_kernel(X, stride_xm, W, S, W2, S2, SC, SC2, Y, stride_ym, ROWSC, ROWIDX, OPERM,
                 TILE_E, TILE_R0, TILE_R1, M, N, K, ROW_OFF,
                 FMT: tl.constexpr, GROUP: tl.constexpr, GATED: tl.constexpr, GROUPED: tl.constexpr,
                 HAS_ROWSC: tl.constexpr, GATHER: tl.constexpr, PERM_OUT: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr, WT: tl.constexpr,
                 DQ16: tl.constexpr):
    """Y[m, n] = epi(sum_k X[m, k] W[row(n), k]). Dense: grid (cdiv(M, BM) * cdiv(N, BN)), GM-swizzled.
    Grouped: grid (n_tiles_m, cdiv(N, BN)); tile t covers rows TILE_R0[t] .. TILE_R1[t] of X / Y with expert
    TILE_E[t] (weight rows e * ROW_OFF + n). GATED: W = gate, W2 = up, y = silu(xWg) * xWu (each rounded to fp16
    first). HAS_ROWSC: y = (y_fp16 * ROWSC[m]) rounded (routing weight, reference order). GATHER: X row of output
    row m is ROWIDX[m]. PERM_OUT: column n is stored at OPERM[n] (to write the next GEMM's physical K order).
    Grouped tiles with r1 <= r0 are empty (fixed-size tile arrays, no host sync): no K loop, no store."""
    if GROUPED:
        t = tl.program_id(0)
        pid_n = tl.program_id(1)
        e = tl.load(TILE_E + t)
        r0 = tl.load(TILE_R0 + t)
        r1 = tl.load(TILE_R1 + t)
        offs_m = r0 + tl.arange(0, BM)
        mmask = offs_m < r1
        wrow0 = e * ROW_OFF
        kend = tl.where(r1 > r0, K, 0)
    else:
        pid = tl.program_id(0)
        npm = tl.cdiv(M, BM)
        npn = tl.cdiv(N, BN)
        width = GM * npn
        gid = pid // width
        first = gid * GM
        gsz = min(npm - first, GM)
        pid_m = first + (pid % width) % gsz
        pid_n = (pid % width) // gsz
        offs_m = pid_m * BM + tl.arange(0, BM)
        mmask = offs_m < M
        wrow0 = 0
        kend = K
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < N
    rows = wrow0 + offs_n
    offs_k = tl.arange(0, BK)
    offs_kw = tl.arange(0, BK // 8)
    if GATHER:
        xrow = tl.load(ROWIDX + offs_m, mask=mmask, other=0)
    else:
        xrow = offs_m
    xp = X + xrow[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if GATED:
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, kend, BK):
        a = tl.load(xp + k0, mask=mmask[:, None], other=0.0)
        wt = _load_w(W, S, rows, nmask, k0, K, offs_k, offs_kw, FMT, GROUP, BK, WT, DQ16)
        acc = tl.dot(a, wt, acc)
        if GATED:
            wt2 = _load_w(W2, S2, rows, nmask, k0, K, offs_k, offs_kw, FMT, GROUP, BK, WT, DQ16)
            acc2 = tl.dot(a, wt2, acc2)
    if FMT == 1:
        acc = acc * tl.load(SC + rows, mask=nmask, other=0.0).to(tl.float32)[None, :]
        if GATED:
            acc2 = acc2 * tl.load(SC2 + rows, mask=nmask, other=0.0).to(tl.float32)[None, :]
    y = acc.to(tl.float16)
    if GATED:
        g = y.to(tl.float32)
        y = (g / (1.0 + tl.exp(-g))).to(tl.float16) * acc2.to(tl.float16)
    if HAS_ROWSC:
        rs = tl.load(ROWSC + offs_m, mask=mmask, other=0.0)
        y = y * rs[:, None]
    if PERM_OUT:
        ocol = tl.load(OPERM + offs_n, mask=nmask, other=0)
    else:
        ocol = offs_n
    tl.store(Y + offs_m[:, None].to(tl.int64) * stride_ym + ocol[None, :], y, mask=mmask[:, None] & nmask[None, :])


# ----------------------------------------------------------------------------- configs
# (BM, BN, BK, warps, stages) by format and M; overridable via env OOPS_QGEMM_CFG='{"int4": [128,128,64,8,3], ...}'
_DEF = {
    "fp16": [(16, (16, 64, 64, 4, 4)), (64, (64, 64, 64, 4, 4)), (256, (128, 128, 32, 4, 4)),
             (1 << 30, (128, 128, 32, 4, 4))],
    "int8": [(16, (16, 64, 64, 4, 4)), (64, (64, 64, 64, 4, 4)), (256, (128, 128, 64, 4, 3)),
             (1 << 30, (128, 128, 64, 4, 3))],
    "int4": [(16, (16, 64, 64, 4, 4)), (64, (64, 64, 64, 4, 4)), (256, (128, 128, 64, 4, 3)),
             (1 << 30, (128, 128, 64, 8, 3))],
}
_DEF_G = {  # grouped (MoE experts, avg rows / expert ~ 100-500)
    "int4": (64, 128, 64, 4, 3), "int8": (64, 128, 64, 4, 3), "fp16": (64, 128, 32, 4, 3)}
_TUNE = None
TUNE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tuning", "qgemm.json")


def _tune() -> dict:
    """data/tuning/qgemm.json (scripts/prefill/tune_qgemm.py): {key: {"N,K" | "*": [[M_max, cfg], ...]}}, key =
    ["g"][s]fmt (g = grouped, s = SwiGLU-fused); env OOPS_QGEMM_CFG='{key: cfg}' overrides everything."""
    global _TUNE
    if _TUNE is None:
        import json
        t = {}
        if os.path.exists(TUNE_PATH):
            with open(TUNE_PATH) as f:
                t = json.load(f)
        for k, v in json.loads(os.environ.get("OOPS_QGEMM_CFG", "{}")).items():
            t[k] = {"*": [[1 << 30, v]]}
        _TUNE = t
    return _TUNE


def _cfg(fmt: str, M: int, grouped: bool = False, gated: bool = False, N: int = 0, K: int = 0):
    key = ("g" if grouped else "") + ("s" if gated else "") + fmt
    ent = _tune().get(key)
    if ent:
        lst = ent.get(f"{N},{K}") or ent.get("*")
        for mmax, c in lst or []:
            if M <= mmax:
                return tuple(c)
    if grouped:
        return _DEF_G[fmt]
    for mmax, c in _DEF[fmt]:
        if M <= mmax:
            return c
    raise AssertionError


def _unpack_cfg(c):
    """(BM, BN, BK, warps, stages[, wt[, dq16]]) -> 7-tuple."""
    c = tuple(c)
    return c + (0, 0)[len(c) - 5:] if len(c) < 7 else c


def _wargs(qw: QWeight):
    if qw.fmt == "int4":
        return qw.data, qw.sz, None, qw.group
    if qw.fmt == "int8":
        return qw.data, qw.data, qw.scale, 128
    if qw.fmt == "fp16":
        return qw.data, qw.data, None, 128
    raise ValueError(qw.fmt)


# ----------------------------------------------------------------------------- entry points
def qgemm(x: torch.Tensor, qw: QWeight, phys: bool = False, out: torch.Tensor | None = None, cfg=None) -> torch.Tensor:
    """y [..., N] = x [..., K] @ dequant(qw)^T in fp16 (fp32 accumulate). phys=True: x is already in the physical
    K order of qw.fmt (to_phys)."""
    assert x.dtype == torch.float16, x.dtype
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    if not phys:
        x2 = to_phys(x2, qw.fmt)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = qw.N
    assert K == qw.K, (K, qw.K)
    y = out if out is not None else torch.empty(M, N, dtype=torch.float16, device=x.device)
    if M == 0:
        return y.view(*shp[:-1], N)
    BM, BN, BK, nw, ns, wt, dq = _unpack_cfg(cfg or _cfg(qw.fmt, M, N=N, K=K))
    W, S, SC, G = _wargs(qw)
    BK = min(BK, G) if qw.fmt == "int4" else BK
    assert K % BK == 0 and (qw.fmt != "int4" or G % BK == 0), (G, BK, K)
    SC = SC if SC is not None else S
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    qgemm_kernel[grid](x2, x2.stride(0), W, S, W, S, SC, SC, y, y.stride(0), y, y, y, y, y, y, M, N, K, 0,
                       FMT=FMT_ID[qw.fmt], GROUP=G, GATED=False, GROUPED=False, HAS_ROWSC=False, GATHER=False,
                       PERM_OUT=False, BM=BM, BN=BN, BK=BK, GM=8, WT=wt, DQ16=dq, num_warps=nw, num_stages=ns)
    return y.view(*shp[:-1], N)


def make_tiles(counts: torch.Tensor, BM: int, n_max: int):
    """counts [E] int64 rows per expert (rows sorted expert-major) -> fixed-size (tile_e, tile_r0, tile_r1) int32
    [cdiv(sum, BM) + E] bounds, computed on the device without a host sync (n_max = sum(counts) upper bound,
    known on the host). Unused tiles have r0 == r1 (empty: the kernel skips them)."""
    E = counts.shape[0]
    dev = counts.device
    T = (n_max + BM - 1) // BM + E
    nt = (counts + BM - 1) // BM
    cum = torch.cumsum(nt, 0)
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    t = torch.arange(T, device=dev)
    e = torch.searchsorted(cum, t, right=True).clamp_max(E - 1)
    j = t - (cum[e] - nt[e])
    r0 = starts[e] + j * BM
    r1 = torch.minimum(r0 + BM, ends[e])
    r1 = torch.where(t < cum[-1], r1, r0)
    return e.to(torch.int32), r0.to(torch.int32), r1.to(torch.int32)


def qgemm_grouped(x: torch.Tensor, qw: QWeight, Ne: int, tiles, n_rows: int, qw2: QWeight | None = None,
                  rowidx: torch.Tensor | None = None, rowscale: torch.Tensor | None = None,
                  operm: torch.Tensor | None = None, out: torch.Tensor | None = None, cfg=None) -> torch.Tensor:
    """Grouped expert GEMM over sorted rows r = 0 .. n_rows-1. Input row of r: x[rowidx[r]] (or x[r]); x is in the
    physical K order of qw.fmt. tiles = make_tiles(counts, BM) with the BM of cfg. Expert e's weight rows: qw rows
    [e * Ne, (e + 1) * Ne). y [n_rows, Ne] fp16; qw2 given: y = silu(x Wg^T) * (x Wu^T) (Wg = qw, Wu = qw2).
    rowscale [n_rows] fp16: y *= rowscale[:, None]. operm [Ne]: column n stored at operm[n]."""
    K = x.shape[1]
    assert x.stride(-1) == 1 and K == qw.K and x.dtype == torch.float16
    y = out if out is not None else torch.empty(n_rows, Ne, dtype=torch.float16, device=x.device)
    te, r0, r1 = tiles
    nt = te.shape[0]
    if nt == 0 or n_rows == 0:
        return y
    BM, BN, BK, nw, ns, wt, dq = _unpack_cfg(cfg or _cfg(qw.fmt, n_rows, grouped=True, gated=qw2 is not None, N=Ne, K=K))
    W, S, SC, G = _wargs(qw)
    W2, S2, SC2, _ = _wargs(qw2) if qw2 is not None else (W, S, SC, G)
    BK = min(BK, G) if qw.fmt == "int4" else BK
    SC = SC if SC is not None else S
    SC2 = SC2 if SC2 is not None else S
    grid = (nt, triton.cdiv(Ne, BN))
    qgemm_kernel[grid](x, x.stride(0), W, S, W2, S2, SC, SC2, y, y.stride(0),
                       rowscale if rowscale is not None else y, rowidx if rowidx is not None else te,
                       operm if operm is not None else te, te, r0, r1, n_rows, Ne, K, Ne,
                       FMT=FMT_ID[qw.fmt], GROUP=G, GATED=qw2 is not None, GROUPED=True,
                       HAS_ROWSC=rowscale is not None, GATHER=rowidx is not None, PERM_OUT=operm is not None,
                       BM=BM, BN=BN, BK=BK, GM=8, WT=wt, DQ16=dq, num_warps=nw, num_stages=ns)
    return y


def inv_perm_k(fmt: str, K: int, device) -> torch.Tensor:
    """operm for qgemm_grouped(PERM_OUT): logical column n -> its physical position for format fmt."""
    key = ("inv", fmt, K, str(device))
    t = _PERM_DEV.get(key)
    if t is None:
        p = _perm_cpu(fmt, K)
        inv = torch.empty_like(p)
        inv[p] = torch.arange(K)
        t = _PERM_DEV[key] = inv.to(torch.int32).to(device)
    return t
