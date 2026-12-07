"""Opt-in fast prefill ops (impl "fast" in oops.model.registry): quantized tensor-core GEMMs instead of
dequantize-on-use, grouped MoE experts, flash-style causal GQA attention against the KV cache.

    with R.use(**FAST_IMPLS):          # what FastMoE / FastModel / FastDense(prefill="fast") do around self.ref(...)
        out = model.ref(ids, st, ...)

Ops (fall back to the reference impl whenever the inputs are outside what the kernels cover):
* linear(x, w): w a QTensor of format int4 (group % 64 == 0) / int8 / fp16 -> oops.kernels.qgemm (fp32 accumulate,
  int4 weights dequantized to exactly the fp16 the reference uses; int8 scale applied in fp32 to the accumulator).
  The activation is permuted into the packed K order once per (tensor, format): q/k/v (and the GDN qkv/z/b/a views)
  share one permuted copy.
* moe(x, router, gate, up, down, k, shared): routing *identical* to ref_ops.moe (same router GEMM call, fp32
  softmax, top-k, renormalisation, cast); then rows sorted by expert (shared expert = expert E over all tokens),
  one grouped SwiGLU gate/up launch (int4 / int8 experts, rows gathered in-kernel, output written in the down
  projection's K order), one grouped down launch (x routing weight / sigmoid shared gate, fp16 as the reference),
  and a combine that sums each token's k + 1 rows in fp32 (the reference sums in fp16 in expert order).
* attn_prefill: oops.kernels.attn_prefill (aligned rows: every batch row at the same start).
* lm_head: QTensor -> qgemm (fp16 out, then fp32 as the reference).
GDN prefill stays flash-linear-attention's chunked kernel (the reference already uses it).
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from oops.kernels.attn_prefill import attn_prefill as _attn_kernel
from oops.kernels.qgemm import FMT_ID, _cfg, inv_perm_k, make_tiles, qgemm, qgemm_grouped, to_phys
from oops.kernels.quant import hiplane_int4

from . import ref_ops
from .qtensor import QTensor
from .state import host_start
from .registry import register, use

FAST_IMPLS = dict(linear="fast", moe="fast", attn_prefill="fast", lm_head="fast", conv_prefill="fast")
if os.environ.get("OOPS_CONV_FAST", "1") == "0":  # A/B: the reference cat + conv1d
    FAST_IMPLS.pop("conv_prefill")
if os.environ.get("OOPS_NORM_FAST", "0") == "1":  # opt-in (11-06): one-pass Triton RMSNorm / gated RMSNorm
    FAST_IMPLS.update(rmsnorm="fast", rmsnorm_gated="fast")


@contextlib.contextmanager
def fast_ops():
    """R.use(**FAST_IMPLS) + drop the cached permuted activations on exit."""
    try:
        with use(**FAST_IMPLS):
            yield
    finally:
        PHYS.clear()


def _ok(w) -> bool:
    if not isinstance(w, QTensor):
        return False
    qw = w.qw
    if qw.fmt not in FMT_ID or qw.K % 64:
        return False
    return qw.fmt != "int4" or qw.group % 64 == 0


class _PhysCache:
    """One permuted activation per format, keyed by (data_ptr, shape, strides, version counter). Holds a reference
    to x, so its storage cannot be freed and reused while cached."""

    def __init__(self):
        self.ent = {}

    def get(self, x: torch.Tensor, fmt: str) -> torch.Tensor:
        if fmt == "fp16":
            return x
        key = (x.data_ptr(), tuple(x.shape), x.stride(), x._version)
        e = self.ent.get(fmt)
        if e is not None and e[0] == key:
            return e[2]
        xp = to_phys(x, fmt)
        self.ent[fmt] = (key, x, xp)
        return xp

    def clear(self):
        self.ent.clear()


PHYS = _PhysCache()


@register("linear", impl="fast")
def linear_fast(x, w):
    if not _ok(w) or x.dtype != torch.float16:
        return ref_ops.linear(x, w)
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    xp = PHYS.get(x2, w.qw.fmt)
    y = qgemm(xp, w.qw, phys=True)
    return y.view(*shp[:-1], w.qw.N)


@triton.jit
def _conv_prefill_kernel(X, ST, W, Y, T, C, s_xb, s_xt, s_sb, s_sc, s_yb, s_yt,
                         KC: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, R16: tl.constexpr):
    """Depthwise causal conv + SiLU straight on [B, T, C] rows: taps before time 0 come from the conv state
    [B, C, KC-1]. fp32 accumulate, conv result rounded to fp16 before the SiLU (like the fp16 conv1d)."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    b = tl.program_id(2)
    tm = t < T
    cm = c < C
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(KC):
        tt = t - (KC - 1) + j
        fx = (tt >= 0)[:, None] & tm[:, None] & cm[None, :]
        xv = tl.load(X + b * s_xb + tl.maximum(tt, 0)[:, None] * s_xt + c[None, :], mask=fx, other=0.0)
        fs = (tt < 0)[:, None] & tm[:, None] & cm[None, :]
        sv = tl.load(ST + b * s_sb + c[None, :] * s_sc + (KC - 1 + tt)[:, None], mask=fs, other=0.0)
        w = tl.load(W + c * KC + j, mask=cm, other=0.0).to(tl.float32)
        acc += (xv.to(tl.float32) + sv.to(tl.float32)) * w[None, :]
    if R16:  # fp16 weights: the reference conv1d output is fp16 before the SiLU
        acc = acc.to(tl.float16).to(tl.float32)
    y = acc / (1.0 + tl.exp(-acc))
    tl.store(Y + b * s_yb + t[:, None] * s_yt + c[None, :], y.to(Y.dtype.element_ty), mask=tm[:, None] & cm[None, :])


@register("conv_prefill", impl="fast")
def conv_prefill_fast(x, conv_state, w):
    """ref_ops._conv without the cat / transposes: one Triton pass over x [B, T, C] (fp16), then the last K-1
    inputs into conv_state [B, C, K-1]."""
    B, T, C = x.shape
    KC = w.shape[1]
    if x.dtype != torch.float16 or x.stride(-1) != 1 or not w.is_contiguous() or T < KC - 1:
        return ref_ops._conv(x, conv_state, w)
    y = torch.empty(B, T, C, device=x.device, dtype=x.dtype)
    BT, BC = 16, 128
    _conv_prefill_kernel[(triton.cdiv(T, BT), triton.cdiv(C, BC), B)](
        x, conv_state, w, y, T, C, x.stride(0), x.stride(1), conv_state.stride(0), conv_state.stride(1),
        y.stride(0), y.stride(1), KC=KC, BT=BT, BC=BC, R16=w.dtype == torch.float16, num_warps=4)
    conv_state.copy_(x[:, T - (KC - 1):].transpose(1, 2))
    return y


@triton.jit
def _rmsnorm_rows_kernel(X, Z, W, Y, s_x, s_z, s_y, N, eps, offset, BLOCK: tl.constexpr, GATED: tl.constexpr):
    """One row per program, the reference rounding order (ref_ops.rmsnorm / rmsnorm_gated): fp32 x * rsqrt(mean(x^2)
    + eps); plain: * (offset + w) in fp32 -> fp16; gated: -> fp16, * w (fp16 product), * silu(z) in fp32 -> fp16."""
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + r * s_x + c, mask=m, other=0.0).to(tl.float32)
    h = x * tl.math.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(W + c, mask=m, other=0.0)
    if GATED:
        h = (w.to(tl.float32) * h.to(Y.dtype.element_ty).to(tl.float32)).to(Y.dtype.element_ty).to(tl.float32)
        z = tl.load(Z + r * s_z + c, mask=m, other=0.0).to(tl.float32)
        y = h * (z / (1.0 + tl.exp(-z)))
    else:
        y = h * (offset + w.to(tl.float32))
    tl.store(Y + r * s_y + c, y.to(Y.dtype.element_ty), mask=m)


def _norm_rows(x, z, w, eps, offset, gated):
    N = x.shape[-1]
    if (x.dtype not in (torch.float16, torch.bfloat16) or N > 8192 or w.shape != (N,) or not w.is_contiguous()
            or (gated and (z.shape != x.shape or w.dtype != x.dtype))):
        return None
    x2 = x.reshape(-1, N)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    z2 = None
    if gated:
        z2 = z.reshape(-1, N)
        if z2.stride(-1) != 1:
            z2 = z2.contiguous()
    y = torch.empty(x2.shape, device=x.device, dtype=x.dtype)
    if x2.shape[0]:
        BLOCK = triton.next_power_of_2(N)
        _rmsnorm_rows_kernel[(x2.shape[0],)](x2, z2 if gated else x2, w, y, x2.stride(0),
                                             z2.stride(0) if gated else 0, y.stride(0), N, eps, offset,
                                             BLOCK=BLOCK, GATED=gated, num_warps=4 if BLOCK >= 1024 else 1)
    return y.view(x.shape)


@register("rmsnorm", impl="fast")
def rmsnorm_fast(x, w, eps: float, offset: float = 0.0):
    y = _norm_rows(x, None, w, eps, offset, False)
    return ref_ops.rmsnorm(x, w, eps, offset) if y is None else y


@register("rmsnorm_gated", impl="fast")
def rmsnorm_gated_fast(x, z, w, eps: float):
    y = _norm_rows(x, z, w, eps, 0.0, True)
    return ref_ops.rmsnorm_gated(x, z, w, eps) if y is None else y


@register("lm_head", impl="fast")
def lm_head_fast(x, w):
    if not _ok(w) or x.dtype != torch.float16:
        return ref_ops.lm_head(x, w)
    return qgemm(x.contiguous(), w.qw).float()


@register("attn_prefill", impl="fast")
def attn_prefill_fast(q, k_cache, v_cache, start, scale):
    D = q.shape[-1]
    sh = host_start(start)
    s0 = sh[0]
    if (q.dtype != torch.float16 or k_cache.dtype != torch.float16 or D & (D - 1) or D > 256
            or not all(x == s0 for x in sh)):
        return lookup_fallback("attn_prefill")(q, k_cache, v_cache, start, scale)
    q = q if q.stride(-1) == 1 else q.contiguous()
    return _attn_kernel(q, k_cache, v_cache, s0, scale)


def lookup_fallback(op):
    from . import fast_moe  # noqa: F401  (registers the memeff attention)
    from .registry import _IMPLS
    return _IMPLS[op].get(("memeff", None)) or _IMPLS[op][("ref", None)]


@triton.jit
def _combine_kernel(YD, INV, OUT, d, KS: tl.constexpr, BD: tl.constexpr, EXTRA=None, HAS_EXTRA: tl.constexpr = False):
    """OUT[i, :] = fp16(sum_j YD[INV[i, j], :] (+ EXTRA[i, :])) in fp32, j = 0 .. KS-1 in order."""
    i = tl.program_id(0)
    cb = tl.program_id(1)
    offs = cb * BD + tl.arange(0, BD)
    msk = offs < d
    acc = tl.zeros((BD,), tl.float32)
    for j in tl.static_range(KS):
        r = tl.load(INV + i * KS + j).to(tl.int64)
        acc += tl.load(YD + r * d + offs, mask=msk, other=0.0).to(tl.float32)
    if HAS_EXTRA:
        acc += tl.load(EXTRA + i.to(tl.int64) * d + offs, mask=msk, other=0.0).to(tl.float32)
    tl.store(OUT + i.to(tl.int64) * d + offs, acc.to(tl.float16), mask=msk)


def moe_route(h, router, k: int, kden: int | None = None, T: int | None = None):
    """Exactly ref_ops.moe's routing (same GEMM call on the same rows, same served_drop). T = row length of the
    flattened [B, T] rows (default: one row)."""
    E = router.shape[0] - 1
    logits = ref_ops.linear(h, ref_ops._rows(router, 0, E))
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    top, idx = torch.topk(probs, max(kden or k, k), dim=-1)
    idx = idx[:, :k].contiguous()
    top = ref_ops.served_drop(top[:, :k] / top.sum(-1, keepdim=True), idx, T or h.shape[0])
    return idx, top.to(logits.dtype)


ROUTE_STATS = ref_ops.ROUTE_STATS  # served-drop screen counters (shared with the reference path)


@register("moe", impl="fast")
def moe_fast(x, router, gate, up, down, k: int, shared: bool = True):
    sep = getattr(gate, "extra", None) is not None  # shared expert with its own (int8) QWeights (QTensor.extra)
    if (x.dtype != torch.float16 or not (_ok(gate) and _ok(up) and _ok(down))
            or gate.qw.fmt != up.qw.fmt or gate.ndim != 3
            or (sep and not (up.extra is not None and down.extra is not None
                             and all(w.extra.fmt in FMT_ID for w in (gate, up, down))))):
        return ref_ops.moe(x, router, gate, up, down, k, shared)
    B, T, d = x.shape
    h = x.reshape(-1, d)
    if h.stride(-1) != 1:
        h = h.contiguous()
    n = h.shape[0]
    E = router.shape[0] - 1
    fe = gate.shape[1]
    dev = h.device
    k, kden = ref_ops.served_k(k)
    idx, top = moe_route(h, router, k, kden, x.shape[1])
    tau_b = float(os.environ.get("OOPS_MOE_LOWBIT_TAU", 0) or 0)
    if tau_b:  # X3 emulation: low-gate union experts read at the high bit-plane only (two passes, summed in fp32)
        assert gate.qw.fmt == up.qw.fmt == down.qw.fmt == "int4", "OOPS_MOE_LOWBIT_TAU needs int4 experts"
        low = ref_ops.lowbit_mask(top, idx, x.shape[1], tau_b)
        zero = torch.zeros((), dtype=top.dtype, device=dev)
        o1 = _moe_experts(h, idx, torch.where(low, zero, top), gate, up, down, gate.qw, up.qw, down.qw, k, E, fe,
                          router, shared, sep)
        o2 = _moe_experts(h, idx, torch.where(low, top, zero), gate, up, down, hiplane_int4(gate.qw),
                          hiplane_int4(up.qw), hiplane_int4(down.qw), k, E, fe, router, False, False)
        return (o1.float() + o2.float()).half().view(B, T, d)
    return _moe_experts(h, idx, top, gate, up, down, gate.qw, up.qw, down.qw, k, E, fe, router, shared,
                        sep).view(B, T, d)


def _moe_experts(h, idx, top, gate, up, down, gq, uq, dq, k, E, fe, router, shared, sep):
    """The routed (+ shared) expert GEMMs and the combine of moe_fast for given gates and expert QWeights."""
    n, d = h.shape
    dev = h.device
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)                     # expert-major, tokens ascending inside an expert
    tok = (order // k).to(torch.int32)
    ws = top.reshape(-1)[order]
    counts = torch.zeros(E, dtype=torch.long, device=dev).scatter_add_(0, flat, torch.ones_like(flat))  # no host sync
    extra = None
    if shared:
        sg = torch.sigmoid(ref_ops.linear(h, ref_ops._rows(router, E, 1)))[:, 0]
    if shared and sep:
        # the shared expert as its own dense GEMMs (int8): silu(h Wg^T) * (h Wu^T) in fp16 as the reference, down,
        # x sigmoid(shared gate) in fp16; summed into every token's row by the combine (fp32)
        xs = to_phys(h, gate.extra.fmt)
        sa = F.silu(qgemm(xs, gate.extra, phys=True)) * qgemm(xs, up.extra, phys=True)
        del xs
        extra = qgemm(sa, down.extra) * sg[:, None]
        del sa
    elif shared:
        tok = torch.cat([tok, torch.arange(n, device=dev, dtype=torch.int32)])
        ws = torch.cat([ws, sg])
        counts = torch.cat([counts, torch.full((1,), n, device=dev, dtype=counts.dtype)])
    R_ = tok.shape[0]
    fu, fd = gq.fmt, dq.fmt
    xp = to_phys(h, fu)
    c1 = _cfg(fu, R_, grouped=True, gated=True, N=fe, K=d)
    c2 = _cfg(fd, R_, grouped=True, gated=False, N=d, K=fe)
    t1 = make_tiles(counts, c1[0], R_)
    t2 = t1 if c2[0] == c1[0] else make_tiles(counts, c2[0], R_)
    a = qgemm_grouped(xp, gq, fe, t1, R_, qw2=uq, rowidx=tok,
                      operm=inv_perm_k(fd, fe, dev) if fd != "fp16" else None, cfg=c1)
    del xp
    yd = qgemm_grouped(a, dq, d, t2, R_, rowscale=ws.contiguous(), cfg=c2)
    del a
    # inverse: sorted row of (token i, slot j); the shared expert's row of token i is n*k + i
    inv = torch.empty(n * k, dtype=torch.int32, device=dev)
    inv[order] = torch.arange(n * k, device=dev, dtype=torch.int32)
    inv = inv.view(n, k)
    if shared and not sep:
        inv = torch.cat([inv, (n * k + torch.arange(n, device=dev, dtype=torch.int32))[:, None]], 1)
    inv = inv.contiguous()
    out = torch.empty(n, d, dtype=torch.float16, device=dev)
    BD = 1024
    _combine_kernel[(n, triton.cdiv(d, BD))](yd, inv, out, d, KS=inv.shape[1], BD=BD, num_warps=4,
                                             EXTRA=extra, HAS_EXTRA=extra is not None)
    return out


def chunk_bytes_per_token(fm) -> int:
    """Rough peak temporaries per prefill token (bytes) of the fast path, from the model dims: the residual stream
    and norms + the largest of the per-block phases (GDN projections / conv / FLA chunk buffers, attention q/gate +
    norm/rope temporaries, MoE gathered rows: (k + 1) x (f + d), SwiGLU f). Used by _fast_chunk with a 1.5x margin;
    calibrated against torch.cuda.max_memory_allocated in scripts/prefill/bench_prefill.py."""
    from .layers import MoE, SwiGLU, GatedAttention, GatedDeltaNet
    d = fm.spec.d_model
    worst = 0
    for blk in fm.ref.layers:
        m, f = blk.mixer, blk.ffn
        if isinstance(m, GatedDeltaNet):
            worst = max(worst, 12 * m.conv_dim + 12 * m.n_v * m.d_v)
        elif isinstance(m, GatedAttention):
            worst = max(worst, 16 * m.n_h * m.d_h)
        if isinstance(f, MoE):
            worst = max(worst, 2 * (f.k + 1) * (f.f + d) + 16 * f.k)
        elif isinstance(f, SwiGLU):
            worst = max(worst, 8 * f.f)
    return 16 * d + worst
