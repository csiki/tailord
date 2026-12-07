"""Correctness of the decode GEMV kernels (oops.kernels.gemv) against the fp32 torch reference.

Inputs are drawn fresh from a per-run random seed (printed on failure) and several
distributions; output buffers are NaN-poisoned before every launch so unwritten elements fail.
"""
import os

import pytest
import torch

from oops.kernels import quant as Q
from oops.kernels.gemv import gemv
from oops.ref.gemv import gemv_ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SEED = int.from_bytes(os.urandom(4), "little")
FMTS = ["fp16", "int8", "int4", "int3", "int2"]


def _gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _x(B, K, dist, g, stride_pad=0):
    if dist == "normal":
        x = torch.randn(B, K + stride_pad, device="cuda", generator=g)
    elif dist == "uniform":
        x = torch.rand(B, K + stride_pad, device="cuda", generator=g) * 4 - 2
    elif dist == "heavy":  # student-t-like: normal / sqrt(chi2_3 / 3), clipped
        z = torch.randn(B, K + stride_pad, device="cuda", generator=g)
        c = torch.randn(3, B, K + stride_pad, device="cuda", generator=g).pow(2).mean(0)
        x = (z / c.sqrt()).clamp(-60, 60)
    elif dist == "outlier":  # a few massive-activation channels
        x = torch.randn(B, K + stride_pad, device="cuda", generator=g)
        idx = torch.randint(0, K, (4,), device="cuda", generator=g)
        x[:, idx] *= 100
    return x.half()[:, :K]


def _w(N, K, g, dist="normal"):
    w = torch.randn(N, K, device="cuda", generator=g) * 0.02
    if dist == "rowscale":  # per-channel magnitude spread
        w = w * torch.exp(torch.randn(N, 1, device="cuda", generator=g))
    return w


def _check(y, ref, what):
    assert not torch.isnan(y).any(), f"{what}: NaN in output (unwritten or invalid) seed={SEED}"
    ref = ref.float()
    err = (y.float() - ref).abs()
    scale = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    rel = (err / scale).max().item()
    assert rel < 5e-3, f"{what}: max err / max|ref| = {rel:.2e} seed={SEED}"


def _poisoned(B, N):
    return torch.full((B, N), float("nan"), dtype=torch.float16, device="cuda")


# ----------------------------------------------------------------------------- packing / quant
@pytest.mark.parametrize("bits,pack,unpack", [(4, Q.pack_int4, Q.unpack_int4), (2, Q.pack_int2, Q.unpack_int2),
                                              (3, Q.pack_int3, Q.unpack_int3)])
def test_pack_roundtrip(bits, pack, unpack):
    g = _gen(SEED)
    q = torch.randint(0, 1 << bits, (48, 512), device="cuda", generator=g, dtype=torch.int32).to(torch.uint8)
    assert torch.equal(unpack(pack(q)), q)


@pytest.mark.parametrize("P", [2, 4, 8])
def test_interleave_roundtrip(P):
    q = torch.arange(3 * 1024, device="cuda").reshape(3, 1024)
    assert torch.equal(Q.deinterleave_k(Q.interleave_k(q, P), P), q)
    # word j, pair p of a block holds logical elements 2(BW*p + j) + {0, 1}
    BW = Q.block_words(P)
    phys = Q.interleave_k(q, P)[0, : 2 * P * BW].reshape(BW, P, 2)
    assert phys[5, 1, 1].item() == 2 * (BW * 1 + 5) + 1


@pytest.mark.parametrize("fmt", ["int8", "int4", "int3", "int2"])
@pytest.mark.parametrize("sym", [False, True])
def test_rtn_error_bound(fmt, sym):
    w = _w(64, 1024, _gen(SEED + 1))
    qw = Q.quantize(w, fmt, sym=sym)
    err = (qw.dequant() - w).abs()
    if fmt == "int8":
        bound = qw.scale.float()[:, None] * 0.5 + 1e-6
    else:
        s = qw.sz[..., 0].float().repeat_interleave(qw.group, 1)
        bound = s * (1.0 if sym else 0.5) + 1e-3 * w.abs().amax()  # sym clips the top code
    assert (err <= bound * 1.01 + 1e-6).all()
    if fmt != "int8":
        q = Q.unpack_q(qw)
        assert int(q.max()) < (1 << int(fmt[-1]))


# ----------------------------------------------------------------------------- GEMV
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("B", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("dist", ["normal", "heavy"])
def test_gemv_plain(fmt, B, dist):
    g = _gen(SEED + B)
    N, K = 1000, 2048  # N not a multiple of any tile: exercises the clamped/masked edge
    qw = Q.quantize(_w(N, K, g, "rowscale"), fmt)
    x = _x(B, K, dist, g)
    ref = gemv_ref(x, qw)
    for split in (1, 4):
        y = gemv(x, qw, out=_poisoned(B, N), config=dict(SPLIT_K=split))
        _check(y, ref, f"{fmt} B={B} {dist} split={split}")


@pytest.mark.parametrize("fmt", ["int8", "int4", "int2"])
@pytest.mark.parametrize("mma", [False, True])
def test_gemv_paths(fmt, mma):
    """Both the CUDA-core and the tensor-core variant, several tile shapes, uniform/outlier x."""
    g = _gen(SEED + 7)
    N, K = 768, 4096
    qw = Q.quantize(_w(N, K, g), fmt, sym=True)
    for B, dist in [(1, "uniform"), (4, "outlier"), (8, "normal")]:
        x = _x(B, K, dist, g)
        ref = gemv_ref(x, qw)
        cfgs = [dict(MMA=True, R=1, V=4, num_warps=2), dict(MMA=True, R=2, V=8, num_warps=4, SPLIT_K=2)] if mma else \
               [dict(MMA=False, R=1, V=4, TR=2, TC=16, num_warps=2), dict(MMA=False, R=4, V=2, TR=4, TC=8, num_warps=4, SPLIT_K=3)]
        for c in cfgs:
            _check(gemv(x, qw, out=_poisoned(B, N), config=c), ref, f"{fmt} mma={mma} B={B} {c}")


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("B", [1, 4])
def test_gemv_fused(fmt, B):
    """RMSNorm prologue + bias + SwiGLU gate + residual epilogues, split and unsplit."""
    g = _gen(SEED + 11 + B)
    N, K = 512, 2560
    up = Q.quantize(_w(N, K, g), fmt)
    gate = Q.quantize(_w(N, K, g), fmt)
    x = _x(B, K, "outlier", g, stride_pad=64)  # strided rows
    nw = (1 + 0.1 * torch.randn(K, device="cuda", generator=g)).half()
    bias = (0.1 * torch.randn(N, device="cuda", generator=g)).half()
    res = torch.randn(B, N, device="cuda", generator=g).half()
    cases = {
        "bias": dict(bias=bias),
        "residual": dict(residual=res),
        "rmsnorm": dict(norm_w=nw),
        "rmsnorm+gate": dict(norm_w=nw, gate=gate),
        "rmsnorm+gate+bias+res": dict(norm_w=nw, gate=gate, bias=bias, residual=res),
    }
    for name, kw in cases.items():
        ref = gemv_ref(x, up, bias=kw.get("bias"), residual=kw.get("residual"), gate_qw=kw.get("gate"),
                       norm_w=kw.get("norm_w"))
        for split in (1, 5):
            y = gemv(x, up, out=_poisoned(B, N), config=dict(SPLIT_K=split), **kw)
            _check(y, ref, f"{fmt} B={B} {name} split={split}")


WA_CFGS = [dict(MMA=True, WA=1, R=1, V=4, num_warps=2),
           dict(MMA=True, WA=1, R=2, V=8, num_warps=4, SPLIT_K=3),
           dict(MMA=True, WA=1, R=1, V=8, num_warps=4, STAGES=3, SPLIT_K=2),
           dict(MMA=True, WA=1, R=1, V=4, num_warps=4, ACC16=1, CH=4),
           dict(MMA=True, WA=1, R=1, V=8, num_warps=2, ACC16=1, CH=2, STAGES=4, XR=1, SPLIT_K=2),
           dict(MMA=True, WA=1, R=2, V=4, num_warps=2, XR=1),
           dict(MMA=True, WA=1, R=1, V=4, num_warps=4, WK=4, GP=1, PS=1),
           dict(MMA=True, WA=1, R=1, V=8, num_warps=4, WK=2, XR=2, ACC16=1, SPLIT_K=1),
           dict(MMA=True, WA=1, R=1, V=4, num_warps=2, WK=2, XR=2, PF=1, SPLIT_K=1)]


@pytest.mark.parametrize("fmt", ["int8", "int4", "int3", "int2"])
@pytest.mark.parametrize("B", [1, 3, 5, 8, 13, 24, 64])
def test_gemv_weights_as_a(fmt, B):
    """Weights-as-A tensor-core variant (WA=1): cp.async ring, fp16 accumulate, rstd-in-epilogue, all fusions."""
    g = _gen(SEED + 13 + B)
    N, K = 1000, 2560
    up = Q.quantize(_w(N, K, g, "rowscale"), fmt)
    gate = Q.quantize(_w(N, K, g), fmt)
    x = _x(B, K, "outlier", g, stride_pad=64)
    nw = (1 + 0.1 * torch.randn(K, device="cuda", generator=g)).half()
    bias = (0.1 * torch.randn(N, device="cuda", generator=g)).half()
    res = torch.randn(B, N, device="cuda", generator=g).half()
    cases = {"plain": {}, "rmsnorm+gate+bias+res": dict(norm_w=nw, gate=gate, bias=bias, residual=res),
             "rmsnorm": dict(norm_w=nw), "residual": dict(residual=res)}
    for name, kw in cases.items():
        ref = gemv_ref(x, up, bias=kw.get("bias"), residual=kw.get("residual"), gate_qw=kw.get("gate"),
                       norm_w=kw.get("norm_w"))
        for c in WA_CFGS:
            if fmt == "int3" and c.get("STAGES") or c.get("GP") and fmt != "int4":
                continue
            if (K // {'int8': 4, 'int4': 8, 'int3': 16, 'int2': 16}[fmt]) % (4 * c["V"] * c.get("WK", 1)):  # tile width must divide K (in words)
                continue
            if c.get("ACC16") and "norm_w" not in kw:  # fp16 accumulate: only for RMSNorm-normalized x (tuning
                continue  # policy); unnormalized outlier x (|x| ~ 100s) can exceed the 5e-3 bound
            _check(gemv(x, up, out=_poisoned(B, N), config=c, **kw), ref, f"{fmt} B={B} {name} {c}")


def test_splitk_deterministic_and_counters_reset():
    g = _gen(SEED + 3)
    qw = Q.quantize(_w(4096, 4096, g), "int4")
    x = _x(2, 4096, "normal", g)
    ys = [gemv(x, qw, out=_poisoned(2, 4096), config=dict(SPLIT_K=8)) for _ in range(5)]
    for y in ys[1:]:
        assert torch.equal(y, ys[0])
    _check(ys[0], gemv_ref(x, qw), "int4 split=8 repeated")


def test_cuda_graph_replay():
    g = _gen(SEED + 5)
    qw = Q.quantize(_w(2048, 2560, g), "int4")
    x = _x(1, 2560, "normal", g)
    out = _poisoned(1, 2048)
    gemv(x, qw, out=out, config=dict(SPLIT_K=4))  # compile outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemv(x, qw, out=out, config=dict(SPLIT_K=4))
    for _ in range(3):
        out.fill_(float("nan"))
        x.copy_(_x(1, 2560, "uniform", g))
        graph.replay()
        _check(out, gemv_ref(x, qw), "graph replay")
