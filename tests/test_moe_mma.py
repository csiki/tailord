"""Tensor-core grouped MoE GEMV for T = 5..8 (oops.kernels.moe_mma) vs the moe_gemv graph path and an fp32 reference,
Qwen3.6-35B-A3B shape (E 256, f 512, d 2048, top-8 + shared). Same routing by construction (router / top-k are not
touched); h, yd and the layer output must agree within fp16 rounding.

Small (< 1 GB VRAM, seconds): run with `--noconftest` while the GPU lock is held by a long job."""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402

from oops.kernels.gemv import gemv  # noqa: E402
from oops.kernels.moe_gemv import combine_kernel, moe_gemv, random_qweight, topk_union_kernel  # noqa: E402
from oops.kernels.moe_mma import combine_rows, moe_mma  # noqa: E402
from oops.kernels.quant import QWeight, dequantize  # noqa: E402

E, F, D, KTOP = 256, 512, 2048, 8
_W = {}


def _weights(fmt, seed=0):
    if (fmt, seed) not in _W:
        g = torch.Generator(device="cuda").manual_seed(seed)
        wr = (torch.randn(E + 1, D, device="cuda", generator=g) * 0.03).half()
        _W[(fmt, seed)] = dict(router=QWeight("fp16", E + 1, D, wr.contiguous()),
                               gate=random_qweight(fmt, (E + 1) * F, D, seed=seed + 1),
                               up=random_qweight(fmt, (E + 1) * F, D, seed=seed + 2),
                               down=random_qweight(fmt, (E + 1) * D, F, seed=seed + 3))
    return _W[(fmt, seed)]


def _inputs(T, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(100 + seed)
    if kind == "corr":
        xn = torch.randn(1, D, device="cuda", generator=g) + 0.05 * torch.randn(T, D, device="cuda", generator=g)
    elif kind == "same":
        xn = torch.randn(1, D, device="cuda", generator=g).expand(T, D)
    else:
        xn = torch.randn(T, D, device="cuda", generator=g)
    h = torch.randn(T, D, device="cuda", generator=g)
    return xn.half().contiguous(), h.half().contiguous()


def _nan(*s, dt=torch.float16):
    return torch.full(s, float("nan"), dtype=dt, device="cuda")


def route(w, xn, T):
    BB = triton.next_power_of_2(T)
    S = 1 + min(T * KTOP, E)
    lg = _nan(T, E + 1)
    ids = torch.full((S,), -7, dtype=torch.int32, device="cuda")
    wts = _nan(S, BB, dt=torch.float32)
    gemv(xn, w["router"], out=lg)
    topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=256, TOPK=KTOP, SG=True, num_warps=4)
    return S, BB, ids, wts


def graph_rest(w, xn, h, T, S, BB, ids, wts):
    hb, yd = _nan(S, BB, F), _nan(S, BB, D)
    moe_gemv(xn, 0, w["up"], F, ids, hb, gate=w["gate"], B=T)
    moe_gemv(hb, hb.stride(0), w["down"], D, ids, yd, wts=wts, B=T, role="down")
    combine_kernel[(triton.cdiv(D, 128),)](yd, ids, h, h, T, D, S, BB=BB, SP=triton.next_power_of_2(S), BLOCK=128,
                                           num_warps=4)
    return hb, yd


def mma_rest(w, xn, h, T, S, BB, ids, wts, cu=None, cd=None, comb=True):
    hb, yd = _nan(S, BB, F), _nan(S, BB, D)
    moe_mma(xn, 0, w["up"], F, ids, hb, gate=w["gate"], B=T, config=cu)
    moe_mma(hb, hb.stride(0), w["down"], D, ids, yd, wts=wts, B=T, role="down", config=cd)
    if comb:
        combine_rows(yd, ids, h, h, T, D)
    else:
        combine_kernel[(triton.cdiv(D, 128),)](yd, ids, h, h, T, D, S, BB=BB, SP=triton.next_power_of_2(S),
                                               BLOCK=128, num_warps=4)
    return hb, yd


def _rows(q, e, Ne):
    sub = QWeight(q.fmt, Ne, q.K, q.data[e * Ne:(e + 1) * Ne],
                  scale=None if q.scale is None else q.scale[e * Ne:(e + 1) * Ne],
                  sz=None if q.sz is None else q.sz[e * Ne:(e + 1) * Ne], group=q.group)
    return dequantize(sub).float()


def _close(a, ref, rel, what):
    err = (a.float() - ref.float()).abs().max().item()
    scale = ref.float().abs().max().item()
    assert err <= rel * scale + 1e-4, f"{what}: max err {err:.3e} vs max|ref| {scale:.3e} (rel {err / scale:.2e})"
    return err / max(scale, 1e-30)


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("T", [1, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("kind", ["indep", "corr", "same"])
def test_mma_vs_graph_and_ref(fmt, T, kind):
    w = _weights(fmt)
    xn, h0 = _inputs(T, kind, T + (0 if fmt == "int4" else 50))
    S, BB, ids, wts = route(w, xn, T)
    ha, hm = h0.clone(), h0.clone()
    hb_g, yd_g = graph_rest(w, xn, ha, T, S, BB, ids, wts)
    hb_m, yd_m = mma_rest(w, xn, hm, T, S, BB, ids, wts)
    torch.cuda.synchronize()
    used = [s for s, e in enumerate(ids.tolist()) if e >= 0]
    assert used == list(range(len(used)))
    xf = xn.float()
    for s in used:
        e = int(ids[s])
        ref_h = torch.nn.functional.silu(xf @ _rows(w["gate"], e, F).T) * (xf @ _rows(w["up"], e, F).T)
        # mma (fp32 sums of exact products) is at least as close to the fp32 reference as the CUDA-core path
        em = _close(hb_m[s, :T], ref_h, 2e-3, f"h mma slot {s}")
        eg = _close(hb_g[s, :T], ref_h, 2e-3, f"h graph slot {s}")
        assert em <= eg + 1e-3
        _close(hb_m[s, :T], hb_g[s, :T], 3e-3, f"h mma vs graph slot {s}")
        ref_y = (hb_m[s, :T].float() @ _rows(w["down"], e, D).T) * wts[s, :T, None]
        _close(yd_m[s, :T], ref_y, 2e-3, f"yd mma slot {s}")
        _close(yd_m[s, :T], yd_g[s, :T], 4e-3, f"yd mma vs graph slot {s}")
    # layer output: within fp16 rounding of the residual sum
    da = ha.float() - h0.float()
    err = (hm.float() - ha.float()).abs()
    tol = 2.0 ** -10 * h0.float().abs() + 4e-3 * da.abs().amax(-1, keepdim=True) + 1e-3
    assert bool((err <= tol).all()), (err.max().item(), (err / tol).max().item())
    # rows are independent of T: row 0 alone gives the same bits (batch invariance)
    if T > 1:
        S1, BB1, ids1, wts1 = route(w, xn[:1].contiguous(), 1)
        h1 = h0[:1].clone()
        hb1, _ = mma_rest(w, xn[:1].contiguous(), h1, 1, S1, BB1, ids1, wts1)
        torch.cuda.synchronize()
        for s1, e in enumerate(ids1.tolist()):
            if e >= 0:
                s = ids.tolist().index(e)
                assert torch.equal(hb1[s1, 0], hb_m[s, 0])


@pytest.mark.parametrize("cfg", [dict(R=2), dict(num_warps=1), dict(num_warps=4), dict(WK=2, num_warps=2),
                                 dict(WK=2, num_warps=4), dict(V=8), dict(PF=1), dict(PF=1, R=2)])
@pytest.mark.parametrize("fmt", ["int4", "int8"])
def test_mma_configs_bitwise(cfg, fmt):
    """Configs that only change rows per CTA (R, warps along N, PF) are bit-identical to the default; WK / V change
    the K split, so only within rounding."""
    w = _weights(fmt)
    T = 6
    xn, h0 = _inputs(T, "indep", 3)
    S, BB, ids, wts = route(w, xn, T)
    a = mma_rest(w, xn, h0.clone(), T, S, BB, ids, wts)
    b = mma_rest(w, xn, h0.clone(), T, S, BB, ids, wts, cu=cfg, cd=cfg if cfg.get("V") != 8 or fmt == "int4" else None)
    torch.cuda.synchronize()
    exact = "WK" not in cfg and "V" not in cfg
    for s in [s for s, e in enumerate(ids.tolist()) if e >= 0]:
        if exact:
            assert torch.equal(a[0][s, :T], b[0][s, :T]) and torch.equal(a[1][s, :T], b[1][s, :T])
        else:
            _close(b[0][s, :T], a[0][s, :T], 2e-3, "h")
            _close(b[1][s, :T], a[1][s, :T], 3e-3, "yd")


def test_combine_rows_matches_combine_kernel_exact_sums():
    """With exactly representable slot terms the two combines agree bit for bit (only the fp32 order differs)."""
    T, S = 7, 1 + 7 * KTOP
    g = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.full((S,), -1, dtype=torch.int32, device="cuda")
    ids[:23] = torch.arange(23, dtype=torch.int32)
    yd = (torch.randint(-64, 64, (S, 8, D), device="cuda", generator=g).half() / 64)
    h0 = torch.randint(-512, 512, (T, D), device="cuda", generator=g).half() / 8
    a, b = h0.clone(), h0.clone()
    combine_kernel[(triton.cdiv(D, 128),)](yd, ids, a, a, T, D, S, BB=8, SP=triton.next_power_of_2(S), BLOCK=128,
                                           num_warps=4)
    combine_rows(yd, ids, b, b, T, D)
    torch.cuda.synchronize()
    assert torch.equal(a, b)
