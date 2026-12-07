"""Correctness of the one-launch fused MoE decode layer (oops.kernels.moe_fused) against the
transformers Qwen3_5MoeSparseMoeBlock (+ Qwen3_5MoeRMSNorm + residual), run in fp32 on the CPU with the
kernel's (dequantized) weights: oops.ref.moe_qwen35.reference_moe.

Checks: top-k expert sets identical per token, renormalized gates, n-token union / slot layout, output
within fp16/int-dequant tolerance, NaN-poisoned outputs/intermediates, several input distributions,
graph-replay determinism, generation-relative counters, pre-gating routing, watchdog (no hang).
"""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from oops.kernels.moe_fused import FusedMoE, random_moe_weights  # noqa: E402
from oops.ref.moe_qwen35 import reference_moe  # noqa: E402

QWEN36 = (256, 512, 2048, 8)  # Qwen3.6-35B-A3B: E, f (= shared f), d, top-k
SMALL = (64, 256, 1024, 4)


def _x(dist, n, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    if dist == "gauss":
        x = r(n, d)
    elif dist == "big":            # large residual stream (RMSNorm must normalize it)
        x = 40 * r(n, d)
    elif dist == "outlier":        # a few massive channels, as in real LLM residual streams
        x = r(n, d)
        x[:, torch.randint(0, d, (8,), device="cuda", generator=g)] *= 100
    elif dist == "heavy":          # student-t-like
        x = r(n, d) / (r(n, d).abs() + 0.3)
    elif dist == "corr":           # verify tokens with overlapping routing
        x = r(1, d).expand(n, d) + 0.05 * r(n, d)
    elif dist == "same":           # identical tokens: union == k
        x = r(1, d).expand(n, d)
    else:
        raise ValueError(dist)
    return x.clamp(-6e4, 6e4).half().contiguous()


def _check(m, h, w, shape, tol=1e-2):
    E, f, d, k = shape
    m.out.fill_(float("nan"))
    m.h.fill_(float("nan"))
    m.part.fill_(float("nan"))
    m.lg.fill_(float("nan"))
    out = m.step(h)
    m.check()
    ref, idx, scores, logits = reference_moe(w, h, E, f, d, k)
    o = out.float().cpu()
    assert not o.isnan().any()
    # routing: identical expert sets, gates, union layout
    ids = m.ids.cpu().tolist()[:m.S]
    assert ids[0] == E
    used = [e for e in ids[1:] if e >= 0]
    assert used == sorted(set(idx.flatten().tolist())), (used, idx)
    assert all(e < 0 for e in ids[1 + len(used):])
    wts = m.wts.cpu()
    for b in range(h.shape[0]):
        for j in range(k):
            e = int(idx[b, j])
            s = 1 + used.index(e)
            assert abs(float(wts[s, b]) - float(scores[b, j])) < 1e-5
        unsel = [1 + i for i, e in enumerate(used) if e not in idx[b].tolist()]
        assert all(float(wts[s, b]) == 0.0 for s in unsel)
    # output: y = out - h vs reference within tol * max|y| (+ fp16 rounding of out)
    y_ref = ref - h.float().cpu()
    err = (o - ref).abs()
    bound = tol * y_ref.abs().amax(1, keepdim=True) + ref.abs() * 2.0 ** -10
    assert (err <= bound).all(), (err.max().item(), y_ref.abs().max().item(), (err / bound).max().item())
    return out


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("dist", ["gauss", "big", "outlier", "heavy", "corr"])
def test_qwen36_shape(fmt, n, dist):
    if dist == "corr" and n == 1:
        pytest.skip("corr needs n > 1")
    w = random_moe_weights(*QWEN36[:3], fmt, seed=n * 7 + len(dist), scale_jitter=True)
    m = FusedMoE(*QWEN36, fmt, n, weights=w)
    _check(m, _x(dist, n, QWEN36[2], seed=n + 3 * len(dist)), w, QWEN36)


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("cfg", [None, dict(num_warps=4, RR=1, up_pre=0, down_pre=0), dict(up=(2, 4, 2, 16), down=(1, 4, 8, 4), RR=1), dict(ord=1)])
def test_small_shape_and_cfgs(fmt, n, cfg):
    if cfg and "up" in cfg and fmt == "int8":
        cfg = dict(up=(2, 4, 1, 32), down=(2, 4, 4, 8), RR=1)
    w = random_moe_weights(*SMALL[:3], fmt, seed=5, scale_jitter=True)
    m = FusedMoE(*SMALL, fmt, n, weights=w, cfg=cfg)
    _check(m, _x("gauss", n, SMALL[2], seed=11), w, SMALL)


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("n", [2, 3, 4])
def test_tensor_core_tiles(fmt, n):
    # experimental tensor-core path: correct, but spills at BB = 2..4 (refused by default by the spill gate)
    cfg = dict(num_warps=2, up=(1, 4, 8, 4), down=(1, 4, 8, 4), up_mma=True, down_mma=True)
    w = random_moe_weights(*QWEN36[:3], fmt, seed=21, scale_jitter=True)
    m = FusedMoE(*QWEN36, fmt, n, weights=w, cfg=cfg, allow_spills=True)
    _check(m, _x("gauss", n, QWEN36[2], seed=n), w, QWEN36)


def test_same_tokens_union_is_k():
    w = random_moe_weights(*QWEN36[:3], "int4", seed=2)
    m = FusedMoE(*QWEN36, "int4", 4, weights=w)
    _check(m, _x("same", 4, QWEN36[2], seed=9), w, QWEN36)
    assert int((m.ids[1:m.S] >= 0).sum()) == QWEN36[3]


def test_replay_determinism_and_reset():
    w = random_moe_weights(*QWEN36[:3], "int4", seed=3)
    m = FusedMoE(*QWEN36, "int4", 3, weights=w)
    h = _x("gauss", 3, QWEN36[2], seed=4)
    o1 = m.step(h).clone()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        m.step(h)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        m.step(h)
    for _ in range(20):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(m.out, o1)
    m.check()  # ticket counter consistent (gen-relative counters, no reset needed)


@pytest.mark.parametrize("fmt", ["int4", "int8"])
def test_pregate(fmt):
    E, f, d, k = QWEN36
    wa = random_moe_weights(E, f, d, fmt, seed=30)
    wb = random_moe_weights(E, f, d, fmt, seed=31)
    a = FusedMoE(E, f, d, k, fmt, 2, weights=wa)
    b = FusedMoE(E, f, d, k, fmt, 2, weights=wb)
    h = _x("gauss", 2, d, seed=12)
    a.step(h)  # normal step: a's own routing
    a.check()
    a.set_pregate(b)
    out = a.step(h)  # uses a.ids from the previous launch, fills b.ids from b's router on a's normed input
    a.check()
    ref, _, _, _ = reference_moe(wa, h, E, f, d, k)
    assert (out.float().cpu() - ref).abs().max() < 1e-2 * (ref - h.float().cpu()).abs().max() + 2e-3 * ref.abs().max()
    _, idx_b, sc_b, _ = reference_moe(wa, h, E, f, d, k, router_override=wb["router"][:E])
    used = [e for e in b.ids.cpu().tolist()[1:b.S] if e >= 0]
    assert used == sorted(set(idx_b.flatten().tolist()))


def test_watchdog_no_hang():
    w = random_moe_weights(*SMALL[:3], "int4", seed=1)
    m = FusedMoE(*SMALL, "int4", 1, weights=w, max_spin=2000)
    hc0 = 16 * (4 + m.nfl)  # h[0] (shared expert) arrival counter: one arrival short -> shared down never ready
    m.cnt[hc0] -= 1
    m.step(_x("gauss", 1, SMALL[2], seed=1))
    with pytest.raises(RuntimeError, match="watchdog"):
        m.check()
    m.cnt[hc0] += 1
    m.err.zero_()
    _check(m, _x("gauss", 1, SMALL[2], seed=2), w, SMALL)


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("n,dist", [(1, "gauss"), (2, "corr"), (3, "gauss"), (4, "corr"), (4, "same")])
@pytest.mark.parametrize("ordr", [1, 2])
def test_task_orders(fmt, n, dist, ordr):
    """F4 / F3 task orders (ord=1: up before down; ord=2: routed tickets compacted by the actual union)."""
    w = random_moe_weights(*QWEN36[:3], fmt, seed=40 + n, scale_jitter=True)
    m = FusedMoE(*QWEN36, fmt, n, weights=w, cfg=dict(ord=ordr))
    for rep in range(2):  # second launch: generation-relative counters across varying union sizes
        _check(m, _x(dist, n, QWEN36[2], seed=n + rep), w, QWEN36)
        assert int(m.ids[m.S]) == int((m.ids[1:m.S] >= 0).sum())


@pytest.mark.parametrize("fmt", ["int4", "int8"])
def test_pregate_ord2(fmt):
    E, f, d, k = QWEN36
    wa = random_moe_weights(E, f, d, fmt, seed=50)
    wb = random_moe_weights(E, f, d, fmt, seed=51)
    a = FusedMoE(E, f, d, k, fmt, 3, weights=wa, cfg=dict(ord=2))
    b = FusedMoE(E, f, d, k, fmt, 3, weights=wb, cfg=dict(ord=2))
    h = _x("corr", 3, d, seed=13)
    a.step(h)
    a.check()
    a.set_pregate(b)
    for _ in range(2):
        out = a.step(h)
        a.check()
        ref, _, _, _ = reference_moe(wa, h, E, f, d, k)
        assert (out.float().cpu() - ref).abs().max() < 1e-2 * (ref - h.float().cpu()).abs().max() + 2e-3 * ref.abs().max()
    _, idx_b, _, _ = reference_moe(wa, h, E, f, d, k, router_override=wb["router"][:E])
    assert [e for e in b.ids.cpu().tolist()[1:b.S] if e >= 0] == sorted(set(idx_b.flatten().tolist()))
