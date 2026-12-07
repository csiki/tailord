"""Serving-time top-k override (OOPS_MOE_K / OOPS_MOE_KDEN): topk_union_kernel KDEN path vs torch."""
import pytest
import torch
import triton

from oops.kernels.moe_gemv import topk_union_kernel


@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("k1,k2", [(4, 16), (6, 8), (4, 0)])
def test_topk_kden(T, k1, k2):
    torch.manual_seed(0)
    E = 256
    lg = (torch.randn(T, E + 1, device="cuda") * 1.5).half()
    BB = triton.next_power_of_2(T)
    S = 1 + min(T * k1, E)
    ids = torch.full((S,), -1, dtype=torch.int32, device="cuda")
    wts = torch.zeros(S, BB, device="cuda")
    topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=256, TOPK=k1, SG=True, KDEN=k2,
                            num_warps=1 if BB == 1 else 4)
    p = torch.softmax(lg[:, :E].float(), -1)
    kk = max(k1, k2)
    top, idx = torch.topk(p, kk, -1)
    g = top[:, :k1] / top.sum(-1, keepdim=True)
    idx = idx[:, :k1]
    union = torch.unique(idx).int()
    assert torch.equal(ids[1:1 + union.numel()], union)
    for b in range(T):
        for j in range(k1):
            s = 1 + int((union == idx[b, j]).nonzero())
            torch.testing.assert_close(wts[s, b], g[b, j], rtol=2e-6, atol=1e-7)
    assert int((wts[1:1 + union.numel(), :T] > 0).sum()) == T * k1


@pytest.mark.parametrize("T", [1, 4])
def test_topk_tau(T):
    torch.manual_seed(1)
    E, k, tau = 256, 8, 0.06
    lg = (torch.randn(T, E + 1, device="cuda") * 1.5).half()
    BB = triton.next_power_of_2(T)
    S = 1 + min(T * k, E)
    ids = torch.full((S,), -1, dtype=torch.int32, device="cuda")
    wts = torch.zeros(S, BB, device="cuda")
    topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=256, TOPK=k, SG=True, TAU=tau,
                            num_warps=1 if BB == 1 else 4)
    p = torch.softmax(lg[:, :E].float(), -1)
    top, idx = torch.topk(p, k, -1)
    g = top / top.sum(-1, keepdim=True)
    keep = g >= tau
    keep[:, 0] = True
    union = torch.unique(idx[keep]).int()
    assert torch.equal(ids[1:1 + union.numel()], union)
    assert union.numel() + 1 == S or int(ids[1 + union.numel()]) == -1
    for b in range(T):
        for j in range(k):
            if keep[b, j]:
                s = 1 + int((union == idx[b, j]).nonzero())
                torch.testing.assert_close(wts[s, b], g[b, j], rtol=2e-6, atol=1e-7)
    assert int((wts[1:1 + union.numel(), :T] > 0).sum()) == int(keep.sum())


@pytest.mark.parametrize("T", [1, 4])
def test_topk_tau_union(T):
    torch.manual_seed(2)
    E, k, tau = 256, 8, 0.10
    lg = (torch.randn(T, E + 1, device="cuda") * 1.5).half()
    BB = triton.next_power_of_2(T)
    S = 1 + min(T * k, E)
    ids = torch.full((S,), -1, dtype=torch.int32, device="cuda")
    wts = torch.zeros(S, BB, device="cuda")
    topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=256, TOPK=k, SG=True, TAU_U=tau,
                            num_warps=1 if BB == 1 else 4)
    p = torch.softmax(lg[:, :E].float(), -1)
    top, idx = torch.topk(p, k, -1)
    g = top / top.sum(-1, keepdim=True)
    gm = torch.zeros(E, device="cuda").scatter_reduce(0, idx.reshape(-1), g.reshape(-1), reduce="amax")
    keep_e = gm >= tau
    keep_e[idx[:, 0]] = True
    union = keep_e.nonzero()[:, 0].int()
    assert torch.equal(ids[1:1 + union.numel()], union)
    keep = keep_e[idx]
    for b in range(T):
        for j in range(k):
            if keep[b, j]:
                s = 1 + int((union == idx[b, j]).nonzero())
                torch.testing.assert_close(wts[s, b], g[b, j], rtol=2e-6, atol=1e-7)
    assert int((wts[1:1 + union.numel(), :T] > 0).sum()) == int(keep.sum())


def test_served_drop_rows_and_paths(monkeypatch):
    """union drop groups never cross [B, T] rows; ref_ops.moe and prefill_fast.moe_route route identically."""
    import torch
    from oops.model import ref_ops
    from oops.model import prefill_fast as PF
    torch.manual_seed(0)
    monkeypatch.setenv("OOPS_MOE_TAU_U", "0.12")
    n, k, E = 2 * 6, 8, 64
    top = torch.softmax(torch.randn(n, E) * 2, -1)
    top, idx = torch.topk(top, k, -1)
    top = top / top.sum(-1, keepdim=True)
    a = ref_ops.served_drop(top.clone(), idx, T=6)
    b = torch.cat([ref_ops.served_drop(top[:6].clone(), idx[:6], T=6),
                   ref_ops.served_drop(top[6:].clone(), idx[6:], T=6)])
    assert torch.equal(a, b)
    assert (a[:, 0] > 0).all() and (a == 0).any()
    if torch.cuda.is_available():
        h = torch.randn(1, 8, 32, device="cuda").half()
        router = (torch.randn(E + 1, 32, device="cuda") * 0.5).half()
        i1, g1 = PF.moe_route(h[0], router, k, None, 8)
        logits = ref_ops.linear(h[0], ref_ops._rows(router, 0, E))
        p = torch.softmax(logits, -1, dtype=torch.float)
        t, i = torch.topk(p, k, -1)
        g2 = ref_ops.served_drop(t / t.sum(-1, keepdim=True), i, 8).to(logits.dtype)
        assert torch.equal(i1, i) and torch.equal(g1, g2)
