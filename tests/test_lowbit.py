"""X3 emulation helpers (plan/THROUGHPUT_NEXT.md): high bit-plane int4 view and the union-level low-bit mask. CPU."""
import torch

from oops.kernels.quant import dequantize, hiplane_int4, quantize, unpack_q
from oops.model import ref_ops


def test_hiplane_matches_truncated_codes():
    w = torch.randn(64, 256)
    qw = quantize(w, "int4", group=128)
    hp = hiplane_int4(qw)
    q = unpack_q(qw)
    assert torch.equal(unpack_q(hp), q & 12)
    s = qw.sz[..., 0].float().repeat_interleave(128, 1)
    b = qw.sz[..., 1].float().repeat_interleave(128, 1)
    want = (q & 12).float() * s + (b + 1.5 * s)
    assert torch.allclose(dequantize(hp), want, atol=4e-3)  # fp16 rounding of b + 1.5 s
    # error bounded by 1.5 code steps (+ fp16 rounding of the offset)
    assert ((dequantize(hp) - dequantize(qw)).abs() <= 1.5 * s + 4e-3).all()


def test_lowbit_mask_union_level():
    # one row of 8 positions (2 groups of 4), k = 2
    idx = torch.tensor([[0, 1], [0, 2], [3, 1], [0, 1], [5, 6], [5, 6], [5, 6], [5, 6]])
    top = torch.tensor([[.9, .05], [.9, .2], [.9, .05], [.9, .05], [.9, .02], [.9, .02], [.9, .02], [.9, .5]])
    ref_ops.ROUTE_STATS.update(low=0, union0=0, lgroups=0)
    low = ref_ops.lowbit_mask(top, idx, 8, 0.1)
    assert not low[:, 0].any()                          # top-1 never low
    assert low[0, 1] and low[2, 1] and low[3, 1]        # expert 1: all gates in group 0 < 0.1
    assert not low[1, 1]                                # expert 2: gate 0.2
    assert not low[4:, 1].any()                         # expert 6: 0.5 in group 1 -> full for the whole group
    assert ref_ops.ROUTE_STATS["lgroups"] == 2 and ref_ops.ROUTE_STATS["low"] == 1


def test_group_gate_max_causal():
    import torch
    from oops.model.ref_ops import _group_gate_max, _group_gate_max_causal
    torch.manual_seed(0)
    T, G, B, E, k = 6, 4, 2, 16, 3
    n = B * T
    idx = torch.stack([torch.randperm(E)[:k] for _ in range(n)])
    top = torch.rand(n, k).sort(-1, descending=True).values
    full, *_ = _group_gate_max(top, idx, T, G)
    caus = _group_gate_max_causal(top, idx, T, G)
    for t in range(n):
        b, p = divmod(t, T)
        g0 = b * T + (p // G) * G
        for j in range(k):
            e = idx[t, j]
            vals_c = [top[u][idx[u] == e].max().item() for u in range(g0, t + 1) if (idx[u] == e).any()]
            vals_f = [top[u][idx[u] == e].max().item() for u in range(g0, min(g0 + G, (b + 1) * T)) if (idx[u] == e).any()]
            assert abs(caus[t, j].item() - max(vals_c)) < 1e-6
            assert abs(full[t, j].item() - max(vals_f)) < 1e-6
    assert (caus <= full + 1e-7).all()
