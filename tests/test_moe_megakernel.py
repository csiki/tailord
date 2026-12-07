"""Persistent MoE megakernel (oops.megakernel.moe_persistent) vs the multi-kernel path (oops.kernels.moe_gemv)
on identical weights; several launches (generation counters, no reset)."""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from oops.kernels.moe_gemv import MoELayer  # noqa: E402
from oops.megakernel.moe_persistent import MoEMegaKernel  # noqa: E402


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("shape", [(64, 512, 2048, 8), (512, 640, 2560, 10)])
def test_megakernel_matches_multikernel(fmt, B, shape):
    E, f, d, k = shape
    L = 3
    mk = MoEMegaKernel(E, f, d, k, fmt, B, L, seed=3)
    x0 = torch.randn(B, d, device="cuda", dtype=torch.float16)
    mk.x[0, :B] = x0
    layers = [MoELayer(E, f, d, k, fmt, B, weights=mk.layer_weights(l)) for l in range(L)]
    x = x0
    for ly in layers:
        x = ly.step(x, x).clone()
    for rep in range(3):
        mk.x[1:] = float("nan")
        mk()
        mk.check()
        for l, ly in enumerate(layers):
            assert torch.equal(mk.ids[l].cpu(), ly.ids.cpu()), (rep, l)
        got = mk.x[L, :B].float()
        err = (got - x.float()).abs().max().item() / x.float().abs().max().item()
        assert err < 1e-2, (rep, err)
    assert int(mk.gen[0]) == 3
