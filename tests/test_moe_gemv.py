"""Correctness of the grouped MoE decode step (oops.kernels.moe_gemv) vs an fp32 torch reference."""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from oops.kernels.moe_gemv import MoELayer  # noqa: E402
from oops.kernels.quant import quantize  # noqa: E402


def _layer(E, f, d, k, fmt, B, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = lambda n, kk, s=0.02: torch.randn(n, kk, device="cuda", generator=g) * s  # noqa: E731
    weights = dict(router=quantize(w(E, d, 0.05), "fp16"), gate=quantize(w((E + 1) * f, d), fmt),
                   up=quantize(w((E + 1) * f, d), fmt), down=quantize(w((E + 1) * d, f), fmt))
    return MoELayer(E, f, d, k, fmt, B, weights=weights)


@pytest.mark.parametrize("fmt", ["int4", "int8", "fp16"])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("shape", [(64, 256, 512, 8), (32, 640, 2560, 10)])
def test_moe_step(fmt, B, shape):
    E, f, d, k = shape
    L = _layer(E, f, d, k, fmt, B)
    x = torch.randn(B, d, device="cuda", dtype=torch.float16)
    res = torch.randn(B, d, device="cuda", dtype=torch.float16)
    out = L.step(x, res).float()
    ref, top = L.reference(x, res)
    ids = L.ids.cpu().tolist()
    assert ids[0] == E
    used = sorted({int(e) for e in top.flatten().tolist()})
    assert [i for i in ids[1:] if i >= 0] == used
    delta = (out - res.float())
    rdelta = (ref - res.float())
    err = (delta - rdelta).abs().max().item() / rdelta.abs().max().item()
    assert err < 2e-2, err
