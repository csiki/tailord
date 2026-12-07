"""Fast prefill RMSNorm / gated RMSNorm (oops.model.prefill_fast) vs ref_ops: same rounding order -> equal up to the
fp32 mean's summation order (a few fp16 ulps on rare elements)."""
import pytest
import torch

from oops.model import prefill_fast as P
from oops.model import ref_ops


@pytest.mark.parametrize("shape", [(1, 7, 2048), (2, 300, 2560), (5, 32, 128), (3, 1, 256)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm(shape, dtype):
    g = torch.Generator(device="cuda").manual_seed(sum(shape))
    x = (torch.randn(*shape, device="cuda", generator=g) * 3).to(dtype)
    w = (torch.randn(shape[-1], device="cuda", generator=g) * 0.2).to(dtype)
    for off in (0.0, 1.0):
        a, b = P.rmsnorm_fast(x, w, 1e-6, off), ref_ops.rmsnorm(x, w, 1e-6, off)
        d = (a.float() - b.float()).abs()
        assert d.max() <= 2e-2 * b.float().abs().max() and (d > 0).float().mean() < 0.01


@pytest.mark.parametrize("shape", [(1, 9, 32, 128), (2, 200, 16, 128)])
def test_rmsnorm_gated(shape):
    g = torch.Generator(device="cuda").manual_seed(sum(shape))
    x = (torch.randn(*shape, device="cuda", generator=g) * 2).half()
    z = torch.randn(*shape, device="cuda", generator=g).half()
    w = (1 + torch.randn(shape[-1], device="cuda", generator=g) * 0.1).half()
    a, b = P.rmsnorm_gated_fast(x, z, w, 1e-6), ref_ops.rmsnorm_gated(x, z, w, 1e-6)
    d = (a.float() - b.float()).abs()
    assert d.max() <= 2e-2 * b.float().abs().max() and (d > 0).float().mean() < 0.01
