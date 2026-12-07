"""prefill_fast conv_prefill (Triton, no cat/transposes) vs ref_ops._conv: outputs within fp16 rounding, conv state
identical, for chunked calls (state carried across chunks)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("wdt", [torch.float16, torch.float32])
@pytest.mark.parametrize("T", [3, 17, 300, 2048])
def test_conv_prefill_fast(T, wdt):
    from oops.model import ref_ops
    from oops.model.prefill_fast import conv_prefill_fast
    g = torch.Generator(device="cuda").manual_seed(T)
    C, K = 8192, 4
    w = (torch.randn(C, K, device="cuda", generator=g) * 0.4).to(wdt)
    st_a = torch.randn(1, C, K - 1, device="cuda", generator=g).half()
    st_b = st_a.clone()
    for _ in range(2):
        x = torch.randn(1, T, C, device="cuda", generator=g).half()
        ya = ref_ops._conv(x, st_a, w)
        yb = conv_prefill_fast(x, st_b, w)
        assert torch.equal(st_a, st_b)
        err = (ya.float() - yb.float()).abs()
        assert err.max() <= 2e-3 * ya.float().abs().max() + 1e-3, err.max()
        assert (err > 0).float().mean() < 0.05
