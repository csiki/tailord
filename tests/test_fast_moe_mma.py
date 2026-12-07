"""FastMoE with the opt-in tensor-core MoE GEMVs for wide verifies (moe_cfg {"mma": T_min}, oops.kernels.moe_mma) vs
the default graph path, on the small random E = 256 / top-8 / d = 2048 checkpoint of test_fast_moe_v2. T < T_min is
untouched (bit-identical); T >= T_min agrees within fp16 rounding (greedy MTP-k tokens equal on these prompts)."""
import pytest
import torch

from test_fast_moe import _prompt
from test_fast_moe_v2 import ckpt  # noqa: F401  (module fixture)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_M = {}


@pytest.fixture(scope="module")
def pair(ckpt):  # noqa: F811
    from oops.model.fast_moe import FastMoE
    a = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048, moe_cfg={"mma": 0})  # CUDA-core path
    a.build()
    b = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048, moe_cfg={"mma": 3})
    b.build()
    yield a, b
    del a, b
    torch.cuda.empty_cache()


def test_mma_cfg(pair):
    a, b = pair
    assert a.mma_cfg is None and b.mma_cfg == {"T": 3}
    assert b.auto_k_max == b.auto_k_max_mma and a.auto_k_max == 3
    L = b.layers[0]
    assert not b._use_mma(L, 2) and b._use_mma(L, 3) and b._use_mma(L, 8)


def test_mma_untouched_below_threshold(pair):
    a, b = pair
    ids = _prompt(200, seed=1)
    assert a.generate(ids, 24) == b.generate(ids, 24)
    assert a.generate_spec(ids, 32, k=1) == b.generate_spec(ids, 32, k=1)


@pytest.mark.parametrize("k", [2, 4, 5, 7])
def test_mma_spec_equal(pair, k):
    a, b = pair
    for seed in (2, 5):
        ids = _prompt(300, seed=seed)
        pa = a.generate_spec(ids, 40, k=k)
        pb = b.generate_spec(ids, 40, k=k)
        assert pa == pb, (k, seed, pa, pb)


def test_mma_verify_logits_close(pair):
    """One T = 6 verify step: logits within fp16 rounding of the graph path's."""
    a, b = pair
    ids = _prompt(64, seed=3)
    out = []
    for m in (a, b):
        m.generate_spec(ids, 12, k=5)
        out.append(m.logits[:6].float().clone())
    err = (out[0] - out[1]).abs().max().item()
    assert err <= 2e-2 * out[0].abs().max().item() + 1e-2, err


def test_set_mma_switch(pair):
    a, b = pair
    ids = _prompt(150, seed=4)
    ref_g, ref_m = a.generate_spec(ids, 24, k=5), b.generate_spec(ids, 24, k=5)
    a.set_mma(3)
    assert a.mma_cfg == {"T": 3} and a.auto_k_max == a.auto_k_max_mma
    assert a.generate_spec(ids, 24, k=5) == ref_m
    a.set_mma(None)
    assert a.mma_cfg is None and a.auto_k_max == 3
    assert a.generate_spec(ids, 24, k=5) == ref_g
