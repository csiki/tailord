"""FastMoE with moe_path="v2" (oops.kernels.moe_v2) vs the default moe_gemv graph path on a small random Qwen3.5-MoE
checkpoint (test_fast_moe's generator, but E = 256 / top-8 as in Qwen3.6-35B-A3B, so the v2 gates use the bit-exact
softmax tree): identical step logits, greedy tokens and MTP-k results."""
import json

import pytest
import torch

import test_fast_moe as tf
from test_fast_moe import _prompt

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from safetensors.torch import save_file
    saved = tf.E, tf.K_TOP, tf.F, tf.TYPES, tf.D
    # E = 256 / top-8 / d = 2048 as Qwen3.6-35B-A3B: the bit-exact gate tree and the fused add_rmsnorm both apply
    tf.E, tf.K_TOP, tf.F, tf.TYPES, tf.D = 256, 8, 128, ["linear_attention", "full_attention"], 2048
    try:
        d = tmp_path_factory.mktemp("tiny_moe256")
        (d / "config.json").write_text(json.dumps(tf._cfg()))
        save_file(tf._tensors(), str(d / "model.safetensors"))
    finally:
        tf.E, tf.K_TOP, tf.F, tf.TYPES, tf.D = saved
    return d


_MODELS = {}


@pytest.fixture(scope="module", params=["v2", "v2n", "v2l2", "v2l1"])
def pair(ckpt, request):
    from oops.model.fast_moe import FastMoE
    if "graph" not in _MODELS:
        _MODELS["graph"] = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048)
        _MODELS["graph"].build()
    p = request.param
    b = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048, moe_path="v2" if p == "v2n" else p,
                                moe_cfg={"v2.fuse_norm": True} if p == "v2n" else None)
    b.build()
    yield _MODELS["graph"], b
    del b
    torch.cuda.empty_cache()


def test_v2_ops(pair):
    a, b = pair
    assert a.moe_path == "graph" and b.moe_path in ("v2", "v2l2", "v2l1")


def test_v2_decode_equal(pair):
    a, b = pair
    ids = _prompt(200, seed=1)
    assert a.generate(ids, 32) == b.generate(ids, 32)
    b.check_watchdog()  # generate already checks (v2l*); explicit for the record


def test_v2_step_logits(pair):
    a, b = pair
    ids = _prompt(64, seed=3)
    out = []
    for m in (a, b):
        m.prefill(ids)
        m.run("decode")
        torch.cuda.synchronize()
        out.append(m.logits[0].float().clone())
    b.check_watchdog()  # direct graph replay: the caller checks
    assert torch.equal(out[0], out[1]), float((out[0] - out[1]).abs().max())


@pytest.mark.parametrize("k", [1, 3, 5])
def test_v2_spec_equal(pair, k):
    a, b = pair
    ids = _prompt(300, seed=2)
    pa = a.generate_spec(ids, 40, k=k)
    pb = b.generate_spec(ids, 40, k=k)
    assert pa == pb, (pa, pb)
    assert a.generate_spec(ids, 40, k=0) == b.generate_spec(ids, 40, k=0)


def test_set_moe_path(ckpt):
    from oops.model.fast_moe import FastMoE
    m = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048)
    m.build()
    ids = _prompt(150, seed=4)
    g = m.generate_spec(ids, 24, k=2)
    m.set_moe_path("v2l1")
    assert m.generate_spec(ids, 24, k=2) == g
    m.set_moe_path("graph")
    assert m.generate_spec(ids, 24, k=2) == g


def test_graph_step_logits_repeatable(pair):
    """Control: the default path itself reproduces its step logits bitwise across prefills."""
    a, _ = pair
    ids = _prompt(64, seed=3)
    out = []
    for _ in range(2):
        a.prefill(ids)
        a.run("decode")
        torch.cuda.synchronize()
        out.append(a.logits[0].float().clone())
    assert torch.equal(out[0], out[1]), float((out[0] - out[1]).abs().max())


def test_watchdog_raises(pair):
    """A set ERR flag (what moe_layer_kernel's MAX_SPIN timeout leaves behind) must make generate / generate_spec raise
    on the spinning paths (v2l1 / v2l2) instead of returning wrong tokens; graph / v2 never read it."""
    a, b = pair
    ids = _prompt(80, seed=5)
    a.check_watchdog()  # graph path: no-op
    v = b.moe_buf[1]["v2"]
    assert int(v.err.item()) == 0
    v.err.fill_(1)
    try:
        if b.moe_path in ("v2l1", "v2l2"):
            with pytest.raises(RuntimeError, match="watchdog"):
                b.generate(ids, 4)
            with pytest.raises(RuntimeError, match="watchdog"):
                b.generate_spec(ids, 8, k=2)
        else:
            b.check_watchdog()
            assert len(b.generate(ids, 4)) == 4
    finally:
        v.err.zero_()
    b.check_watchdog()
