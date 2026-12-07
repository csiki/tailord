"""FastMoE with the shared expert at int8 (moe_shared="int8": own int8 QWeights read by slot 0 of the grouped kernels,
routed experts stay in the stacked format). On the E = 256 / top-8 / d = 2048 tiny checkpoint of test_fast_moe_v2:
graph / v2 / mma decode reproduce the quantized reference (QTensor.extra), MTP-k reproduces plain greedy, the fast
prefill agrees with the reference prefill, and weight_bytes accounts the separate shared expert."""
import pytest
import torch

from test_fast_moe import _prompt
from test_fast_moe_v2 import ckpt  # noqa: F401  (module fixture)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_M = {}


def _model(ckpt, kind):  # noqa: F811
    from oops.model.fast_moe import FastMoE
    if kind not in _M:
        kw = dict(precision="int4", max_len=2048)
        if kind != "base":
            kw["moe_shared"] = "int8"
        if kind == "v2":
            kw["moe_path"] = "v2"
        if kind == "mma":
            kw["moe_cfg"] = {"mma": 3}
        m = FastMoE.from_pretrained(ckpt, **kw)
        m.build()
        _M[kind] = m
    return _M[kind]


@pytest.fixture(scope="module", autouse=True)
def _cleanup():
    yield
    _M.clear()
    torch.cuda.empty_cache()


def _ref_greedy(fm, ids, n):
    ref = fm.ref
    st = ref.new_state(1, len(ids) + n + 4, mtp=False)
    with torch.no_grad():
        out = ref(torch.tensor([ids], device="cuda"), st, logits="last")
        rt = [int(out.logits[0, -1].argmax())]
        for _ in range(n - 1):
            out = ref(torch.tensor([[rt[-1]]], device="cuda"), st, logits="last")
            rt.append(int(out.logits[0, -1].argmax()))
    return rt


def test_shared_weights_separate(ckpt):  # noqa: F811
    b, s = _model(ckpt, "base"), _model(ckpt, "graph")
    L = s.layers[0]
    assert L.w_up_sh is not None and L.w_up_sh.fmt == "int8" and L.w_down_sh.fmt == "int8"
    assert L.w_up.N == L.E * L.f and _model(ckpt, "base").layers[0].w_up.N == (L.E + 1) * L.f
    wb, wbb = s.weight_bytes(), b.weight_bytes()
    assert wb["shared_experts"] > 0 and wbb["shared_experts"] == 0
    assert wb["expert_active_per_token"] > wbb["expert_active_per_token"]  # int8 shared > int4 shared


@pytest.mark.parametrize("kind", ["graph", "v2", "mma"])
def test_decode_matches_reference(ckpt, kind):  # noqa: F811
    fm = _model(ckpt, kind)
    ids = _prompt(200, seed=1)
    n = 24
    toks = fm.generate(ids, n)
    rt = _ref_greedy(fm, ids, n)
    agree = sum(a == b for a, b in zip(toks, rt))
    assert toks[:8] == rt[:8] and agree >= n - 4, (toks, rt)


@pytest.mark.parametrize("kind", ["graph", "v2", "mma"])
def test_step_logits_close(ckpt, kind):  # noqa: F811
    fm = _model(ckpt, kind)
    ids = _prompt(64, seed=3)
    x0 = fm.prefill(ids)
    fm.run("decode")
    torch.cuda.synchronize()
    lg = fm.logits[0].float().clone()
    ref = fm.ref
    st = ref.new_state(1, 256, mtp=False)
    with torch.no_grad():
        ref(torch.tensor([ids], device="cuda"), st, logits="none")
        rl = ref(torch.tensor([[x0]], device="cuda"), st, logits="last").logits[0, -1].float()
    err = float((lg - rl).abs().max() / rl.abs().max())
    assert err < 2e-2, err


@pytest.mark.parametrize("kind,k", [("graph", 1), ("graph", 3), ("v2", 3), ("mma", 3), ("mma", 5)])
def test_spec_matches_plain(ckpt, kind, k):  # noqa: F811
    fm = _model(ckpt, kind)
    ids = _prompt(300, seed=2)
    assert fm.generate_spec(ids, 40, k=k) == fm.generate(ids, 40)


def test_mma_equals_graph(ckpt):  # noqa: F811
    a, b = _model(ckpt, "graph"), _model(ckpt, "mma")
    for seed in (2, 5):
        ids = _prompt(300, seed=seed)
        assert a.generate_spec(ids, 40, k=4) == b.generate_spec(ids, 40, k=4)


def test_v2_bit_identical_to_graph(ckpt):  # noqa: F811
    a, b = _model(ckpt, "graph"), _model(ckpt, "v2")
    ids = _prompt(200, seed=4)
    assert a.generate(ids, 32) == b.generate(ids, 32)
