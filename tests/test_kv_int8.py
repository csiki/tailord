"""int8 KV cache (per-(head, token) fp16 absmax scales): attn_step kernel (T = 1..8, plain and fused reduce) vs the
registry "ref" attn_step on the same int8 cache; the new rows' int8 values and scales must match exactly
(state.quant_kv_rows == attn_decode._quant_row up to rounding ties); QKVCache write / dequant round trip; and
FastMoE(kv="int8") end-to-end on the tiny MoE checkpoints (decode close to fp16 KV, MTP-k == plain greedy)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _case(T, L, QH, KVH, D, seed):
    from oops.model.state import quant_kv_rows
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).half()  # noqa: E731
    kf, vf = r(1, KVH, L + 16, D), r(1, KVH, L + 16, D)
    kq, ks = quant_kv_rows(kf)
    vq, vs = quant_kv_rows(vf)
    qg, k, v, qnw, knw = r(T, QH * 2 * D), r(T, KVH * D), r(T, KVH * D), r(D) * 0.3, r(D) * 0.3
    pos = torch.tensor([L], dtype=torch.int32, device="cuda")
    return kq, vq, ks.contiguous(), vs.contiguous(), qg, k, v, qnw, knw, pos


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("L", [0, 5, 700, 5000])
@pytest.mark.parametrize("dims", [(16, 4, 256), (16, 2, 256)])
def test_attn_step_int8(T, L, fused, dims):
    from oops.kernels import step as K
    from oops.model import fast  # noqa: F401  (registers the ops)
    from oops.model import registry as R
    from oops.ref.attn_gdn import rope_inv_freq
    QH, KVH, D = dims
    if (QH // KVH) * T > 64:
        pytest.skip("verify rows > 64")
    kq, vq, ks, vs, qg, k, v, qnw, knw, pos = _case(T, L, QH, KVH, D, 1000 * T + L + KVH)
    inv = rope_inv_freq(D, 0.25, 1e7)
    outs = {}
    for impl in ("triton", "ref"):
        kw = dict(fused=fused) if impl == "triton" else {}
        kc2, vc2, ks2, vs2 = kq.clone(), vq.clone(), ks.clone(), vs.clone()
        out = torch.full((T, QH * D), float("nan"), device="cuda", dtype=torch.half)
        ws = K.AttnStepWorkspace(T, QH, D, K.attn_nsplit(L + 16))
        R._IMPLS["attn_step"][(impl, None)](qg, k, v, pos, kc2, vc2, qnw, knw, inv, out=out, ws=ws,
                                            k_scale=ks2, v_scale=vs2, **kw)
        if impl == "triton" and fused:
            assert int(ws.cnt.abs().sum()) == 0
        outs[impl] = (out.float(), kc2[0, :, L:L + T], vc2[0, :, L:L + T], ks2[0, :, L:L + T].float(),
                      vs2[0, :, L:L + T].float())
    (oa, ka, va, ksa, vsa), (ob, kb, vb, ksb, vsb) = outs["triton"], outs["ref"]
    assert not oa.isnan().any()
    assert (oa - ob).abs().max() < 1e-2 * max(1.0, ob.abs().max().item())
    assert (ksa - ksb).abs().max() <= 1e-3 * ksb.abs().max() and (vsa - vsb).abs().max() <= 1e-3 * vsb.abs().max()
    # rows are quantized from the kernels' fp32 normed/roped k: allow off-by-one at rounding ties
    assert (ka.int() - kb.int()).abs().max() <= 1 and (va.int() - vb.int()).abs().max() <= 1
    assert (ka != kb).float().mean() < 0.01


def test_qkvcache_roundtrip():
    from oops.model.state import QKVCache
    B, H, S, D = 1, 2, 64, 256
    z8 = lambda: torch.zeros(B, H, S, D, dtype=torch.int8, device="cuda")  # noqa: E731
    zs = lambda: torch.zeros(B, H, S, dtype=torch.float16, device="cuda")  # noqa: E731
    c = QKVCache(z8(), z8(), zs(), zs())
    k = torch.randn(B, 10, H, D, device="cuda").half()
    v = torch.randn(B, 10, H, D, device="cuda").half()
    c.write(k, v, torch.tensor([0], device="cuda"), slice(None))
    c.write(k[:, :4], v[:, :4], torch.tensor([10], device="cuda"), slice(None))
    assert c.n == 14 and c.k.shape == (B, H, 14, D)
    ref = k.transpose(1, 2).float()
    err = (c.k[:, :, :10].float() - ref).abs().amax(-1) / ref.abs().amax(-1)
    assert err.max() < 1.0 / 127 + 1e-3


# ----------------------------------------------------------------------------- FastMoE end to end
from test_fast_moe import _prompt  # noqa: E402
from test_fast_moe_v2 import ckpt  # noqa: E402,F401

_M = {}


def _model(ckpt, kv, **kw):  # noqa: F811
    from oops.model.fast_moe import FastMoE
    key = (kv, tuple(sorted(kw.items())))
    if key not in _M:
        m = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048, kv=kv, **kw)
        m.build()
        _M[key] = m
    return _M[key]


@pytest.fixture(scope="module", autouse=True)
def _cleanup():
    yield
    _M.clear()
    torch.cuda.empty_cache()


def test_fastmoe_int8_alloc(ckpt):  # noqa: F811
    m = _model(ckpt, "int8")
    L = next(L for L in m.layers if L.kind == "attn")
    assert L.kc.dtype == torch.int8 and L.ks.dtype == torch.float16 and L.ks.shape == L.kc.shape[:3]


@pytest.mark.parametrize("prefill", ["ref", "fast"])
def test_fastmoe_int8_step_close(ckpt, prefill):  # noqa: F811
    """One decode step after prefill: int8-KV logits close to the fp16-KV build's."""
    a, b = _model(ckpt, "fp16", prefill=prefill), _model(ckpt, "int8", prefill=prefill)
    ids = _prompt(300, seed=3)
    la = []
    for m in (a, b):
        x0 = m.prefill(ids)
        m.run("decode")
        torch.cuda.synchronize()
        la.append((x0, m.logits[0].float().clone()))
    assert la[0][0] == la[1][0]
    err = float((la[0][1] - la[1][1]).abs().max() / la[0][1].abs().max())
    assert err < 5e-2, err


@pytest.mark.parametrize("k", [1, 3, 5])
def test_fastmoe_int8_spec_matches_plain(ckpt, k):  # noqa: F811
    m = _model(ckpt, "int8")
    ids = _prompt(300, seed=2)
    assert m.generate_spec(ids, 40, k=k) == m.generate(ids, 40)


def test_fastmoe_int8_greedy_close_to_fp16(ckpt):  # noqa: F811
    a, b = _model(ckpt, "fp16"), _model(ckpt, "int8")
    ids = _prompt(200, seed=1)
    ta, tb = a.generate(ids, 32), b.generate(ids, 32)
    assert ta[:8] == tb[:8] and sum(x == y for x, y in zip(ta, tb)) >= 24, (ta, tb)
