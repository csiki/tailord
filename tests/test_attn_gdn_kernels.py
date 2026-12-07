"""Correctness of the decode attention / Gated DeltaNet / residual-RMSNorm kernels against fp32 torch
references (oops.ref.attn_gdn), with Qwen3.5-4B dims.

Inputs come from a fresh per-run seed (printed on failure) and several distributions; outputs and
the cache slots the kernels must write are NaN-poisoned before each launch, so unwritten elements fail.
"""
import os

import pytest
import torch

from oops.kernels.attn_decode import attn_decode
from oops.kernels.gdn_decode import conv_state_from_hf, conv_state_to_hf, gdn_decode
from oops.kernels.norm_rope import add_rmsnorm, qk_norm_rope
from oops.ref import attn_gdn as R

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SEED = int.from_bytes(os.urandom(4), "little")
DISTS = ["normal", "uniform", "heavy", "outlier"]
QH, KVH, D = 16, 4, 256
HK, HV, DK, DV, KC = 16, 32, 128, 128, 4


def _gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _x(shape, dist, g, scale=1.0):
    if dist == "normal":
        x = torch.randn(shape, device="cuda", generator=g)
    elif dist == "uniform":
        x = torch.rand(shape, device="cuda", generator=g) * 4 - 2
    elif dist == "heavy":
        z = torch.randn(shape, device="cuda", generator=g)
        c = torch.randn((3, *shape), device="cuda", generator=g).pow(2).mean(0)
        x = (z / c.sqrt()).clamp(-60, 60)
    elif dist == "outlier":
        x = torch.randn(shape, device="cuda", generator=g)
        idx = torch.randint(0, shape[-1], (4,), device="cuda", generator=g)
        x[..., idx] *= 30
    return (x * scale).half()


def _check(y, ref, what, tol=1e-2):
    assert not torch.isnan(y).any(), f"{what}: NaN in output (unwritten?) seed={SEED}"
    ref = ref.float()
    err = (y.float() - ref).abs()
    scale = ref.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    rel = (err / scale).max().item()
    assert rel < tol, f"{what}: max err / max|ref| = {rel:.2e} seed={SEED}"


# ----------------------------------------------------------------------------- attention
def _attn_case(B, int8, dist, T, lens, g):
    inv_freq = R.rope_inv_freq(D, 0.25, 1e7)
    qg = _x((B, QH * 2 * D), dist, g)
    k = _x((B, KVH * D), dist, g)
    v = _x((B, KVH * D), dist, g)
    qnw = (torch.randn(D, device="cuda", generator=g) * 0.3).half()
    knw = (torch.randn(D, device="cuda", generator=g) * 0.3).half()
    pos = torch.tensor(lens, device="cuda", dtype=torch.int32)
    # cached keys look like post-norm keys (O(1) per element, a few large dims)
    kc = torch.randn(B, KVH, T, D, device="cuda", generator=g) * (1 + 2 * torch.rand(D, device="cuda", generator=g))
    vc = _x((B, KVH, T, D), dist, g).float()
    if int8:
        kq, ks = R.quant_int8_ref(kc)
        vq, vs = R.quant_int8_ref(vc)
        return dict(qg=qg, k=k, v=v, pos=pos, k_cache=kq, v_cache=vq, q_norm_w=qnw, k_norm_w=knw,
                    inv_freq=inv_freq, k_scale=ks, v_scale=vs)
    return dict(qg=qg, k=k, v=v, pos=pos, k_cache=kc.half(), v_cache=vc.half(), q_norm_w=qnw, k_norm_w=knw,
                inv_freq=inv_freq)


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("B,lens,nsplit", [(1, [0], None), (1, [1], 3), (1, [777], None), (2, [5000, 33], None),
                                           (4, [100, 2048, 1, 4095], 7), (8, [300] * 8, None),
                                           (1, [131071], None)])
def test_attn_decode(int8, B, lens, nsplit):
    g = _gen(SEED + B + sum(lens))
    T = max(lens) + 1 + 7
    for i, dist in enumerate(DISTS if max(lens) < 10000 else ["normal"]):
        a = _attn_case(B, int8, dist, T, lens, g)
        ref, kn, vn = R.attn_decode_ref(**a)
        pos = a["pos"].long()
        bi = torch.arange(B, device="cuda")
        # poison the slots the kernel must append, and the output
        a["k_cache"][bi, :, pos] = (-128 if int8 else float("nan"))
        a["v_cache"][bi, :, pos] = (-128 if int8 else float("nan"))
        if int8:
            a["k_scale"][bi, :, pos] = float("nan")
            a["v_scale"][bi, :, pos] = float("nan")
        out = torch.full((B, QH * D), float("nan"), device="cuda", dtype=torch.float16)
        attn_decode(**a, out=out, nsplit=nsplit)
        _check(out, ref, f"attn int8={int8} B={B} lens={lens} {dist}", tol=2e-2 if int8 else 1e-2)
        kw, vw = a["k_cache"][bi, :, pos], a["v_cache"][bi, :, pos]
        if int8:
            kw = kw.float() * a["k_scale"][bi, :, pos].float()[..., None]
            vw = vw.float() * a["v_scale"][bi, :, pos].float()[..., None]
        _check(kw, kn, "appended k", tol=1e-2)
        _check(vw, vn, "appended v", tol=1e-2)


def test_attn_decode_graph_replay():
    """Context length lives in device memory: one captured graph serves successive steps."""
    g = _gen(SEED)
    B, T = 2, 600
    a = _attn_case(B, False, "normal", T, [200, 3], g)
    out = torch.empty(B, QH * D, device="cuda", dtype=torch.float16)
    attn_decode(**a, out=out, max_ctx=T)
    a["pos"] += 1
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        attn_decode(**a, out=out, max_ctx=T)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attn_decode(**a, out=out, max_ctx=T)
    for step in range(3):
        a["pos"] += 1
        ref, _, _ = R.attn_decode_ref(**a)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(out, ref, f"graph step {step}")


# ----------------------------------------------------------------------------- gated deltanet
def _gdn_case(B, dist, g):
    C = 2 * HK * DK + HV * DV
    qkv = _x((B, C), dist, g)
    z = _x((B, HV * DV), dist, g)
    a = _x((B, HV), dist, g)
    b = _x((B, HV), dist, g)
    conv_hf = _x((B, C, KC), dist, g)
    rec = torch.randn(B, HV, DK, DV, device="cuda", generator=g) * 0.5
    conv_w = (torch.randn(C, KC, device="cuda", generator=g) * 0.5).half()
    A_log = torch.log(torch.empty(HV, device="cuda").uniform_(0.01, 16, generator=g))
    dt_bias = torch.randn(HV, device="cuda", generator=g)
    norm_w = (1 + 0.2 * torch.randn(DV, device="cuda", generator=g))
    return qkv, z, a, b, conv_hf, rec, conv_w, A_log, dt_bias, norm_w


@pytest.mark.parametrize("B", [1, 2, 3, 8])
@pytest.mark.parametrize("bv,nb", [(None, 1), (128, 1), (32, 2), (16, 8), (32, 4), (64, 1)])
def test_gdn_decode(B, bv, nb):
    g = _gen(SEED + B)
    for dist in DISTS:
        qkv, z, a, b, conv_hf, rec, conv_w, A_log, dt_bias, norm_w = _gdn_case(B, dist, g)
        ref, conv_ref, rec_ref = R.gdn_decode_ref(qkv, z, a, b, conv_hf, rec, conv_w, A_log, dt_bias, norm_w)
        steps = torch.randint(3, 1000, (B,), device="cuda", generator=g, dtype=torch.int32)
        ring = conv_state_from_hf(conv_hf, steps)
        state = rec.clone()
        out = torch.full((B, HV * DV), float("nan"), device="cuda", dtype=torch.float16)
        gdn_decode(qkv, z, a, b, steps, ring, state, conv_w, A_log, dt_bias, norm_w, out=out, block_v=bv, tiles_per_cta=nb)
        _check(out, ref, f"gdn B={B} {dist}", tol=1e-2)
        _check(state.view(B * HV, -1), rec_ref.view(B * HV, -1), f"gdn state B={B} {dist}", tol=1e-4)
        conv_new = conv_state_to_hf(ring, steps + 1)
        assert torch.equal(conv_new.half(), conv_ref.half()), f"conv state seed={SEED}"


def test_gdn_vs_transformers():
    """Cross-check the fp32 reference itself against transformers' Qwen3.5 torch functions."""
    mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    g = _gen(SEED)
    B = 2
    qkv, z, a, b, conv_hf, rec, conv_w, A_log, dt_bias, norm_w = _gdn_case(B, "normal", g)
    ref, conv_ref, rec_ref = R.gdn_decode_ref(qkv, z, a, b, conv_hf, rec, conv_w, A_log, dt_bias, norm_w)
    cs = conv_hf.float().clone()
    y = mod.causal_conv1d_update.__wrapped__(qkv.float()[:, :, None], cs, conv_w.float(), None, "silu") \
        if hasattr(mod.causal_conv1d_update, "__wrapped__") else \
        mod.causal_conv1d_update(qkv.float()[:, :, None], cs, conv_w.float(), None, "silu")
    torch.testing.assert_close(cs, conv_ref)
    y = y[:, :, 0]
    KD = HK * DK
    q = y[:, :KD].view(B, 1, HK, DK).repeat_interleave(2, 2)
    k = y[:, KD:2 * KD].view(B, 1, HK, DK).repeat_interleave(2, 2)
    v = y[:, 2 * KD:].view(B, 1, HV, DV)
    gg = (-A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias))[:, None]
    beta = torch.sigmoid(b.float())[:, None]
    fn = mod.torch_recurrent_gated_delta_rule
    o, S = fn(q, k, v, g=gg, beta=beta, initial_state=rec, output_final_state=True, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(S, rec_ref, rtol=1e-4, atol=1e-4)
    o = o[:, 0]
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w * torch.nn.functional.silu(
        z.float().view(B, HV, DV))
    torch.testing.assert_close(o.reshape(B, -1), ref, rtol=1e-3, atol=1e-3)


def test_attn_ref_vs_transformers():
    mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    g = _gen(SEED)
    B, L = 2, 9
    x = torch.randn(B, KVH, D, device="cuda", generator=g)
    pos = torch.tensor([L, 3], device="cuda")
    inv = R.rope_inv_freq()
    freqs = pos.float()[:, None, None] * inv[None, None, :]  # [B, 1, rot/2]
    emb = torch.cat([freqs, freqs], -1)
    q, _ = mod.apply_rotary_pos_emb(x[:, :, None], x[:, :, None], emb.cos(), emb.sin())
    torch.testing.assert_close(q[:, :, 0], R.rope_ref(x, pos, inv))


# ----------------------------------------------------------------------------- norms
@pytest.mark.parametrize("B", [1, 3, 8])
@pytest.mark.parametrize("N", [2560, 4096])
def test_add_rmsnorm(B, N):
    g = _gen(SEED + N + B)
    for dist in DISTS:
        x = _x((B, N), dist, g)
        res = _x((B, N), dist, g)
        w = (torch.randn(N, device="cuda", generator=g) * 0.3).half()
        ref_y, ref_h = R.add_rmsnorm_ref(x, res, w)
        y = torch.full((B, N), float("nan"), device="cuda", dtype=torch.float16)
        res_k = res.clone()
        add_rmsnorm(x, res_k, w, out=y)
        _check(y, ref_y, f"add_rmsnorm {dist}", tol=5e-3)
        _check(res_k, ref_h, f"residual {dist}", tol=2e-3)


def test_qk_norm_rope():
    g = _gen(SEED)
    B = 3
    x = _x((B, KVH * D), "normal", g)
    w = (torch.randn(D, device="cuda", generator=g) * 0.3).half()
    pos = torch.tensor([0, 17, 120000], device="cuda", dtype=torch.int32)
    inv = R.rope_inv_freq()
    ref = R.rope_ref(R.rmsnorm(x.float().view(B, KVH, D), w), pos, inv)
    y = torch.full((B, KVH * D), float("nan"), device="cuda", dtype=torch.float16)
    qk_norm_rope(x, w, pos, inv, head_dim=D, out=y)
    _check(y.view(B, KVH, D), ref, "qk_norm_rope")
