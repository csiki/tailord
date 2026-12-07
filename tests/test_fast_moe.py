"""FastMoE (oops.model.fast_moe) on a tiny random Qwen3.5-MoE checkpoint written in the HF layout
(model.language_model.* + mtp.*): the CUDA-graph decode (moe_gemv graph path) must reproduce the reference runner at
the same quantization (QTensor weights), and MTP-k speculation must reproduce plain greedy decoding."""
import json

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

D, E, F, K_TOP, V = 512, 16, 256, 4, 4096
TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2


def _cfg():
    return {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
            "tie_word_embeddings": False,
            "text_config": {"hidden_size": D, "num_hidden_layers": len(TYPES), "layer_types": TYPES,
                            "full_attention_interval": 4, "head_dim": 256, "num_attention_heads": 4,
                            "num_key_value_heads": 2, "attn_output_gate": True, "linear_conv_kernel_dim": 4,
                            "linear_key_head_dim": 128, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
                            "linear_value_head_dim": 128, "num_experts": E, "num_experts_per_tok": K_TOP,
                            "moe_intermediate_size": F, "shared_expert_intermediate_size": F,
                            "mtp_num_hidden_layers": 1, "rms_norm_eps": 1e-6, "vocab_size": V,
                            "hidden_act": "silu", "mamba_ssm_dtype": "float32", "max_position_embeddings": 65536,
                            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25,
                                                "rope_type": "default"}}}


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.05: (torch.randn(*s, generator=g) * sc).to(torch.bfloat16)  # noqa: E731
    t = {}

    def layer(pre, kind):
        t[pre + "input_layernorm.weight"] = r(D, sc=0.1)
        t[pre + "post_attention_layernorm.weight"] = r(D, sc=0.1)
        if kind == "linear_attention":
            p = pre + "linear_attn."
            cd = 2 * 2 * 128 + 4 * 128
            t[p + "in_proj_qkv.weight"] = r(cd, D)
            t[p + "in_proj_z.weight"] = r(4 * 128, D)
            t[p + "in_proj_b.weight"] = r(4, D)
            t[p + "in_proj_a.weight"] = r(4, D)
            t[p + "conv1d.weight"] = r(cd, 1, 4, sc=0.3)
            t[p + "A_log"] = (torch.rand(4, generator=g) * 2).float()
            t[p + "dt_bias"] = r(4, sc=0.5)
            t[p + "norm.weight"] = (1 + torch.randn(128, generator=g) * 0.1).float()
            t[p + "out_proj.weight"] = r(D, 4 * 128)
        else:
            p = pre + "self_attn."
            t[p + "q_proj.weight"] = r(4 * 256 * 2, D)
            t[p + "k_proj.weight"] = r(2 * 256, D)
            t[p + "v_proj.weight"] = r(2 * 256, D)
            t[p + "o_proj.weight"] = r(D, 4 * 256)
            t[p + "q_norm.weight"] = r(256, sc=0.1)
            t[p + "k_norm.weight"] = r(256, sc=0.1)
        m = pre + "mlp."
        t[m + "gate.weight"] = r(E, D, sc=0.2)
        t[m + "shared_expert_gate.weight"] = r(1, D, sc=0.1)
        t[m + "experts.gate_up_proj"] = r(E, 2 * F, D)
        t[m + "experts.down_proj"] = r(E, D, F)
        for n in ("gate", "up"):
            t[m + f"shared_expert.{n}_proj.weight"] = r(F, D)
        t[m + "shared_expert.down_proj.weight"] = r(D, F)
    for i, k in enumerate(TYPES):
        layer(f"model.language_model.layers.{i}.", k)
    t["model.language_model.embed_tokens.weight"] = r(V, D, sc=0.5)
    t["model.language_model.norm.weight"] = r(D, sc=0.1)
    t["lm_head.weight"] = r(V, D, sc=0.2)
    layer("mtp.layers.0.", "full_attention")
    t["mtp.fc.weight"] = r(D, 2 * D)
    for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        t[f"mtp.{n}.weight"] = r(D, sc=0.1)
    return t


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from safetensors.torch import save_file
    d = tmp_path_factory.mktemp("tiny_moe")
    (d / "config.json").write_text(json.dumps(_cfg()))
    save_file(_tensors(), str(d / "model.safetensors"))
    return d


@pytest.fixture(scope="module")
def fm(ckpt):
    from oops.model.fast_moe import FastMoE
    m = FastMoE.from_pretrained(ckpt, precision="int4", max_len=2048)
    m.build()
    return m


def _prompt(n=200, seed=1):
    return torch.randint(0, V, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_loads_quantized_reference(fm):
    assert all(p.device.type == "cuda" for p in fm.ref.parameters())
    wb = fm.weight_bytes()
    assert wb["experts"] > 0 and wb["router"] > 0


def test_decode_matches_reference(fm):
    ids = _prompt()
    n = 24
    toks = fm.generate(ids, n)
    ref = fm.ref
    st = ref.new_state(1, len(ids) + n + 4, mtp=False)
    with torch.no_grad():
        out = ref(torch.tensor([ids], device="cuda"), st, logits="last")
        rt = [int(out.logits[0, -1].argmax())]
        for _ in range(n - 1):
            out = ref(torch.tensor([[rt[-1]]], device="cuda"), st, logits="last")
            rt.append(int(out.logits[0, -1].argmax()))
    agree = sum(a == b for a, b in zip(toks, rt))
    assert toks[:8] == rt[:8] and agree >= n - 4, (toks, rt)


def test_step_logits_close_to_reference(fm):
    """One decode step: graph logits vs the reference step (same state), relative to the logit scale."""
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


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, "auto"])
def test_spec_matches_plain(fm, k):
    ids = _prompt(300, seed=2)
    n = 40
    plain = fm.generate_spec(ids, n, k=0)
    spec = fm.generate_spec(ids, n, k=k)
    agree = sum(a == b for a, b in zip(plain, spec))
    assert spec[:10] == plain[:10] and agree >= n - 4, (plain, spec)
