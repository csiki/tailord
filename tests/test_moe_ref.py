"""oops.model MoE reference op (Qwen3.5/3.6-MoE) vs the transformers Qwen3_5MoeSparseMoeBlock, random weights, and
the QTensor (quantized, dequantize-on-use) path vs dense dequantized weights."""
import torch

from oops.model.layers import MoE


def _hf_block(E, f, d, k):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
    cfg = Qwen3_5MoeTextConfig(hidden_size=d, num_experts=E, moe_intermediate_size=f,
                               shared_expert_intermediate_size=f, num_experts_per_tok=k, hidden_act="silu")
    cfg._experts_implementation = "eager"
    return Qwen3_5MoeSparseMoeBlock(cfg)


def _pair(E=16, f=32, d=64, k=4, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    hf = _hf_block(E, f, d, k)
    for p in hf.parameters():
        p.data.normal_(0, 0.2)
    hf = hf.to(dtype)
    sd = {"gate.weight": hf.gate.weight.data, "shared_expert_gate.weight": hf.shared_expert_gate.weight.data,
          "experts.gate_up_proj": hf.experts.gate_up_proj.data, "experts.down_proj": hf.experts.down_proj.data,
          "shared_expert.gate_proj.weight": hf.shared_expert.gate_proj.weight.data,
          "shared_expert.up_proj.weight": hf.shared_expert.up_proj.weight.data,
          "shared_expert.down_proj.weight": hf.shared_expert.down_proj.weight.data}
    hp = dict(E=E, k=k, f_e=f, s=1, f_s=f, shared_gate=1)
    ours = MoE(d, hp, dtype, "cpu")
    ours.load(lambda n: sd[n], {}, hp)
    return hf, ours


def test_moe_matches_hf_fp32():
    hf, ours = _pair()
    x = torch.randn(2, 7, 64)
    with torch.no_grad():
        torch.testing.assert_close(ours(x), hf(x), rtol=1e-5, atol=1e-5)


def test_moe_matches_hf_bf16_exact():
    hf, ours = _pair(dtype=torch.bfloat16, seed=1)
    x = torch.randn(1, 9, 64).bfloat16()
    with torch.no_grad():
        a, b = ours(x), hf(x)
    assert torch.equal(a, b), float((a.float() - b.float()).abs().max())


def test_moe_qtensor_equals_dense():
    from oops.kernels.quant import quantize
    from oops.model.qtensor import QTensor
    _, ours = _pair(E=8, f=128, d=256, k=2)
    x = torch.randn(1, 5, 256)
    dense = MoE(256, dict(E=8, k=2, f_e=128), torch.float32, "cpu")
    q = {}
    for n in ("gate", "up", "down"):
        w = getattr(ours, n).data
        qw = quantize(w.reshape(-1, w.shape[-1]), "int4", group=128)
        q[n] = QTensor(qw, tuple(w.shape), torch.float32)
        getattr(dense, n).data.copy_(q[n].dense())
    dense.router.data.copy_(ours.router.data)
    from oops.model.registry import ops
    with torch.no_grad():
        y_q = ops.moe(x, ours.router.data, q["gate"], q["up"], q["down"], 2, True)
        torch.testing.assert_close(y_q, dense(x), rtol=1e-6, atol=1e-6)
