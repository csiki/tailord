"""QAD student: HF Qwen3.5 with every decoder linear frozen at its GPTQ int4 codes; trainable = per-group scale and
offset corrections (+ RMSNorm gains, optionally the GDN A_log / dt_bias / conv weights). Exports back to the exact
qckpt format the fast path loads (oops.model.qckpt: same int4 codes, same g128 packing; new fp16 (s, b); "norms").

Per group (n, g):  w = q * s + b   with  s = s0 * (1 + u),  b = b0 + s0 * v      (u, v trainable, init 0)
s, b are rounded to fp16 in the forward (straight-through), so the trained model is what the kernels compute.

Fast-path keys -> HF modules (row-concatenations; rows are independent, groups run along K):
  layers.i.in  = GDN [in_proj_qkv | in_proj_z | in_proj_b | in_proj_a]  or  attn [q_proj | k_proj | v_proj]
  layers.i.out = out_proj / o_proj;  layers.i.{gate,up,down} = mlp.{gate,up,down}_proj
lm_head: int8 RTN of the tied embedding (the fast-path preset), frozen; MTP head: untouched (preset RTN).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from oops.kernels.quant import QWeight, quantize, unpack_q, dequantize

GDN_IN = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
ATT_IN = ("q_proj", "k_proj", "v_proj")


def _ste_half(t: torch.Tensor) -> torch.Tensor:
    return t + (t.half().float() - t).detach()


class _QMM(torch.autograd.Function):
    """y = x @ W^T with W = dequant(codes, s, b) recomputed in backward (never stored)."""

    @staticmethod
    def forward(ctx, x, codes, s, b, G):
        W = _QMM.weight(codes, s, b, G, x.dtype)
        ctx.save_for_backward(x, codes, s, b)
        ctx.G = G
        return F.linear(x, W)

    @staticmethod
    def weight(codes, s, b, G, dtype):
        N = codes.shape[0]
        q = torch.stack([codes & 15, codes >> 4], -1).view(N, -1, G)  # nibble-packed [N, K/2] -> [N, K/G, G]
        return (q.float() * s[..., None] + b[..., None]).view(N, -1).to(dtype)

    @staticmethod
    def backward(ctx, gy):
        x, codes, s, b = ctx.saved_tensors
        G = ctx.G
        N = codes.shape[0]
        W = _QMM.weight(codes, s, b, G, x.dtype)
        gx = gy @ W if ctx.needs_input_grad[0] else None
        del W
        gs = gb = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            K = x.shape[-1]
            dW = (gy.reshape(-1, N).t() @ x.reshape(-1, K)).float().view(N, K // G, G)  # bf16 GEMM, fp32 out
            q = torch.stack([codes & 15, codes >> 4], -1).view(N, -1, G)
            gs = (dW * q).sum(-1)
            gb = dW.sum(-1)
        return gx, None, gs, gb, None


class QLinear(nn.Module):
    def __init__(self, q: torch.Tensor, s0: torch.Tensor, b0: torch.Tensor, group: int = 128):
        """q uint8 [N, K] codes in [0, 15] (logical order); s0, b0 fp16 [N, K/G]."""
        super().__init__()
        self.N, self.K, self.G = q.shape[0], q.shape[1], group
        self.register_buffer("codes", (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), persistent=False)
        self.register_buffer("s0", s0.float().contiguous(), persistent=False)
        self.register_buffer("b0", b0.float().contiguous(), persistent=False)
        self.u = nn.Parameter(torch.zeros_like(self.s0))
        self.v = nn.Parameter(torch.zeros_like(self.s0))

    def sb(self):
        s = _ste_half(self.s0 * (1 + self.u))
        b = _ste_half(self.b0 + self.s0 * self.v)
        return s, b

    def forward(self, x):
        s, b = self.sb()
        return _QMM.apply(x, self.codes, s, b, self.G)

    @torch.no_grad()
    def export_sb(self):
        s, b = self.sb()
        return s.half(), b.half()

    @torch.no_grad()
    def codes_unpacked(self):
        return torch.stack([self.codes & 15, self.codes >> 4], -1).view(self.N, self.K)


def _hf_rows(layer, kind):
    """(fast key suffix, [HF module names]) for one decoder layer."""
    if kind == "gdn":
        return [("in", [f"linear_attn.{n}" for n in GDN_IN]), ("out", ["linear_attn.out_proj"]),
                ("gate", ["mlp.gate_proj"]), ("up", ["mlp.up_proj"]), ("down", ["mlp.down_proj"])]
    return [("in", [f"self_attn.{n}" for n in ATT_IN]), ("out", ["self_attn.o_proj"]),
            ("gate", ["mlp.gate_proj"]), ("up", ["mlp.up_proj"]), ("down", ["mlp.down_proj"])]


def _get(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p)
    return mod


def _set(mod, path, new):
    *pre, last = path.split(".")
    for p in pre:
        mod = getattr(mod, p)
    setattr(mod, last, new)


# HF param -> OOpS reference param (FastModel "norms" override keys)
def ref_name(hf: str) -> str | None:
    hf = hf.removeprefix("model.")
    if hf == "norm.weight":
        return "norm.weight"
    p = hf.split(".")
    if p[0] != "layers":
        return None
    i, rest = p[1], ".".join(p[2:])
    m = {"input_layernorm.weight": "norm1.weight", "post_attention_layernorm.weight": "norm2.weight",
         "self_attn.q_norm.weight": "mixer.q_norm.weight", "self_attn.k_norm.weight": "mixer.k_norm.weight",
         "linear_attn.norm.weight": "mixer.norm_w", "linear_attn.A_log": "mixer.A_log",
         "linear_attn.dt_bias": "mixer.dt_bias", "linear_attn.conv1d.weight": "mixer.conv_w"}
    return f"layers.{i}.{m[rest]}" if rest in m else None


def build_student(hf_path, qckpt_path, device="cuda", train_small: bool = False, init: dict | None = None):
    """-> (model, qlinears {fast_key: [(hf_path, QLinear)]}, trainable param groups dict)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(hf_path, dtype=torch.bfloat16, device_map="cpu")
    obj = torch.load(Path(qckpt_path), map_location="cpu", weights_only=False)
    W = obj["weights"]
    cfg = model.config
    lt = cfg.layer_types
    qlin: dict = {}
    for i, layer in enumerate(model.model.layers):
        kind = "gdn" if lt[i] == "linear_attention" else "attn"
        for suf, mods in _hf_rows(layer, kind):
            key = f"layers.{i}.{suf}"
            d = W[key]
            if d["fmt"] == "int8":  # mixed precision: int8 per-channel tensors stay frozen at their dequantized value
                qw = QWeight("int8", d["N"], d["K"], d["data"].to(device), scale=d["scale"].to(device))
                w8 = dequantize(qw).to(torch.bfloat16).cpu()
                r = 0
                for name in mods:
                    lin = _get(layer, name)
                    n = lin.weight.shape[0]
                    lin.weight.data.copy_(w8[r:r + n])
                    r += n
                assert r == qw.N
                del qw, w8
                continue
            qw = QWeight(d["fmt"], d["N"], d["K"], d["data"].to(device), sz=d["sz"].to(device), group=d["group"], sym=d["sym"])
            assert qw.fmt == "int4"
            q = unpack_q(qw)
            s0, b0 = qw.sz[..., 0], qw.sz[..., 1]
            r = 0
            qlin[key] = []
            for name in mods:
                lin = _get(layer, name)
                n = lin.weight.shape[0]
                assert lin.weight.shape[1] == qw.K
                ql = QLinear(q[r:r + n], s0[r:r + n], b0[r:r + n], qw.group)
                _set(layer, name, ql)
                qlin[key].append((name, ql))
                r += n
            assert r == qw.N, (key, r, qw.N)
            del qw, q
    # tied embedding stays bf16 for the input gather; the head is the fast path's int8 RTN of it (untied, frozen)
    emb = model.model.embed_tokens.weight.data
    head = torch.cat([dequantize(quantize(emb[r:r + 16384].to(device), "int8")).to(torch.bfloat16).cpu()
                      for r in range(0, emb.shape[0], 16384)])
    model.lm_head = nn.Linear(emb.shape[1], emb.shape[0], bias=False, dtype=torch.bfloat16)
    model.lm_head.weight = nn.Parameter(head, requires_grad=False)
    model.config.tie_word_embeddings = False
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    groups = dict(sb=[], norm=[], small=[])
    for ql in (ql for v in qlin.values() for _, ql in v):
        ql.u.requires_grad_(True)
        ql.v.requires_grad_(True)
        groups["sb"] += [ql.u, ql.v]
    for n, p in model.named_parameters():
        rn = ref_name(n)
        if rn is None:
            continue
        if any(t in rn for t in ("A_log", "dt_bias", "conv_w")):
            if train_small:
                p.data = p.data.float()
                p.requires_grad_(True)
                groups["small"].append(p)
        else:
            p.data = p.data.float()  # fp32 master for the gains
            p.requires_grad_(True)
            groups["norm"].append(p)
    if init:
        load_trainable(model, qlin, init)
    return model, qlin, groups


def trainable_state(model, qlin) -> dict:
    sd = {f"{k}|{name}|u": ql.u.detach().cpu() for k, v in qlin.items() for name, ql in v}
    sd.update({f"{k}|{name}|v": ql.v.detach().cpu() for k, v in qlin.items() for name, ql in v})
    sd.update({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad and ref_name(n)})
    return sd


@torch.no_grad()
def load_trainable(model, qlin, sd):
    for k, v in qlin.items():
        for name, ql in v:
            ql.u.copy_(sd[f"{k}|{name}|u"])
            ql.v.copy_(sd[f"{k}|{name}|v"])
    params = dict(model.named_parameters())
    for n, t in sd.items():
        if "|" not in n:
            params[n].data = t.to(params[n].device, params[n].dtype if params[n].requires_grad else t.dtype)


@torch.no_grad()
def export_qckpt(model, qlin, src_qckpt, out_path, meta: dict | None = None):
    """Write a FastModel qckpt: original codes (re-packed in the kernel format = byte-identical data), new (s, b),
    and every trained norm / small param under its OOpS reference name."""
    from oops.model.qckpt import from_codes, save_qckpt, load_qckpt

    src = torch.load(Path(src_qckpt), map_location="cpu", weights_only=False)
    weights = {}
    for key, parts in qlin.items():
        q = torch.cat([ql.codes_unpacked() for _, ql in parts])
        s = torch.cat([ql.export_sb()[0] for _, ql in parts])
        b = torch.cat([ql.export_sb()[1] for _, ql in parts])
        qw = from_codes(q, s, b, group=parts[0][1].G)
        assert torch.equal(qw.data.cpu(), src["weights"][key]["data"]), f"{key}: int4 codes changed"
        weights[key] = qw
    for key, d in src["weights"].items():  # keys not trained (none for head8; kept generic)
        if key not in weights:
            from oops.model.qckpt import from_dict
            weights[key] = from_dict(d, "cpu")
    norms = {}
    for n, p in model.named_parameters():
        rn = ref_name(n)
        if rn is not None and p.requires_grad:
            t = p.detach().float().cpu()
            if rn.endswith("conv_w"):
                t = t.squeeze(1)
            norms[rn] = t
    m = dict(src.get("meta", {}))
    m.update(meta or {})
    m["qad_src"] = str(src_qckpt)
    save_qckpt(out_path, weights, meta=m, norms=norms)
    return out_path
