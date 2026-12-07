"""Layer modules of the reference model. Weights are plain [out, in] Parameters; all math goes through the op
registry (`ops.*`) so kernels can replace any op.

Each module also knows how to load itself from a (larger) parent checkpoint by slicing: `load(get, sel)`, where
`get(name)` returns the parent tensor under this module's HF prefix and `sel` holds the kept indices
(heads / channels). Defaults keep the first n of each group, so a spec identical to the parent loads 1:1.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import ops
from .state import GDNState, KVCache


def _param(*shape, dtype, device):
    return nn.Parameter(torch.empty(*shape, dtype=dtype, device=device), requires_grad=False)


def _set(p: nn.Parameter, src: torch.Tensor, keep_dtype: bool):
    """Copy src into p. keep_dtype: a source stored at higher precision than p (fp32 A_log, ...) stays at it."""
    if keep_dtype and src.is_floating_point() and torch.finfo(src.dtype).bits > torch.finfo(p.dtype).bits:
        p.data = torch.empty(p.shape, dtype=src.dtype, device=p.device)
    assert tuple(src.shape) == tuple(p.shape), (tuple(src.shape), tuple(p.shape))
    p.data.copy_(src)


def _idx(sel: dict, key: str, default: list[int]) -> torch.Tensor:
    return torch.as_tensor(sel.get(key, default), dtype=torch.long)


def _rows(t: torch.Tensor, heads: torch.Tensor, size: int, offset: int = 0, dim: int = 0) -> torch.Tensor:
    """Concatenate blocks [offset + h*size, offset + (h+1)*size) along dim for h in heads."""
    idx = (offset + heads[:, None] * size + torch.arange(size)[None]).reshape(-1)
    return t.index_select(dim, idx)


@dataclass
class Ctx:
    """Per-call context shared by all layers."""
    start: torch.Tensor          # [B'] tokens already in the state for the selected rows
    rows: torch.Tensor | None    # state rows of this call (None = all rows, in order)
    T: int
    rope: dict                   # rotary dim -> (cos, sin) [B', T, R]


class RMSNorm(nn.Module):
    def __init__(self, n, eps, offset, dtype, device):
        super().__init__()
        self.eps, self.offset = eps, offset
        self.weight = _param(n, dtype=dtype, device=device)

    def forward(self, x):
        return ops.rmsnorm(x, self.weight, self.eps, self.offset)

    def load(self, get, sel=None, keep_dtype=False):
        _set(self.weight, get("weight"), keep_dtype)


class SwiGLU(nn.Module):
    """hp: f. HF names: gate_proj, up_proj, down_proj."""

    def __init__(self, d, f, dtype, device):
        super().__init__()
        self.f = f
        self.gate = _param(f, d, dtype=dtype, device=device)
        self.up = _param(f, d, dtype=dtype, device=device)
        self.down = _param(d, f, dtype=dtype, device=device)

    def forward(self, x):
        return ops.swiglu(x, self.gate, self.up, self.down)

    def load(self, get, sel, parent_hp, keep_dtype=False):
        idx = _idx(sel, "ffn", list(range(self.f)))
        _set(self.gate, get("gate_proj.weight").index_select(0, idx), keep_dtype)
        _set(self.up, get("up_proj.weight").index_select(0, idx), keep_dtype)
        _set(self.down, get("down_proj.weight").index_select(1, idx), keep_dtype)


class MoE(nn.Module):
    """Qwen3.5/3.6-MoE sparse FFN (softmax router -> top-k -> renormalise; shared expert with a sigmoid gate).
    hp: E, k, f_e, s, f_s, shared_gate. Stacked layout shared with the decode kernels (oops.kernels.moe_gemv):
    router [E+1, d] (row E = shared_expert_gate), gate / up [E+1, f, d], down [E+1, d, f] (expert E = shared).
    HF names: mlp.gate.weight, mlp.experts.gate_up_proj [E, 2f, d] (gate rows first), mlp.experts.down_proj
    [E, d, f], mlp.shared_expert.{gate,up,down}_proj.weight, mlp.shared_expert_gate.weight."""

    def __init__(self, d, hp, dtype, device):
        super().__init__()
        self.E, self.k, self.f = hp["E"], hp["k"], hp["f_e"]
        self.shared = bool(hp.get("s", 1))
        assert not self.shared or (hp.get("f_s", self.f) == self.f and hp.get("shared_gate", 1)), \
            "stacked layout needs shared f == expert f and a shared gate"
        E, f = self.E, self.f
        self.router = _param(E + 1, d, dtype=dtype, device=device)
        self.gate = _param(E + 1, f, d, dtype=dtype, device=device)
        self.up = _param(E + 1, f, d, dtype=dtype, device=device)
        self.down = _param(E + 1, d, f, dtype=dtype, device=device)

    def forward(self, x):
        return ops.moe(x, self.router, self.gate, self.up, self.down, self.k, self.shared)

    def load(self, get, sel, parent_hp, keep_dtype=False):
        assert parent_hp["E"] == self.E and parent_hp["f_e"] == self.f and not sel, "MoE slicing not supported"
        E, f = self.E, self.f
        r = get("gate.weight")
        sg = get("shared_expert_gate.weight") if self.shared else torch.zeros_like(r[:1])
        _set(self.router, torch.cat([r, sg], 0), keep_dtype)
        gu = get("experts.gate_up_proj")
        self.gate.data[:E].copy_(gu[:, :f])
        self.up.data[:E].copy_(gu[:, f:])
        del gu
        self.down.data[:E].copy_(get("experts.down_proj"))
        if self.shared:
            self.gate.data[E].copy_(get("shared_expert.gate_proj.weight"))
            self.up.data[E].copy_(get("shared_expert.up_proj.weight"))
            self.down.data[E].copy_(get("shared_expert.down_proj.weight"))
        else:
            for t in (self.gate, self.up, self.down):
                t.data[E].zero_()


class GatedAttention(nn.Module):
    """GQA with per-head QK RMSNorm, partial RoPE and an optional sigmoid output gate (Qwen3.5 / Qwen3-Next).
    hp: n_h, n_kv, d_h, qk_norm, gate, partial_rotary. HF q_proj rows are per head [q (d_h) | gate (d_h)]."""

    def __init__(self, d, hp, cfg, dtype, device):
        super().__init__()
        self.n_h, self.n_kv, self.d_h = hp["n_h"], hp.get("n_kv", hp["n_h"]), hp["d_h"]
        self.gate, self.qk_norm = int(hp.get("gate", 0)), int(hp.get("qk_norm", 0))
        self.rotary_dim = int(self.d_h * hp.get("partial_rotary", 1.0))
        self.scale = self.d_h ** -0.5
        mk = lambda *s: _param(*s, dtype=dtype, device=device)  # noqa: E731
        self.q_proj = mk(self.n_h * self.d_h * (1 + self.gate), d)
        self.k_proj = mk(self.n_kv * self.d_h, d)
        self.v_proj = mk(self.n_kv * self.d_h, d)
        self.o_proj = mk(d, self.n_h * self.d_h)
        if self.qk_norm:
            self.q_norm = RMSNorm(self.d_h, cfg.eps, cfg.norm_offset, dtype, device)
            self.k_norm = RMSNorm(self.d_h, cfg.eps, cfg.norm_offset, dtype, device)

    def new_state(self, B, max_len, dtype, device):
        return KVCache.alloc(B, self.n_kv, max_len, self.d_h, dtype, device)

    def forward(self, x, st: KVCache, c: Ctx):
        B, T, _ = x.shape
        D = self.d_h
        qg = ops.linear(x, self.q_proj).view(B, T, self.n_h, D * (1 + self.gate))
        q = qg[..., :D]
        k = ops.linear(x, self.k_proj).view(B, T, self.n_kv, D)
        v = ops.linear(x, self.v_proj).view(B, T, self.n_kv, D)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rotary_dim:
            q, k = ops.rope(q, k, *c.rope[self.rotary_dim])
        rows = slice(None) if c.rows is None else c.rows
        st.write(k, v, c.start, rows)
        kc, vc = (st.k, st.v) if c.rows is None else (st.k[rows], st.v[rows])
        o = (ops.attn_decode if T == 1 else ops.attn_prefill)(q, kc, vc, c.start, self.scale)
        o = o.reshape(B, T, self.n_h * D)
        if self.gate:
            o = o * torch.sigmoid(qg[..., D:].reshape(B, T, self.n_h * D))
        return ops.linear(o, self.o_proj)

    def load(self, get, sel, parent_hp, keep_dtype=False):
        assert int(parent_hp.get("gate", 0)) == self.gate and parent_hp["d_h"] == self.d_h
        n_h_p, n_kv_p = parent_hp["n_h"], parent_hp.get("n_kv", parent_hp["n_h"])
        G_p, G = n_h_p // n_kv_p, self.n_h // self.n_kv
        kv = _idx(sel, "kv_heads", list(range(self.n_kv)))
        qh = _idx(sel, "q_heads", [g * G_p + j for g in kv.tolist() for j in range(G)])
        assert len(kv) == self.n_kv and len(qh) == self.n_h
        D = self.d_h
        _set(self.q_proj, _rows(get("q_proj.weight"), qh, D * (1 + self.gate)), keep_dtype)
        _set(self.k_proj, _rows(get("k_proj.weight"), kv, D), keep_dtype)
        _set(self.v_proj, _rows(get("v_proj.weight"), kv, D), keep_dtype)
        _set(self.o_proj, _rows(get("o_proj.weight"), qh, D, dim=1), keep_dtype)
        if self.qk_norm:
            self.q_norm.load(lambda n: get("q_norm." + n), keep_dtype=keep_dtype)
            self.k_norm.load(lambda n: get("k_norm." + n), keep_dtype=keep_dtype)


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet mixer (Qwen3.5 / Qwen3-Next layout). hp: n_k, n_v, d_k, d_v, K.
    in_proj_qkv rows = [q (n_k*d_k) | k (n_k*d_k) | v (n_v*d_v)], short causal conv over all of them, SiLU;
    decay g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b); output: gated RMSNorm with z, out_proj."""

    def __init__(self, d, hp, cfg, dtype, device):
        super().__init__()
        self.n_k, self.n_v, self.d_k, self.d_v, self.K = hp["n_k"], hp["n_v"], hp["d_k"], hp["d_v"], hp["K"]
        self.eps = cfg.eps
        self.conv_dim = 2 * self.n_k * self.d_k + self.n_v * self.d_v
        mk = lambda *s: _param(*s, dtype=dtype, device=device)  # noqa: E731
        self.in_proj_qkv = mk(self.conv_dim, d)
        self.in_proj_z = mk(self.n_v * self.d_v, d)
        self.in_proj_b = mk(self.n_v, d)
        self.in_proj_a = mk(self.n_v, d)
        self.conv_w = mk(self.conv_dim, self.K)
        self.A_log = mk(self.n_v)
        self.dt_bias = mk(self.n_v)
        self.norm_w = mk(self.d_v)
        self.out_proj = mk(d, self.n_v * self.d_v)
        self.state_dtype = cfg.state_dtype

    def new_state(self, B, max_len, dtype, device):
        return GDNState.alloc(B, self.conv_dim, self.K, self.n_v, self.d_k, self.d_v, dtype, device,
                              self.state_dtype)

    def forward(self, x, st: GDNState, c: Ctx):
        B, T, _ = x.shape
        conv, ssm = (st.conv, st.ssm) if c.rows is None else (st.conv[c.rows], st.ssm[c.rows])
        qkv = ops.linear(x, self.in_proj_qkv)
        z = ops.linear(x, self.in_proj_z).view(B, T, self.n_v, self.d_v)
        beta = torch.sigmoid(ops.linear(x, self.in_proj_b))
        g = -self.A_log.float().exp() * F.softplus(ops.linear(x, self.in_proj_a).float() + self.dt_bias.float())
        qkv = (ops.conv_decode if T == 1 else ops.conv_prefill)(qkv, conv, self.conv_w)
        nk = self.n_k * self.d_k
        q = qkv[..., :nk].reshape(B, T, self.n_k, self.d_k)
        k = qkv[..., nk:2 * nk].reshape(B, T, self.n_k, self.d_k)
        v = qkv[..., 2 * nk:].reshape(B, T, self.n_v, self.d_v)
        o = (ops.gdn_decode if T == 1 else ops.gdn_prefill)(q, k, v, g, beta, ssm)
        if c.rows is not None:
            st.conv[c.rows], st.ssm[c.rows] = conv, ssm
        o = ops.rmsnorm_gated(o, z, self.norm_w, self.eps).reshape(B, T, self.n_v * self.d_v)
        return ops.linear(o, self.out_proj)

    def load(self, get, sel, parent_hp, keep_dtype=False):
        n_k_p, n_v_p = parent_hp["n_k"], parent_hp["n_v"]
        assert parent_hp["d_k"] == self.d_k and parent_hp["d_v"] == self.d_v and parent_hp["K"] == self.K
        r_p, r = n_v_p // n_k_p, self.n_v // self.n_k
        kh = _idx(sel, "k_heads", list(range(self.n_k)))
        vh = _idx(sel, "v_heads", [h * r_p + j for h in kh.tolist() for j in range(r)])
        assert len(kh) == self.n_k and len(vh) == self.n_v
        Dk, Dv = self.d_k, self.d_v

        def qkv_rows(t, dim=0):
            return torch.cat([_rows(t, kh, Dk, 0, dim), _rows(t, kh, Dk, n_k_p * Dk, dim),
                              _rows(t, vh, Dv, 2 * n_k_p * Dk, dim)], dim)

        _set(self.in_proj_qkv, qkv_rows(get("in_proj_qkv.weight")), keep_dtype)
        _set(self.conv_w, qkv_rows(get("conv1d.weight").squeeze(1)), keep_dtype)
        _set(self.in_proj_z, _rows(get("in_proj_z.weight"), vh, Dv), keep_dtype)
        _set(self.in_proj_b, get("in_proj_b.weight").index_select(0, vh), keep_dtype)
        _set(self.in_proj_a, get("in_proj_a.weight").index_select(0, vh), keep_dtype)
        _set(self.A_log, get("A_log").index_select(0, vh), keep_dtype)
        _set(self.dt_bias, get("dt_bias").index_select(0, vh), keep_dtype)
        _set(self.norm_w, get("norm.weight"), keep_dtype)
        _set(self.out_proj, _rows(get("out_proj.weight"), vh, Dv, dim=1), keep_dtype)


MIXERS = {"GatedGQA": GatedAttention, "GQA": GatedAttention, "MHA": GatedAttention, "GatedDeltaNet": GatedDeltaNet}
NOOP = ("NoOp", "Identity", "Skip")
HF_MIXER_PREFIX = {GatedAttention: "self_attn", GatedDeltaNet: "linear_attn"}


class Block(nn.Module):
    """Pre-norm residual block: x += mixer(norm1(x)); x += ffn(norm2(x)). A NoOp mixer/channel drops that branch
    (and its norm)."""

    def __init__(self, d, slot, cfg, dtype, device):
        super().__init__()
        assert slot.residual == "prenorm" and slot.norm == "RMSNorm", (slot.residual, slot.norm)
        self.slot = slot
        m, ch = slot.mixer, slot.channel
        self.mixer = None if m.op in NOOP else MIXERS[m.op](d, m.hp, cfg, dtype, device)
        if ch.op in NOOP:
            self.ffn = None
        elif ch.op == "SwiGLU":
            self.ffn = SwiGLU(d, ch.hp["f"], dtype, device)
        elif ch.op == "MoE":
            self.ffn = MoE(d, ch.hp, dtype, device)
        else:
            raise NotImplementedError(f"channel op {ch.op}")
        if self.mixer is not None:
            self.norm1 = RMSNorm(d, cfg.eps, cfg.norm_offset, dtype, device)
        if self.ffn is not None:
            self.norm2 = RMSNorm(d, cfg.eps, cfg.norm_offset, dtype, device)

    def new_state(self, B, max_len, dtype, device):
        return None if self.mixer is None else self.mixer.new_state(B, max_len, dtype, device)

    def forward(self, x, st, c: Ctx):
        if self.mixer is not None:
            x = x + self.mixer(self.norm1(x), st, c)
        if self.ffn is not None:
            x = x + self.ffn(self.norm2(x))
        return x

    def load(self, get, sel, parent_slot, keep_dtype=False):
        """get(name) -> parent tensor under the HF decoder-layer prefix."""
        if self.mixer is not None:
            if parent_slot.mixer.op in NOOP or MIXERS[parent_slot.mixer.op] is not type(self.mixer):
                raise ValueError(f"cannot slice mixer {self.slot.mixer.op} from parent {parent_slot.mixer.op}")
            pre = HF_MIXER_PREFIX[type(self.mixer)] + "."
            self.mixer.load(lambda n: get(pre + n), sel, parent_slot.mixer.hp, keep_dtype)
            self.norm1.load(lambda n: get("input_layernorm." + n), keep_dtype=keep_dtype)
        if self.ffn is not None:
            self.ffn.load(lambda n: get("mlp." + n), sel, parent_slot.channel.hp, keep_dtype)
            self.norm2.load(lambda n: get("post_attention_layernorm." + n), keep_dtype=keep_dtype)
