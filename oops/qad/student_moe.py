"""35B-A3B QAD student (Qwen3.6-35B-A3B, plan/FINETUNE.md Q1 + Q4): transformers' Qwen3_5MoeForCausalLM with every
int4 tensor of the GPTQ qckpt frozen at its codes; trainable = per-group scale / offset corrections (u, v as in
oops.qad.student) of the dense projections, the shared expert and all 256 routed experts, plus the RMSNorm gains.
Router, shared-expert gate, embedding, GDN conv / A_log / dt_bias stay frozen (bf16); lm_head = the served int8 head
(dequantized, frozen).

Routed experts: one autograd Function per layer (`_ExpertsFn`). Forward dequantizes the layer's 256 experts once
(bf16, ~1.6 GB transient) and runs one GEMM chain per hit expert on its token rows (sorted by expert); nothing large
is saved: backward re-dequantizes and recomputes the activations, then accumulates the per-group (s, b) gradients.

Drop-aware training (Q4): `drop` = (tau_u, G) applies the served union drop of oops.model.ref_ops.served_drop to the
routing weights (fp32, trained denominator; an expert stays for a group of G consecutive positions if some token of
the group gives it a gate >= tau_u; each token's top-1 stays; dropped gates are 0, no renormalisation). The group
phase is drawn per forward (`drop_phase`), so the model sees every alignment of the verify window.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from oops.kernels.quant import QWeight, dequantize, unpack_q
from oops.qad.qkern import deq as _kdeq, gsb as _kgsb
from oops.qad.student import QLinear, _QMM, _ste_half

G = 128
E = 256


# ----------------------------------------------------------------------------- union drop (any group phase)
def drop_union(top: torch.Tensor, idx: torch.Tensor, T: int, tau_u: float, Gs: int = 4, phase: int = 0):
    """top [n, k] fp32 renormalised gates, idx [n, k]; rows are [B, T] flattened. Group of position t in a row:
    (t + phase) // Gs. Same rule as ref_ops.served_drop (phase 0 == served_drop with OOPS_MOE_TAU_U)."""
    n, k = top.shape
    pos = torch.arange(n, device=top.device)
    npr = (T + phase + Gs - 1) // Gs
    gid = (pos // T) * npr + (pos % T + phase) // Gs
    ng = int(n // T) * npr
    Ex = int(idx.max()) + 1
    gm = torch.zeros(ng * Ex, device=top.device)
    flat = (gid[:, None] * Ex + idx).reshape(-1)
    gm.scatter_reduce_(0, flat, top.detach().reshape(-1).float(), reduce="amax")
    keep = gm[flat].view(n, k) >= tau_u
    keep[:, 0] = True
    return torch.where(keep, top, torch.zeros_like(top)), keep


# ----------------------------------------------------------------------------- routed experts
def _deq(codes, s, b, dtype=torch.bfloat16):
    """codes uint8 [..., N, K/2] nibble-packed (logical order), s / b [..., N, K/G] (fp16-valued) -> [..., N, K].
    One fp16 FMA per weight, as the kernels."""
    q = torch.stack([codes & 15, codes >> 4], -1).flatten(-2)
    sh = q.shape
    q = q.view(*sh[:-1], sh[-1] // G, G).half()
    return torch.addcmul(b.half()[..., None], q, s.half()[..., None]).view(sh).to(dtype)


def _gsb(dW, codes, chunk: int = 32):
    """per-group grads of w = q * s + b from dW [E, N, K] (bf16 / fp32): (sum dW * q, sum dW) over each group, fp32."""
    E_, N, K = dW.shape
    gs = torch.empty(E_, N, K // G, device=dW.device)
    gb = torch.empty_like(gs)
    for e in range(0, E_, chunk):
        c = codes[e:e + chunk]
        q = torch.stack([c & 15, c >> 4], -1).flatten(-2).view(-1, N, K // G, G).float()
        d = dW[e:e + chunk].float().view_as(q)
        gs[e:e + chunk] = (d * q).sum(-1)
        gb[e:e + chunk] = d.sum(-1)
    return gs, gb


def _gmm(a, b, offs):
    return torch._grouped_mm(a, b, offs=offs)


class _ExpertsFn(torch.autograd.Function):
    """Routed experts on rows sorted by expert; grouped GEMMs (torch._grouped_mm) over the 256 experts."""

    @staticmethod
    def _route(w, idx):
        k = idx.shape[1]
        flat_w = w.reshape(-1)
        live = (flat_w != 0).nonzero().squeeze(1)
        ex = idx.reshape(-1)[live]
        order = torch.argsort(ex, stable=True)
        sel = live[order]
        cnt = torch.bincount(ex, minlength=E)
        return sel, sel // k, cnt.cumsum(0).to(torch.int32), cnt

    @staticmethod
    def forward(ctx, h, w, idx, cg, cu, cd, sg, bg, su, bu, sd, bd):
        """h [n, d] bf16, w [n, k] gates (bf16, 0 = dropped), idx [n, k]; c* codes [E, N, K/2]; s*, b* [E, N, K/G]."""
        sel, tok, offs, cnt = _ExpertsFn._route(w, idx)
        xs = h[tok]
        pg = _gmm(xs, _kdeq(cg, sg, bg).transpose(-2, -1), offs)
        pu = _gmm(xs, _kdeq(cu, su, bu).transpose(-2, -1), offs)
        a = F.silu(pg) * pu
        del pg, pu
        ys = _gmm(a, _kdeq(cd, sd, bd).transpose(-2, -1), offs)
        wsel = w.reshape(-1)[sel]
        out = torch.zeros_like(h).index_add_(0, tok, (ys * wsel[:, None]).to(h.dtype))
        ctx.save_for_backward(h, w, sel, offs, cnt, cg, cu, cd, sg, bg, su, bu, sd, bd)
        return out

    @staticmethod
    def backward(ctx, gout):
        h, w, sel, offs, cnt, cg, cu, cd, sg, bg, su, bu, sd, bd = ctx.saved_tensors
        k = w.shape[1]
        tok = sel // k
        xs = h[tok]
        wsel = w.reshape(-1)[sel]
        gy = gout[tok]
        Wg = _kdeq(cg, sg, bg)
        Wu = _kdeq(cu, su, bu)
        pg = _gmm(xs, Wg.transpose(-2, -1), offs)
        pu = _gmm(xs, Wu.transpose(-2, -1), offs)
        sig = torch.sigmoid(pg.float())
        sgl = (pg.float() * sig)
        a = (sgl * pu.float()).to(h.dtype)
        Wd = _kdeq(cd, sd, bd)
        ys = _gmm(a, Wd.transpose(-2, -1), offs)
        gw_sel = (gy.float() * ys.float()).sum(-1)
        del ys
        dy = (gy * wsel[:, None]).to(h.dtype)
        dWd = _gmm(dy.t(), a, offs)                                # [E, d, f]
        da = _gmm(dy, Wd, offs).float()                            # [M, f]
        del Wd, dy, a
        dpg = (da * pu.float() * sig * (1 + pg.float() * (1 - sig))).to(h.dtype)
        dpu = (da * sgl).to(h.dtype)
        del da, sig, sgl, pg, pu
        dWg = _gmm(dpg.t(), xs, offs)                              # [E, f, d]
        dWu = _gmm(dpu.t(), xs, offs)
        dxs = _gmm(dpg, Wg, offs) + _gmm(dpu, Wu, offs)
        del Wg, Wu, dpg, dpu
        empty = cnt == 0
        out = []
        for dW, c in ((dWg, cg), (dWu, cu), (dWd, cd)):
            dW[empty] = 0
            out += list(_kgsb(dW, c))
        del dWg, dWu, dWd
        gh = torch.zeros_like(h).index_add_(0, tok, dxs)
        gw = torch.zeros(w.numel(), device=h.device, dtype=torch.float32)
        gw[sel] = gw_sel
        return (gh, gw.view_as(w).to(w.dtype), None, None, None, None, *out)


class QExperts(nn.Module):
    """256 routed experts at frozen int4 codes; trainable (u, v) per group for gate / up / down."""

    def __init__(self, cg, cu, cd, s0b0: dict):
        super().__init__()
        for n, c in (("cg", cg), ("cu", cu), ("cd", cd)):
            self.register_buffer(n, c, persistent=False)
        for n in ("g", "u", "d"):
            s0, b0 = s0b0[n]
            self.register_buffer(f"s0{n}", s0.float(), persistent=False)
            self.register_buffer(f"b0{n}", b0.float(), persistent=False)
            setattr(self, f"u{n}", nn.Parameter(torch.zeros_like(self.get_buffer(f"s0{n}"))))
            setattr(self, f"v{n}", nn.Parameter(torch.zeros_like(self.get_buffer(f"s0{n}"))))

    def sb(self, n):
        s0, b0 = self.get_buffer(f"s0{n}"), self.get_buffer(f"b0{n}")
        return _ste_half(s0 * (1 + getattr(self, f"u{n}"))), _ste_half(b0 + s0 * getattr(self, f"v{n}"))

    def forward(self, h, w, idx):
        sg, bg = self.sb("g")
        su, bu = self.sb("u")
        sd, bd = self.sb("d")
        return _ExpertsFn.apply(h, w, idx, self.cg, self.cu, self.cd, sg, bg, su, bu, sd, bd)

    def trainable(self):
        return {f"{a}{n}": getattr(self, f"{a}{n}") for n in ("g", "u", "d") for a in ("u", "v")}

    @torch.no_grad()
    def export(self, n):
        """-> (codes unpacked [E*N, K] uint8, s fp16 [E*N, K/G], b fp16)."""
        c = self.get_buffer(f"c{n}").cpu()
        q = torch.stack([c & 15, c >> 4], -1).flatten(-2)
        s, b = (t.detach().cpu() for t in self.sb(n))
        return q.reshape(-1, q.shape[-1]), s.reshape(-1, s.shape[-1]).half(), b.reshape(-1, b.shape[-1]).half()


class MoEBlock(nn.Module):
    """Replaces Qwen3_5MoeSparseMoeBlock: frozen router + shared gate, QLinear shared expert, QExperts, optional drop."""

    def __init__(self, router_w, sgate_w, shared: dict, experts: QExperts, k: int = 8):
        super().__init__()
        self.register_buffer("router_w", router_w, persistent=False)
        self.register_buffer("sgate_w", sgate_w, persistent=False)
        self.sh_gate, self.sh_up, self.sh_down = shared["gate"], shared["up"], shared["down"]
        self.experts = experts
        self.k = k
        self.drop = None        # (tau_u, Gs) or None
        self.drop_phase = 0
        self.stats = dict(kept=0, slots=0)

    def forward(self, x):
        B, T, d = x.shape
        h = x.reshape(-1, d)
        logits = F.linear(h, self.router_w)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        top, idx = torch.topk(probs, self.k, dim=-1)
        top = top / top.sum(-1, keepdim=True)
        if self.drop:
            top, keep = drop_union(top, idx, T, self.drop[0], self.drop[1], self.drop_phase)
            self.stats["kept"] += int(keep.sum())
            self.stats["slots"] += keep.numel()
        w = top.to(h.dtype)
        out = self.experts(h, w, idx)
        sh = self.sh_down(F.silu(self.sh_gate(h)) * self.sh_up(h))
        out = out + torch.sigmoid(F.linear(h, self.sgate_w)) * sh
        return out.view(B, T, d)


# ----------------------------------------------------------------------------- build
def _codes(qw: QWeight):
    q = unpack_q(qw)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()


def _patch_gdn_kernel():
    """Use flash-linear-attention's chunked gated delta rule (fwd + bwd) instead of the hub/torch fallback."""
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    def fla_chunk(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kw):
        return chunk_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=initial_state,
                                      output_final_state=output_final_state,
                                      use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens)
    M.torch_chunk_gated_delta_rule = fla_chunk
    for n in dir(M):
        c = getattr(M, n)
        if isinstance(c, type) and n.endswith("GatedDeltaNet"):
            c.chunk_gated_delta_rule = staticmethod(fla_chunk)
    return M


def build_student(hf_path, qckpt_path, device="cuda", n_layers: int | None = None, init: dict | None = None):
    """-> (model, parts dict, param groups {sb, norm}). n_layers: build only the first n decoder layers (tests)."""
    from oops.model.model import HFCheckpoint
    M = _patch_gdn_kernel()
    hf_path = Path(hf_path)
    cfg = M.Qwen3_5MoeTextConfig(**json.loads((hf_path / "config.json").read_text())["text_config"])
    if n_layers:
        cfg.num_hidden_layers = n_layers
        cfg.layer_types = cfg.layer_types[:n_layers]
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False
    with torch.device("meta"):
        model = M.Qwen3_5MoeForCausalLM(cfg)
    ck = HFCheckpoint(hf_path)
    lm = ck.lm_prefix
    W = torch.load(Path(qckpt_path), map_location="cpu", weights_only=False, mmap=True)["weights"]

    def qw(key):
        d = W[key]
        return QWeight(d["fmt"], d["N"], d["K"], d["data"].to(device), scale=d["scale"].to(device) if d["scale"] is not None else None,
                       sz=d["sz"].to(device) if d["sz"] is not None else None, group=d["group"], sym=d["sym"])

    def frozen(t, dtype=torch.bfloat16):
        return nn.Parameter(t.to(device=device, dtype=dtype), requires_grad=False)

    qlin: dict = {}

    def qlinears(key, parent, names):
        w = qw(key)
        assert w.fmt == "int4", key
        q = unpack_q(w)
        s0, b0 = w.sz[..., 0], w.sz[..., 1]
        r, out = 0, []
        for nm in names:
            lin = getattr(parent, nm)
            n = lin.out_features
            ql = QLinear(q[r:r + n], s0[r:r + n], b0[r:r + n], w.group)
            setattr(parent, nm, ql)
            out.append((nm, ql))
            r += n
        assert r == w.N, (key, r, w.N)
        qlin[key] = out

    mtx = model.model
    mtx.embed_tokens.weight = frozen(ck.get(lm + "embed_tokens.weight"))
    mtx.norm.weight = nn.Parameter(ck.get(lm + "norm.weight").to(device).float())
    # served head8: int8 per-channel RTN of lm_head, made at load by the fast path (not stored in the qckpt)
    from oops.kernels.quant import quantize
    hw = ck.get("lm_head.weight")
    model.lm_head.weight = frozen(torch.cat([dequantize(quantize(hw[r:r + 16384].to(device), "int8")).to(torch.bfloat16)
                                             for r in range(0, hw.shape[0], 16384)]))
    del hw
    experts = {}
    for i, layer in enumerate(mtx.layers):
        p = f"{lm}layers.{i}."
        layer.input_layernorm.weight = nn.Parameter(ck.get(p + "input_layernorm.weight").to(device).float())
        layer.post_attention_layernorm.weight = nn.Parameter(ck.get(p + "post_attention_layernorm.weight").to(device).float())
        if cfg.layer_types[i] == "linear_attention":
            la = layer.linear_attn
            qlinears(f"layers.{i}.in", la, ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"])
            qlinears(f"layers.{i}.out", la, ["out_proj"])
            la.conv1d.weight = frozen(ck.get(p + "linear_attn.conv1d.weight"))
            la.A_log = frozen(ck.get(p + "linear_attn.A_log"), torch.float32)
            la.dt_bias = frozen(ck.get(p + "linear_attn.dt_bias"))
            la.norm.weight = nn.Parameter(ck.get(p + "linear_attn.norm.weight").to(device).float())
        else:
            sa = layer.self_attn
            qlinears(f"layers.{i}.in", sa, ["q_proj", "k_proj", "v_proj"])
            qlinears(f"layers.{i}.out", sa, ["o_proj"])
            sa.q_norm.weight = nn.Parameter(ck.get(p + "self_attn.q_norm.weight").to(device).float())
            sa.k_norm.weight = nn.Parameter(ck.get(p + "self_attn.k_norm.weight").to(device).float())
        # MoE: stacks hold experts 0..E-1 and the shared expert as expert E
        f, d = cfg.moe_intermediate_size, cfg.hidden_size
        stk = {}
        for n, key in (("g", "moe_gate"), ("u", "moe_up"), ("d", "moe_down")):
            w = qw(f"layers.{i}.{key}")
            q = unpack_q(w)
            rows = f if n != "d" else d
            assert w.N == (E + 1) * rows
            codes = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
            stk[n] = (codes[:E * rows].view(E, rows, -1).clone(), w.sz[:E * rows, :, 0].reshape(E, rows, -1),
                      w.sz[:E * rows, :, 1].reshape(E, rows, -1),
                      (q[E * rows:], w.sz[E * rows:, :, 0], w.sz[E * rows:, :, 1]))
            del q, codes, w
        shared = {}
        for n, nm, K in (("g", "gate", d), ("u", "up", d), ("d", "down", f)):
            qs, s0, b0 = stk[n][3]
            shared[nm] = QLinear(qs, s0, b0, G)
            qlin[f"layers.{i}.moe_{nm}_shared"] = [(nm, shared[nm])]
        ex = QExperts(stk["g"][0], stk["u"][0], stk["d"][0],
                      {n: (stk[n][1], stk[n][2]) for n in ("g", "u", "d")})
        experts[i] = ex
        blk = MoEBlock(frozen(ck.get(p + "mlp.gate.weight")), frozen(ck.get(p + "mlp.shared_expert_gate.weight")),
                       shared, ex, cfg.num_experts_per_tok)
        layer.mlp = blk
        del stk
        torch.cuda.empty_cache()
    # rotary buffers were created on meta: rebuild on device
    with torch.device(device):
        mtx.rotary_emb = type(mtx.rotary_emb)(config=cfg)
    for n, b in list(model.named_buffers()):
        assert b.device.type != "meta", n
    for n, p_ in model.named_parameters():
        assert p_.device.type != "meta", n
    for p_ in model.parameters():
        p_.requires_grad_(False)
    groups = dict(sb=[], norm=[])
    for v in qlin.values():
        for _, ql in v:
            ql.u.requires_grad_(True)
            ql.v.requires_grad_(True)
            groups["sb"] += [ql.u, ql.v]
    for ex in experts.values():
        for t in ex.trainable().values():
            t.requires_grad_(True)
            groups["sb"].append(t)
    for n, p_ in model.named_parameters():
        if p_.dtype == torch.float32 and ("norm" in n) and not p_.requires_grad:
            p_.requires_grad_(True)
            groups["norm"].append(p_)
    parts = dict(qlin=qlin, experts=experts, cfg=cfg)
    if init:
        load_trainable(model, parts, init)
    return model, parts, groups


def set_drop(model, tau_u: float | None, Gs: int = 4, phase: int = 0):
    for layer in model.model.layers:
        layer.mlp.drop = (tau_u, Gs) if tau_u else None
        layer.mlp.drop_phase = phase


def trainable_state(model, parts) -> dict:
    sd = {}
    for k, v in parts["qlin"].items():
        for name, ql in v:
            sd[f"{k}|{name}|u"] = ql.u.detach().cpu()
            sd[f"{k}|{name}|v"] = ql.v.detach().cpu()
    for i, ex in parts["experts"].items():
        for n, t in ex.trainable().items():
            sd[f"experts.{i}|{n}"] = t.detach().cpu()
    for n, p in model.named_parameters():
        if p.requires_grad and "norm" in n:
            sd[n] = p.detach().cpu()
    return sd


@torch.no_grad()
def load_trainable(model, parts, sd):
    for k, v in parts["qlin"].items():
        for name, ql in v:
            ql.u.copy_(sd[f"{k}|{name}|u"])
            ql.v.copy_(sd[f"{k}|{name}|v"])
    for i, ex in parts["experts"].items():
        for n, t in ex.trainable().items():
            t.copy_(sd[f"experts.{i}|{n}"])
    params = dict(model.named_parameters())
    for n, t in sd.items():
        if "|" not in n:
            params[n].data.copy_(t)


# HF norm param -> OOpS reference param name (FastModel "norms" override keys)
def ref_name(hf: str) -> str | None:
    hf = hf.removeprefix("model.")
    if hf == "norm.weight":
        return "norm.weight"
    p = hf.split(".")
    if p[0] != "layers":
        return None
    m = {"input_layernorm.weight": "norm1.weight", "post_attention_layernorm.weight": "norm2.weight",
         "self_attn.q_norm.weight": "mixer.q_norm.weight", "self_attn.k_norm.weight": "mixer.k_norm.weight",
         "linear_attn.norm.weight": "mixer.norm_w"}
    rest = ".".join(p[2:])
    return f"layers.{p[1]}.{m[rest]}" if rest in m else None


@torch.no_grad()
def export_qckpt(model, parts, src_qckpt, out_path, meta: dict | None = None):
    """FastMoE qckpt: original int4 codes (byte-identical data), new (s, b) for every trained key, trained norms."""
    from oops.model.qckpt import from_codes, from_dict, save_qckpt
    src = torch.load(Path(src_qckpt), map_location="cpu", weights_only=False, mmap=True)
    weights = {}
    for key, ps in parts["qlin"].items():
        if "_shared" in key:
            continue
        q = torch.cat([ql.codes_unpacked().cpu() for _, ql in ps])
        s = torch.cat([ql.export_sb()[0].cpu() for _, ql in ps])
        b = torch.cat([ql.export_sb()[1].cpu() for _, ql in ps])
        weights[key] = from_codes(q, s, b, group=G)
    for i, ex in parts["experts"].items():
        for n, key in (("g", "moe_gate"), ("u", "moe_up"), ("d", "moe_down")):
            q, s, b = ex.export(n)
            nm = {"g": "gate", "u": "up", "d": "down"}[n]
            sh = parts["qlin"][f"layers.{i}.moe_{nm}_shared"][0][1]
            qs, (ss, bs) = sh.codes_unpacked().cpu(), [t.cpu() for t in sh.export_sb()]
            weights[f"layers.{i}.{key}"] = from_codes(torch.cat([q, qs]), torch.cat([s, ss]), torch.cat([b, bs]), group=G)
    for key, w in weights.items():
        assert torch.equal(w.data.cpu(), src["weights"][key]["data"]), f"{key}: int4 codes changed"
        weights[key] = w
    for key, d in src["weights"].items():
        if key not in weights:
            weights[key] = from_dict(d, "cpu")
    norms = {}
    for n, p in model.named_parameters():
        rn = ref_name(n)
        if rn is not None and p.requires_grad:
            norms[rn] = p.detach().float().cpu()
    m = dict(src.get("meta", {}))
    m.update(meta or {})
    m["qad_src"] = str(src_qckpt)
    save_qckpt(out_path, weights, meta=m, norms=norms)
    return out_path
