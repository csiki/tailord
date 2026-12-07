"""Retrofit ops on a pretrained Qwen3.5 HF model (plan/QUALITY_V3.md §2): a spec-driven, deterministic builder.

spec = {"parent": "models/hf/Qwen3.5-0.8B-Base", "ops": [ {"op": ...}, ... ]}
Ops (applied in order; data-dependent choices are recorded back into the op dict under "chosen", so re-applying a
saved spec on the parent rebuilds the identical architecture without calibration data):
  {"op": "depth_drop", "frac": 0.25}            contiguous block with the smallest angular distance (Gromov et al.)
  {"op": "ffn_prune", "keep": 0.75}             per layer, top intermediate channels by mean |silu(g) * u|
  {"op": "dmodel_prune", "keep": 0.875}         residual channels by mean |x| at every norm input (Minitron), by role
  {"op": "gdn_heads", "keep": 0.5}              GDN key-head groups (and their value heads) by weight norm x activation
  {"op": "vocab_trim", "V": 98304}              top-V ids by data/hwopt/vocab_counts.npy (variant.apply_hf_vocab)
  {"op": "loop", "K": 2, "frac": 0.333}          middle span of the stack run K times; passes >= 2 gated per layer:
                                                  h <- h + g (layer(h) - h), g init 0 (identity at start; UpLoop/Inkling)
  {"op": "moe_fy", "E": 8, "k": 2}              FFN neurons -> E balanced clusters (experts), router = cluster centroids
                                                  of the gate rows, top-k softmax gating (training: dense masked)
Weights: `save(model, spec, dir)` writes retrofit.json + model.safetensors + variant.json (eval loader hook).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def _tm(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def _cfgs(model):
    tm = _tm(model)
    return [c for c in (tm.config, model.config, getattr(model.config, "text_config", None)) if c is not None]


def _set_cfg(model, **kw):
    for c in _cfgs(model):
        for k, v in kw.items():
            if hasattr(c, k):
                setattr(c, k, v)


# ------------------------------------------------------------------ calibration helpers
@torch.no_grad()
def _hidden_states(model, calib):
    out = model(input_ids=calib, output_hidden_states=True, use_cache=False)
    return out.hidden_states                                      # L + 1 tensors [B, T, d]


@torch.no_grad()
def _capture(model, calib, modules: dict, fn):
    """Run calib through the model with forward hooks on `modules` ({key: module}); fn(key, inputs, output) -> tensor
    accumulated (mean over batches)."""
    acc, hs = {}, []
    for k, m in modules.items():
        def hook(mod, inp, out, k=k):
            v = fn(k, inp, out).float()
            acc[k] = acc.get(k, 0) + v
        hs.append(m.register_forward_hook(hook))
    try:
        model(input_ids=calib, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return acc


# ------------------------------------------------------------------ layer list rebuild (drop / loop)
def _rebuild(model, plan: list[tuple[int, nn.Module | None]]):
    """plan: (parent index, gate or None) per new layer; repeated parents get deep copies with tied parameters (own
    cache slot / layer_idx, as oops.model.variant.apply_hf)."""
    from oops.model.variant import _set_idx
    tm = _tm(model)
    old = list(tm.layers)
    types_old = list(_tm(model).config.layer_types)
    types = [types_old[j] for j, _ in plan]
    new, seen = [], set()
    for i, (j, gate) in enumerate(plan):
        blk = old[j]
        if j in seen:
            src = blk
            blk = copy.deepcopy(src)
            for (n, _), (_, p_src) in zip(blk.named_parameters(), src.named_parameters()):
                parent = blk.get_submodule(n.rsplit(".", 1)[0]) if "." in n else blk
                setattr(parent, n.rsplit(".", 1)[-1], p_src)
        seen.add(j)
        _set_idx(blk, i, types)
        new.append(GatedPass(blk, gate) if gate is not None else blk)
    tm.layers = nn.ModuleList(new)
    _set_cfg(model, layer_types=types, num_hidden_layers=len(types))


class GatedPass(nn.Module):
    """A repeated decoder layer in loop pass >= 2: h + g * (layer(h) - h), per-channel gate (init 0 = identity)."""

    def __init__(self, layer, gate: nn.Parameter):
        super().__init__()
        self.layer = layer
        self.gate = gate

    def forward(self, hidden_states, *a, **kw):
        out = self.layer(hidden_states, *a, **kw)
        h = out[0] if isinstance(out, tuple) else out
        y = hidden_states + self.gate.to(h.dtype) * (h - hidden_states)
        return (y,) + tuple(out[1:]) if isinstance(out, tuple) else y

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["layer"], name)


def _base_index(model):
    """Current parent index of every layer (after earlier drops), stored on the model."""
    return getattr(model, "_rf_index", list(range(len(_tm(model).layers))))


# ------------------------------------------------------------------ ops
def op_depth_drop(model, op, calib):
    tm = _tm(model)
    L = len(tm.layers)
    n = max(1, int(round(op["frac"] * L)))
    if "chosen" not in op:
        hs = _hidden_states(model, calib)
        best = None
        for s in range(1, L - n):                                   # never the first layer / the last layer
            a, b = hs[s][:, -1].float(), hs[s + n][:, -1].float()   # last-token states (Gromov)
            ang = torch.arccos(F.cosine_similarity(a, b, dim=-1).clamp(-1, 1)).mean().item() / math.pi
            if best is None or ang < best[0]:
                best = (ang, s)
        op["chosen"] = dict(start=best[1], n=n, angle=best[0])
    s = op["chosen"]["start"]
    keep = [i for i in range(L) if not (s <= i < s + n)]
    _rebuild(model, [(i, None) for i in keep])


def op_loop(model, op, calib=None):
    tm = _tm(model)
    L = len(tm.layers)
    span = max(1, int(round(op["frac"] * L)))
    a = op.get("start", (L - span) // 2)                         # middle span (Inkling-2: middle beats late)
    op["chosen"] = dict(start=a, span=span)
    d = model.config.hidden_size if hasattr(model.config, "hidden_size") else _tm(model).config.hidden_size
    plan = [(i, None) for i in range(a + span)]
    dev = tm.layers[0].input_layernorm.weight.device
    for _ in range(op["K"] - 1):
        for i in range(a, a + span):
            g = nn.Parameter(torch.full((d,), float(op.get("gate_init", 0.0)), device=dev, dtype=torch.float32))
            plan.append((i, g if op.get("gated", True) else None))
    plan += [(i, None) for i in range(a + span, L)]
    _rebuild(model, plan)


def op_ffn_prune(model, op, calib):
    from oops.model.variant import apply_hf_ffn
    tm = _tm(model)
    if "chosen" not in op:
        def fn(k, inp, out):
            x = inp[0]
            mlp = tm.layers[k].mlp
            act = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
            return act.abs().mean((0, 1))
        imp = _capture(model, calib, {i: blk.mlp for i, blk in enumerate(tm.layers)}, fn)
        op["chosen"] = {}
        for i, v in imp.items():
            n = int(round(v.numel() * op["keep"] / 128)) * 128
            op["chosen"][str(i)] = sorted(torch.topk(v, n).indices.tolist())
    for i, blk in enumerate(tm.layers):
        apply_hf_ffn(blk, op["chosen"][str(i)])
        for p in blk.mlp.parameters():
            p.requires_grad_(True)
    _set_cfg(model, intermediate_size=len(op["chosen"]["0"]))


def _slice_linear(lin, rows=None, cols=None):
    w = lin.weight
    if rows is not None:
        w = w[rows]
    if cols is not None:
        w = w[:, cols]
    new = nn.Linear(w.shape[1], w.shape[0], bias=lin.bias is not None, device=w.device, dtype=w.dtype)
    new.weight = nn.Parameter(w.detach().clone())
    if lin.bias is not None:
        new.bias = nn.Parameter((lin.bias[rows] if rows is not None else lin.bias).detach().clone())
    return new


def op_dmodel_prune(model, op, calib):
    tm = _tm(model)
    d = tm.embed_tokens.weight.shape[1]
    if "chosen" not in op:
        hs = _hidden_states(model, calib)
        imp = sum(h.float().abs().mean((0, 1)) for h in hs[:-1])
        n = int(round(d * op["keep"] / 128)) * 128
        op["chosen"] = sorted(torch.topk(imp, n).indices.tolist())
    idx = torch.as_tensor(op["chosen"], device=tm.embed_tokens.weight.device)
    tied = model.lm_head.weight.data_ptr() == tm.embed_tokens.weight.data_ptr()
    emb = nn.Embedding(tm.embed_tokens.weight.shape[0], len(idx), device=idx.device, dtype=tm.embed_tokens.weight.dtype)
    emb.weight = nn.Parameter(tm.embed_tokens.weight[:, idx].detach().clone())
    tm.embed_tokens = emb
    model.lm_head = _slice_linear(model.lm_head, cols=idx) if not tied else model.lm_head
    if tied:
        head = nn.Linear(len(idx), emb.weight.shape[0], bias=False, device=idx.device, dtype=emb.weight.dtype)
        head.weight = emb.weight
        model.lm_head = head

    def norm(m):
        m.weight = nn.Parameter(m.weight[idx].detach().clone())
    norm(tm.norm)
    for blk in tm.layers:
        norm(blk.input_layernorm)
        norm(blk.post_attention_layernorm)
        mix = getattr(blk, "linear_attn", None) or getattr(blk, "self_attn")
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "q_proj", "k_proj", "v_proj"):
            if hasattr(mix, name):
                setattr(mix, name, _slice_linear(getattr(mix, name), cols=idx))
        for name in ("out_proj", "o_proj"):
            if hasattr(mix, name):
                setattr(mix, name, _slice_linear(getattr(mix, name), rows=idx))
        if hasattr(mix, "hidden_size"):
            mix.hidden_size = len(idx)
        mlp = blk.mlp
        if isinstance(mlp, MoEFFN):
            raise ValueError("dmodel_prune must come before moe_fy")
        mlp.gate_proj = _slice_linear(mlp.gate_proj, cols=idx)
        mlp.up_proj = _slice_linear(mlp.up_proj, cols=idx)
        mlp.down_proj = _slice_linear(mlp.down_proj, rows=idx)
        mlp.hidden_size = len(idx)
    _set_cfg(model, hidden_size=len(idx))


def op_gdn_heads(model, op, calib=None):
    tm = _tm(model)
    first = next(b.linear_attn for b in tm.layers if hasattr(b, "linear_attn"))
    nk, nv, dk, dv = first.num_k_heads, first.num_v_heads, first.head_k_dim, first.head_v_dim
    r = nv // nk
    keep_k = max(1, int(round(nk * op["keep"])))
    if "chosen" not in op:
        op["chosen"] = {}
        for i, blk in enumerate(tm.layers):
            la = getattr(blk, "linear_attn", None)
            if la is None:
                continue
            Wo = la.out_proj.weight.float()                       # [d, nv*dv]
            Wv = la.in_proj_qkv.weight.float()[2 * nk * dk:]      # [nv*dv, d]
            vh = torch.stack([Wo[:, j * dv:(j + 1) * dv].norm() * Wv[j * dv:(j + 1) * dv].norm() for j in range(nv)])
            kh = vh.view(nk, r).sum(1)
            op["chosen"][str(i)] = sorted(torch.topk(kh, keep_k).indices.tolist())
    for i, blk in enumerate(tm.layers):
        la = getattr(blk, "linear_attn", None)
        if la is None:
            continue
        ks = op["chosen"][str(i)]
        dev = la.in_proj_qkv.weight.device
        vs = [h * r + t for h in ks for t in range(r)]
        qk_rows = [h * dk + t for h in ks for t in range(dk)]
        v_rows = [j * dv + t for j in vs for t in range(dv)]
        key_dim = nk * dk
        rows = torch.as_tensor(qk_rows + [key_dim + x for x in qk_rows] + [2 * key_dim + x for x in v_rows], device=dev)
        la.in_proj_qkv = _slice_linear(la.in_proj_qkv, rows=rows)
        w = la.conv1d.weight[rows].detach().clone()
        conv = nn.Conv1d(len(rows), len(rows), la.conv1d.kernel_size[0], groups=len(rows), bias=la.conv1d.bias is not None,
                         padding=la.conv1d.padding[0], device=dev, dtype=w.dtype)
        conv.weight = nn.Parameter(w)
        if la.conv1d.bias is not None:
            conv.bias = nn.Parameter(la.conv1d.bias[rows].detach().clone())
        la.conv1d = conv
        vr = torch.as_tensor(v_rows, device=dev)
        vi = torch.as_tensor(vs, device=dev)
        la.in_proj_z = _slice_linear(la.in_proj_z, rows=vr)
        la.in_proj_b = _slice_linear(la.in_proj_b, rows=vi)
        la.in_proj_a = _slice_linear(la.in_proj_a, rows=vi)
        la.A_log = nn.Parameter(la.A_log[vi].detach().clone())
        la.dt_bias = nn.Parameter(la.dt_bias[vi].detach().clone())
        la.out_proj = _slice_linear(la.out_proj, cols=vr)
        la.num_k_heads, la.num_v_heads = len(ks), len(vs)
        la.key_dim, la.value_dim = len(ks) * dk, len(vs) * dv
        la.conv_dim = 2 * la.key_dim + la.value_dim
    _set_cfg(model, linear_num_key_heads=keep_k, linear_num_value_heads=keep_k * r)


def op_vocab_trim(model, op, calib=None):
    import numpy as np
    from oops.model.variant import apply_hf_vocab
    if "chosen" not in op:
        cnt = np.load(ROOT / "data/hwopt/vocab_counts.npy")
        op["chosen"] = sorted(np.argsort(-cnt)[: op["V"]].tolist())
    apply_hf_vocab(model, _tm(model), op["chosen"])


class MoEFFN(nn.Module):
    """FFN split into E experts (neuron groups of the parent FFN), top-k softmax router. Training computes every
    expert and masks (same FLOPs as the dense FFN; fine at retrofit scale); `sparse=True` gathers (eval / timing)."""

    def __init__(self, mlp, groups: list[list[int]], k: int, router_w: torch.Tensor):
        super().__init__()
        E = len(groups)
        g = torch.as_tensor([i for gr in groups for i in gr], device=mlp.gate_proj.weight.device)
        self.E, self.k, self.f = E, k, len(groups[0])
        self.gate_proj = _slice_linear(mlp.gate_proj, rows=g)
        self.up_proj = _slice_linear(mlp.up_proj, rows=g)
        self.down_proj = _slice_linear(mlp.down_proj, cols=g)
        self.router = nn.Linear(router_w.shape[1], E, bias=False, device=router_w.device, dtype=mlp.gate_proj.weight.dtype)
        self.router.weight = nn.Parameter(router_w.to(mlp.gate_proj.weight.dtype).clone())
        self.aux = None

    def forward(self, x):
        logits = self.router(x).float()
        top, idx = logits.topk(self.k, -1)
        w = torch.zeros_like(logits).scatter(-1, idx, F.softmax(top, -1))          # [.., E]
        probs = F.softmax(logits, -1)
        frac = torch.zeros_like(logits).scatter(-1, idx, 1.0).mean(tuple(range(x.dim() - 1)))
        self.aux = self.E * (frac * probs.mean(tuple(range(x.dim() - 1)))).sum() / self.k   # switch-style, 1 = balanced
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)                             # [.., E * f]
        h = h.view(*h.shape[:-1], self.E, self.f) * w.to(h.dtype).unsqueeze(-1)
        return self.down_proj(h.reshape(*h.shape[:-2], self.E * self.f))


def op_moe_fy(model, op, calib=None):
    tm = _tm(model)
    E, k = op["E"], op["k"]
    if "chosen" not in op:
        op["chosen"] = {}
        for i, blk in enumerate(tm.layers):
            W = torch.cat([blk.mlp.gate_proj.weight, blk.mlp.up_proj.weight], 1).float()
            W = F.normalize(W, dim=1)
            op["chosen"][str(i)] = _balanced_kmeans(W, E)
    for i, blk in enumerate(tm.layers):
        groups = op["chosen"][str(i)]
        G = blk.mlp.gate_proj.weight.float()
        cent = torch.stack([F.normalize(G[gr].mean(0), dim=0) for gr in groups]) * G.norm(dim=1).mean()
        blk.mlp = MoEFFN(blk.mlp, groups, k, cent)


def _balanced_kmeans(W, E, iters=20, seed=0):
    """Equal-size clusters of the rows of W (cosine): k-means centroids, then greedy balanced assignment."""
    n = W.shape[0]
    size = n // E
    gen = torch.Generator(device="cpu").manual_seed(seed)
    C = W[torch.randperm(n, generator=gen)[:E].to(W.device)].clone()
    for _ in range(iters):
        sim = W @ C.T
        a = sim.argmax(1)
        for e in range(E):
            m = a == e
            if m.any():
                C[e] = F.normalize(W[m].mean(0), dim=0)
    sim = (W @ C.T).cpu()
    order = torch.argsort(sim.max(1).values, descending=True)
    groups = [[] for _ in range(E)]
    for r in order.tolist():
        for e in torch.argsort(sim[r], descending=True).tolist():
            if len(groups[e]) < size:
                groups[e].append(r)
                break
    return [sorted(g) for g in groups]


OPS = dict(depth_drop=op_depth_drop, loop=op_loop, ffn_prune=op_ffn_prune, dmodel_prune=op_dmodel_prune,
           gdn_heads=op_gdn_heads, vocab_trim=op_vocab_trim, moe_fy=op_moe_fy)
ORDER = ("vocab_trim", "depth_drop", "gdn_heads", "dmodel_prune", "ffn_prune", "moe_fy", "loop")


def apply(model, spec: dict, calib: torch.Tensor | None = None):
    """Apply spec["ops"] in canonical order; fills op["chosen"] (needs calib ids [B, T] the first time)."""
    ops = sorted(spec["ops"], key=lambda o: ORDER.index(o["op"]))
    for op in ops:
        if "chosen" not in op and op["op"] in ("depth_drop", "ffn_prune", "dmodel_prune") and calib is None:
            raise ValueError(f"{op['op']} needs calibration ids the first time")
        OPS[op["op"]](model, op, calib)
    spec["ops"] = ops
    return model


def aux_loss(model):
    """Mean load-balance loss over the MoE FFNs used in the last forward (1.0 = perfectly balanced)."""
    a = [m.aux for m in model.modules() if isinstance(m, MoEFFN) and m.aux is not None]
    return sum(a) / len(a) if a else 0.0


def save(model, spec: dict, out: Path, tag: str = "model"):
    from safetensors.torch import save_file
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    seen, uniq = {}, {}
    for k, v in sd.items():                                         # tied / shared tensors once
        key = (v.data_ptr(), tuple(v.shape))
        if key not in seen:
            seen[key] = k
            uniq[k] = v
    save_file(uniq, str(out / f"{tag}.safetensors"))
    (out / "retrofit.json").write_text(json.dumps(spec))
    parent = Path(spec["parent"]) if Path(spec["parent"]).is_absolute() else ROOT / spec["parent"]
    (out / "variant.json").write_text(json.dumps(dict(base=str(parent), layers=[], retrofit="retrofit.json",
                                                      weights=f"{tag}.safetensors")))
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        src = parent / f
        if src.exists() and not (out / f).exists():
            (out / f).symlink_to(src)


def load_into(model, vdir: Path, weights: str | None = None):
    """Rebuild a saved retrofit on a freshly loaded parent and load its weights (eval loader hook)."""
    from safetensors.torch import load_file
    vdir = Path(vdir)
    spec = json.loads((vdir / "retrofit.json").read_text())
    apply(model, spec)
    sd = load_file(str(vdir / (weights or json.loads((vdir / "variant.json").read_text())["weights"])))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # tied / repeated-layer parameters were saved once: a missing key is fine iff it shares storage with a loaded one
    cur = model.state_dict()
    loaded = {cur[k].data_ptr() for k in sd if k in cur}
    real_missing = [m for m in missing if cur[m].data_ptr() not in loaded]
    if real_missing or unexpected:
        raise RuntimeError(f"retrofit load: missing {real_missing[:5]} unexpected {list(unexpected)[:5]}")
    return model
