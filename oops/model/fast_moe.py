"""OOpS fast decode path for Qwen3.5/3.6-MoE (e.g. Qwen3.6-35B-A3B) on the 24 GB RTX 3090 Ti, batch 1.

    from oops.model.fast_moe import FastMoE
    fm = FastMoE.from_pretrained("models/hf/Qwen3.6-35B-A3B", qckpt=".../qweights.pt", max_len=32768)
    toks = fm.generate_spec(prompt_ids, 256, k=3)      # MTP-k speculation (greedy-exact), see FastModel

Same step machinery as oops.model.fast.FastModel (CUDA graph per step / per MTP-k width, GDN replay rollback,
ranked draft head, n-gram override, adaptive k); what differs:

* **No dense reference on the GPU.** The bf16 model is ~67 GB. The reference runner (`self.ref`, oops.model.OopsModel)
  holds the *quantized* weights as `QTensor` views of the kernel QWeights (dequantized per matrix on use), so prefill,
  scoring and the "reference at the same quantization" still run, from ~19 GB. Loading streams the HF checkpoint one
  block at a time; keys present in the prequantized checkpoint (`qckpt`, e.g. GPTQ) are never read from the HF files.
* **MoE FFN = the `moe_gemv` graph path** (oops.kernels.moe_gemv; exact HF routing rule, unlike the pre-gated fused
  kernel): out_proj GEMV -> add_rmsnorm (residual + post-attention norm -> x') -> router GEMV over [E+1, d] fp16
  (row E = shared_expert_gate) -> top-k + union of the T verify rows (+ sigmoid shared gate) -> grouped gate/up
  (SwiGLU) -> grouped down (x gate) -> combine (+ residual). For a T-row verify the experts stream once for the
  union of the rows' top-k sets.
* `moe_path="v2"` (or env OOPS_MOE_PATH=v2): oops.kernels.moe_v2 — router + top-k + shared gate/up in one launch,
  routed gate/up, down + combine in one launch (4 launches instead of 6; same routing, bit-identical logits and h,
  output within fp16 rounding). Default stays "graph".
* Opt-in `moe_cfg={"mma": 5}` / env OOPS_MOE_MMA=5: graph path with the tensor-core expert GEMVs of
  oops.kernels.moe_mma for verify widths T >= 5 (no next-pow2 cost cliff; same routing, h within fp16 rounding).
* Prefill is chunked (default 4096 tokens) so attention masks and MoE temporaries stay bounded at 128k.

Checkpoint keys (oops.model.qckpt): layers.<i>.{in,out} as FastModel, layers.<i>.{moe_gate,moe_up} [(E+1)*f, d],
layers.<i>.moe_down [(E+1)*d, f] (expert E = shared expert), lm_head, mtp.fc, mtp.{in,out,moe_gate,moe_up,moe_down}.
The router stays fp16 (from the bf16 checkpoint), as do norms, conv, A_log (fp32), dt_bias, the embedding.
* Opt-in **shared expert at int8** (`moe_shared="int8"` / env OOPS_MOE_SHARED=int8, or qckpt keys
  layers.<i>.moe_{gate,up,down}_sh): the shared expert gets its own int8 QWeights (slot 0 of the grouped kernels reads
  them: moe_gemv / moe_v2 route / moe_mma `shared=`), the stacks hold experts 0 .. E-1 only (a qckpt stack with E+1
  experts is trimmed). Routed slots are bit-identical to the stacked form; no extra graph nodes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import triton

from oops.ir.hf import from_hf_config
from oops.kernels import step as K
from oops.kernels.moe_gemv import combine_kernel, moe_gemv, topk_union_kernel
from oops.kernels.moe_mma import combine_rows, moe_mma
from oops.kernels.moe_v2 import MoEV2Buffers, moe_layer, moe_route, moe_v2_down
from oops.kernels.norm_rope import add_rmsnorm
from oops.kernels.quant import QWeight, quantize

from . import registry as R
from .fast import K_MAX, PRESETS, RING_SLOTS, T_MAX, FastModel, StepOp, _Layer, _kv_state, _prefill_mode
from .layers import MoE, GatedAttention, GatedDeltaNet
from .ref_ops import served_k
from .model import HFCheckpoint, ModelConfig, OopsModel
from .qckpt import load_qckpt
from .qtensor import QTensor, _row_view
from .state import GDNState, KVCache, ModelState


@R.register("attn_prefill", impl="memeff")
def attn_prefill_memeff(q, k_cache, v_cache, start, scale, qblock: int = 256):
    """Chunked-prefill attention (queries at start .. start+T-1 against the cache) without materializing more than
    a [qblock, L] additive mask: memory-efficient SDPA backend, query sub-blocks. Same math as ref_ops._attention."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    B, T, H, D = q.shape
    KVH = k_cache.shape[1]
    G = H // KVH
    s0 = int(start[0])
    assert bool((start == s0).all()), "aligned rows only"
    L = s0 + T
    # GQA as (batch * kv head) x G query heads against stride-0 expanded K/V (the efficient kernel needs equal heads)
    k = k_cache[:, :, :L].reshape(B * KVH, 1, L, D).expand(B * KVH, G, L, D)
    v = v_cache[:, :, :L].reshape(B * KVH, 1, L, D).expand(B * KVH, G, L, D)
    qh = q.transpose(1, 2).reshape(B * KVH, G, T, D)
    out = torch.empty_like(qh)
    Lp = (L + 15) // 16 * 16  # aligned mask rows
    kpos = torch.arange(L, device=q.device)
    for a in range(0, T, qblock):
        b = min(T, a + qblock)
        qpos = s0 + torch.arange(a, b, device=q.device)
        m = torch.zeros(b - a, Lp, dtype=q.dtype, device=q.device)[:, :L]
        m.masked_fill_(kpos[None] > qpos[:, None], float("-inf"))
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out[:, :, a:b] = F.scaled_dot_product_attention(qh[:, :, a:b], k, v, attn_mask=m[None, None], scale=scale)
    out = out.reshape(B, H, T, D)
    return out.transpose(1, 2)


@R.register("attn_decode", impl="memeff")
def attn_decode_memeff(q, k_cache, v_cache, start, scale):
    """T = 1 decode of B rows at different lengths without expanding K/V to all query heads (the reference falls
    back to a masked math SDPA that materializes [B, H, L, D] K and V: 5 GB at B = 64, 8k). Aligned rows use the
    reference path unchanged."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from .ref_ops import _attention
    B, T, H, D = q.shape
    if T != 1 or bool((start == start[0]).all()):
        return _attention(q, k_cache, v_cache, start, scale)
    KVH = k_cache.shape[1]
    G = H // KVH
    L = int(start.max()) + 1
    k = k_cache[:, :, :L].reshape(B * KVH, 1, L, D).expand(B * KVH, G, L, D)
    v = v_cache[:, :, :L].reshape(B * KVH, 1, L, D).expand(B * KVH, G, L, D)
    qh = q.transpose(1, 2).reshape(B * KVH, G, 1, D)
    Lp = (L + 15) // 16 * 16
    m = torch.zeros(B, Lp, dtype=q.dtype, device=q.device)[:, :L]
    m.masked_fill_(torch.arange(L, device=q.device)[None] > start[:, None], float("-inf"))
    m = m[:, None, None, None].expand(B, KVH, 1, 1, L).reshape(B * KVH, 1, 1, L)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        o = F.scaled_dot_product_attention(qh, k, v, attn_mask=m, scale=scale)
    return o.reshape(B, H, 1, D).transpose(1, 2)


def _prefill_ops(fast: bool):
    """Context-manager factory for the prefill op impls: reference ("memeff" attention) or oops.model.prefill_fast."""
    if fast:
        from .prefill_fast import fast_ops
        return fast_ops
    return lambda: R.use(attn_prefill="memeff")


def _swap(mod: torch.nn.Module, name: str, value):
    """Replace parameter `name` of `mod` by a tensor (kept as a Parameter) or a QTensor (plain attribute)."""
    mod._parameters.pop(name, None)
    if isinstance(value, torch.Tensor):
        mod.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    else:
        object.__setattr__(mod, name, value)


# glue-kernel knobs for in-situ A/B (scripts/queues/glue_ab_1106.sh): combine_rows tiling, top-k warps (T >= 3 path)
# combine_rows (64, 64, 1 warp): one [S, 64] load per CTA, 4x the CTAs; in situ k3 206 -> 102 us / cycle (11-06)
_COMBINE_KW = json.loads(os.environ.get("OOPS_COMBINE_KW", '{"block": 64, "spb": 64, "num_warps": 1}'))
_COMBINE_PLAIN_ROWS = os.environ.get("OOPS_COMBINE_PLAIN", "rows") == "rows"  # T < 3 path too ("kernel": old)
_TOPK_NW = int(os.environ.get("OOPS_TOPK_NW", 4))
_TOPK_NW1 = int(os.environ.get("OOPS_TOPK_NW1", 1))  # T = 1 (one row): 1 warp, no cross-warp reductions
DEFAULT_MMA = '{"up": {"V": 8}, "T": 3}'


class FastMoE(FastModel):
    def __init__(self, ref: OopsModel, hf_path, precision: str = "int4", max_len: int = 4096, group: int = 128,
                 sym: bool = False, mtp: bool = True, qckpt=None, draft_rank=None, draft_top: int = 16384,
                 draft_ctx: int = 8192, prefill_chunk: int = 4096, device="cuda", moe_cfg: dict | None = None,
                 draft_vocab: int | None = None, moe_fmt: str | None = None, mtp_moe_fmt: str | None = None,
                 moe_path: str | None = None, head: str | None = None, prefill: str | None = None,
                 prefill_chunk_fast: int | None = None, moe_shared: str | None = None, kv: str | None = None):
        if precision not in PRESETS:
            raise ValueError(precision)
        # shared expert format: None = stacked as expert E in the expert format; "int8" = its own int8 QWeights
        self.moe_shared = moe_shared or os.environ.get("OOPS_MOE_SHARED") or None
        if self.moe_shared not in (None, "int8"):
            raise ValueError(f"moe_shared {self.moe_shared!r} (None | int8)")
        self.kv_fmt = self._kv_mode(kv)
        # "graph" (default): moe_gemv 6-launch path. "v2" / "v2l2" / "v2l1": oops.kernels.moe_v2 (bit-identical results;
        # 4 / 3 / 2 launches incl. the norm).
        self.moe_path = moe_path or os.environ.get("OOPS_MOE_PATH", "graph")
        if self.moe_path not in ("graph", "v2", "v2l2", "v2l1"):
            raise ValueError(f"moe_path {self.moe_path!r}")
        self.hf_path = Path(hf_path)
        self.qck = load_qckpt(qckpt, device) if qckpt else {}
        self.qckpt_path = qckpt
        self.ref, self.precision, self.max_len = ref, precision, max_len
        self.fmt = PRESETS[precision]
        self.group, self.sym = group, sym
        self.cfg = ref.cfg
        self.dev = torch.device(device)
        self.has_mtp = mtp and ref.mtp_head is not None
        self.draft_vocab = min(draft_vocab or ref.spec.vocab, ref.spec.vocab)
        self.spec = ref.spec
        self.draft_rank, self.draft_top, self.draft_ctx = draft_rank, draft_top, draft_ctx
        self.prefill_chunk = prefill_chunk
        # opt-in fast prefill (oops.model.prefill_fast): "ref" (default) or "fast"; env OOPS_PREFILL
        self.prefill_mode = _prefill_mode(prefill)
        self.prefill_chunk_fast = prefill_chunk_fast
        self.moe_cfg = moe_cfg or {}
        # Opt-in tensor-core expert GEMVs for wide verifies (oops.kernels.moe_mma): moe_cfg["mma"] or env OOPS_MOE_MMA =
        # T_min (int) or JSON {"T": T_min, "up": cfg, "down": cfg, "combine": 0/1}; graph path, T >= T_min only.
        # Default since 2026-11-05 (moe_mma/bench_spec_int4_mma_t{3,4}.log): T_min 3, up V=8 -> k3 +5.2 % @4k, +3.8 % @32k,
        # k2 +5 %; tokens differ from the CUDA-core path only at fp16 logit ties. OOPS_MOE_MMA=0 disables. auto_k_max is
        # raised to 5 only when mma is configured explicitly (auto over 1..5 measured below fixed k3).
        mma_explicit = "mma" in self.moe_cfg or os.environ.get("OOPS_MOE_MMA") is not None
        self.mma_cfg = self._parse_mma(self.moe_cfg.get("mma", os.environ.get("OOPS_MOE_MMA", DEFAULT_MMA)))
        if self.mma_cfg and mma_explicit:
            self.auto_k_max = self.auto_k_max_mma
        self.mtp_moe_fmt = mtp_moe_fmt  # MTP block experts (default: moe_fmt)
        self.moe_fmt = moe_fmt  # expert format when not in the qckpt (default: the preset's linear format)
        self._quantize_all()
        if self.has_mtp:
            self._setup_draft_head()
            self.head_name = (f"rank:{draft_rank}:{draft_top}:{draft_ctx}" if draft_rank else
                              f"prefix:{self.draft_vocab}")
        self._alloc()
        self.graphs, self.programs = {}, {}
        self.gemv_cfg = self._load_tuning()
        from .fast import ATTN_CFG
        self.attn_cfg = dict(ATTN_CFG)
        self._init_head(head)  # "full" (default) or "pruned" (env OOPS_HEAD), see FastModel._init_head

    @classmethod
    def from_pretrained(cls, path, precision="int4", max_len=4096, device="cuda", mtp=True, **kw) -> "FastMoE":
        hf_cfg = json.loads((Path(path) / "config.json").read_text())
        cfg = ModelConfig.from_hf(hf_cfg, None, dtype=torch.float16)
        spec = from_hf_config(hf_cfg, name=Path(path).name)
        if not mtp:
            spec.mtp_heads, spec.mtp_layer = 0, None
        ref = OopsModel(spec, cfg, device="meta")
        return cls(ref, path, precision, max_len, mtp=mtp, device=device, **kw)

    # ------------------------------------------------------------------------------- loading + quantization
    def _qw(self, key: str, rows_fn, fmt: str | None = None) -> QWeight:
        """QWeight for checkpoint key `key` (prequantized), else RTN of rows_fn() (an fp16 [N, K] cuda tensor)."""
        if key in self.qck:
            return self.qck.pop(key)
        w = rows_fn()
        fmt = fmt or self.fmt["linear"]
        CH = 16384
        parts = [quantize(w[r:r + CH].float(), fmt, group=self.group, sym=self.sym) for r in range(0, w.shape[0], CH)]
        del w
        if len(parts) == 1:
            return parts[0]
        p0 = parts[0]
        return QWeight(fmt, sum(q.N for q in parts), p0.K, torch.cat([q.data for q in parts]),
                       scale=torch.cat([q.scale for q in parts]) if p0.scale is not None else None,
                       sz=torch.cat([q.sz for q in parts]) if p0.sz is not None else None, group=p0.group, sym=p0.sym)

    def _views(self, qw: QWeight, mod, names_rows: list[tuple[str, int]], shape_k: int | None = None):
        """Point mod.<name> at row views [o, o + n) of the fused qw (as QTensors in the activation dtype)."""
        o = 0
        for name, n in names_rows:
            _swap(mod, name, QTensor(_row_view(qw, o, n), (n, qw.K), torch.float16))
            o += n
        assert o == qw.N, (names_rows, qw.N)

    def _mtp_sd(self, path: str, get):
        """Q5 (plan/FINETUNE.md): load a trained MTP head (train.py state {"P": ...}). fc fp16; attention in/out and
        the shared expert int8 RTN (g128, so the trained deltas survive; +~15 MB per MTP pass vs int4); router, norms
        and the chain norm fp16. Routed experts stay as served. Returns (get with the trained small tensors, chain
        norm)."""
        P = torch.load(path, map_location="cpu", weights_only=False)["P"]
        dev, E = self.dev, self.ref.mtp_head.block.ffn.E
        h = lambda k: P[k].to(dev, torch.float16)  # noqa: E731
        q8 = lambda w: quantize(w.float(), "int8", group=self.group, sym=self.sym)  # noqa: E731
        self.qck["mtp.fc"] = quantize(h("fc").float(), "fp16")
        self.qck["mtp.in"] = q8(torch.cat([h("q_proj"), h("k_proj"), h("v_proj")], 0))
        self.qck["mtp.out"] = q8(h("o_proj"))
        for w in ("gate", "up", "down"):
            self.qck[f"mtp.moe_{w}_sh"] = q8(h(f"sh_{w}"))
        over = {"pre_fc_norm_embedding.weight": "norm_emb", "pre_fc_norm_hidden.weight": "norm_hidden",
                "norm.weight": "norm_out", "layers.0.input_layernorm.weight": "norm1",
                "layers.0.post_attention_layernorm.weight": "norm2", "layers.0.self_attn.q_norm.weight": "q_norm",
                "layers.0.self_attn.k_norm.weight": "k_norm"}
        R = P["router"]

        def get2(n):
            if n in over:
                return P[over[n]].half()
            if n == "layers.0.mlp.gate.weight":
                return R[:E].half()
            if n == "layers.0.mlp.shared_expert_gate.weight":
                return R[E:].half()
            return get(n)
        print(f"[mtp_sd] trained MTP head from {path}", flush=True)
        return get2, h("chain_norm").contiguous()

    def _small(self, t: torch.Tensor, keep_fp32: bool = True) -> torch.Tensor:
        t = t.to(self.dev)
        return t if (keep_fp32 and t.dtype == torch.float32) else t.half()

    def _load_block(self, blk, get, pre: str) -> _Layer:
        dev, f16 = self.dev, torch.float16
        m = blk.mixer

        def cat(*names):
            return lambda: torch.cat([get(n).to(dev, f16) for n in names], 0)
        if isinstance(m, GatedDeltaNet):
            p = "linear_attn."
            w_in = self._qw(pre + "in", cat(p + "in_proj_qkv.weight", p + "in_proj_z.weight", p + "in_proj_b.weight",
                                            p + "in_proj_a.weight"))
            w_out = self._qw(pre + "out", lambda: get(p + "out_proj.weight").to(dev, f16))
            self._views(w_in, m, [("in_proj_qkv", m.conv_dim), ("in_proj_z", m.n_v * m.d_v), ("in_proj_b", m.n_v),
                                  ("in_proj_a", m.n_v)])
            self._views(w_out, m, [("out_proj", w_out.N)])
            _swap(m, "conv_w", self._small(get(p + "conv1d.weight").squeeze(1)))
            _swap(m, "A_log", self._small(get(p + "A_log")))
            _swap(m, "dt_bias", self._small(get(p + "dt_bias")))
            _swap(m, "norm_w", self._small(get(p + "norm.weight")))
            L = _Layer("gdn", w_in=w_in, w_out=w_out, mixer=m)
        elif isinstance(m, GatedAttention):
            p = "self_attn."
            w_in = self._qw(pre + "in", cat(p + "q_proj.weight", p + "k_proj.weight", p + "v_proj.weight"))
            w_out = self._qw(pre + "out", lambda: get(p + "o_proj.weight").to(dev, f16))
            nq = m.n_h * m.d_h * (1 + m.gate)
            self._views(w_in, m, [("q_proj", nq), ("k_proj", m.n_kv * m.d_h), ("v_proj", m.n_kv * m.d_h)])
            self._views(w_out, m, [("o_proj", w_out.N)])
            _swap(m.q_norm, "weight", self._small(get(p + "q_norm.weight")))
            _swap(m.k_norm, "weight", self._small(get(p + "k_norm.weight")))
            L = _Layer("attn", w_in=w_in, w_out=w_out, mixer=m)
        else:
            raise NotImplementedError(type(m))
        _swap(blk.norm1, "weight", self._small(get("input_layernorm.weight")))
        _swap(blk.norm2, "weight", self._small(get("post_attention_layernorm.weight")))
        L.n1, L.n2 = self._gain(blk.norm1), self._gain(blk.norm2)
        L.n2_raw = blk.norm2.weight.data
        f = blk.ffn
        assert isinstance(f, MoE), type(f)
        E, fe, d = f.E, f.f, self.spec.d_model
        q = "mlp."

        def shared_w(which):
            return get(q + f"shared_expert.{which}_proj.weight").to(dev, f16)

        def stacked(which, with_shared=True):
            def fn():
                if which == "down":
                    w = get(q + "experts.down_proj")                        # [E, d, f]
                else:
                    gu = get(q + "experts.gate_up_proj")                    # [E, 2f, d]
                    w = gu[:, :fe] if which == "gate" else gu[:, fe:]
                parts = [w, shared_w(which)[None]] if with_shared else [w]  # shared expert stacked as expert E
                return torch.cat([p.to(dev, f16) for p in parts], 0).reshape(-1, w.shape[-1])
            return fn
        L.ffn_kind = "moe"
        L.w_router = QWeight("fp16", E + 1, d, torch.cat([get(q + "gate.weight"), get(q + "shared_expert_gate.weight")],
                                                          0).to(dev, f16).contiguous())
        # shared expert with its own int8 weights: qckpt keys <pre>moe_{gate,up,down}_sh, else RTN int8 when requested
        sh_keys = [pre + f"moe_{w}_sh" for w in ("gate", "up", "down")]
        sh = all(k in self.qck for k in sh_keys)
        if sh or self.moe_shared == "int8":
            L.w_gate_sh, L.w_up_sh, L.w_down_sh = [self.qck.pop(k) if sh else self._qw(k, lambda w=w: shared_w(w), "int8")
                                                 for k, w in zip(sh_keys, ("gate", "up", "down"))]
            assert all(x.fmt == "int8" for x in (L.w_gate_sh, L.w_up_sh, L.w_down_sh)), "shared expert must be int8"
            sh = True
        else:
            L.w_gate_sh = L.w_up_sh = L.w_down_sh = None
        L.w_gate = self._qw(pre + "moe_gate", stacked("gate", not sh), self.moe_fmt)
        L.w_up = self._qw(pre + "moe_up", stacked("up", not sh), self.moe_fmt)
        L.w_down = self._qw(pre + "moe_down", stacked("down", not sh), self.moe_fmt)
        if sh:  # a qckpt stack that still carries the shared expert as expert E: drop those rows
            L.w_gate, L.w_up, L.w_down = (self._trim(x, E * n) for x, n in ((L.w_gate, fe), (L.w_up, fe), (L.w_down, d)))
        assert L.w_up.fmt == L.w_gate.fmt
        _swap(f, "router", L.w_router.data)
        _swap(f, "gate", QTensor(L.w_gate, (E + 1, fe, d), extra=L.w_gate_sh))
        _swap(f, "up", QTensor(L.w_up, (E + 1, fe, d), extra=L.w_up_sh))
        _swap(f, "down", QTensor(L.w_down, (E + 1, d, fe), extra=L.w_down_sh))
        L.E, L.f = E, fe
        L.k, L.kden = served_k(f.k)  # env OOPS_MOE_K / OOPS_MOE_KDEN (unset: trained k, exact)
        L.kden = L.kden if L.kden > L.k else 0
        L.tau = float(os.environ.get("OOPS_MOE_TAU", 0) or 0)  # per-token gate drop (prefill_fast.moe_route too)
        L.tau_u = float(os.environ.get("OOPS_MOE_TAU_U", 0) or 0)  # union-level drop over the verify tokens
        if (L.kden or L.tau or L.tau_u) and self.moe_path != "graph":
            raise NotImplementedError("OOPS_MOE_KDEN needs moe_path graph (topk_union_kernel)")
        return L

    @staticmethod
    def _kv_mode(kv: str | None) -> str:
        """KV cache format: "fp16" (default) or "int8" (env OOPS_KV=int8): int8 caches + per-(head, token) fp16 absmax
        scales; decode / verify via attn_step(k_scale=, v_scale=), prefill writes through state.QKVCache."""
        kv = kv or os.environ.get("OOPS_KV") or "fp16"
        if kv not in ("fp16", "int8"):
            raise ValueError(f"kv {kv!r} (fp16 | int8)")
        return kv

    @staticmethod
    def _trim(qw: QWeight, n: int) -> QWeight:
        """The first n rows of qw as a contiguous QWeight (frees the rest)."""
        if qw.N == n:
            return qw
        assert qw.N > n, (qw.N, n)
        out = QWeight(qw.fmt, n, qw.K, qw.data[:n].contiguous(),
                      scale=None if qw.scale is None else qw.scale[:n].contiguous(),
                      sz=None if qw.sz is None else qw.sz[:n].contiguous(), group=qw.group, sym=qw.sym)
        del qw
        torch.cuda.empty_cache()
        return out

    @staticmethod
    def _shared_sep(L: _Layer) -> bool:
        return getattr(L, "w_up_sh", None) is not None

    @staticmethod
    def _layer_shared_ok(L: _Layer, path: str):
        if getattr(L, "w_up_sh", None) is not None and path in ("v2l1", "v2l2"):
            raise NotImplementedError(f"moe_path {path!r} (one-launch moe_layer_kernel) has no separate shared-expert "
                                      "format; use moe_path graph or v2")

    @torch.no_grad()
    def _quantize_all(self):
        ref, dev = self.ref, self.dev
        vj = Path(self.hf_path) / "variant.json"
        if vj.exists() and json.loads(vj.read_text()).get("random_init"):
            ck = RandomCheckpoint(json.loads((Path(self.hf_path) / "config.json").read_text()))   # timing-only (HWOPT)
        else:
            ck = HFCheckpoint(self.hf_path)
        lm = ck.lm_prefix
        emb = ck.get(lm + "embed_tokens.weight").to(dev, torch.float16)
        _swap(ref, "embed", emb)
        _swap(ref.norm, "weight", self._small(ck.get(lm + "norm.weight")))
        self.layers = []
        for i, blk in enumerate(ref.layers):
            self.layers.append(self._load_block(blk, lambda n, i=i: ck.get(f"{lm}layers.{i}.{n}"), f"layers.{i}."))
        self.emb = emb
        self.w_lm = self._qw("lm_head", lambda: ck.get("lm_head.weight").to(dev, torch.float16), self.fmt["lm_head"])
        _swap(ref, "lm_head", QTensor(self.w_lm, (self.w_lm.N, self.w_lm.K)))
        self.n_final = self._gain(ref.norm)
        if self.has_mtp:
            mh = ref.mtp_head
            get = lambda n: ck.get("mtp." + n)  # noqa: E731
            sdp = os.environ.get("OOPS_MTP_SD")  # self-distilled MTP head (scripts/mtp_sd/train.py), see _mtp_sd
            chain = None
            if sdp:
                get, chain = self._mtp_sd(sdp, get)
            for nm, src in (("norm_emb", "pre_fc_norm_embedding"), ("norm_hidden", "pre_fc_norm_hidden"),
                            ("norm", "norm")):
                _swap(getattr(mh, nm), "weight", self._small(get(src + ".weight")))
            self.w_fc = self._qw("mtp.fc", lambda: get("fc.weight").to(dev, torch.float16))
            _swap(mh, "fc", QTensor(self.w_fc, (self.w_fc.N, self.w_fc.K)))
            mf, self.moe_fmt = self.moe_fmt, self.mtp_moe_fmt or self.moe_fmt
            self.mtp_layer = self._load_block(mh.block, lambda n: get("layers.0." + n), "mtp.")
            self.moe_fmt = mf
            self.n_mtp = self._gain(mh.norm)
            self.w_mtp_h = mh.norm_hidden.weight.data.half().contiguous()
            self.w_mtp_e = mh.norm_emb.weight.data.half().contiguous()
            self.w_final = ref.norm.weight.data.half().contiguous()
            self.w_mtp_norm = ref.norm.weight.data.half().contiguous() if chain is None else chain
        rd = {getattr(b.mixer, "rotary_dim", 0) for b in ref._blocks()} - {0}
        ref._inv_freq = {R_: 1.0 / (ref.cfg.rope_theta ** (torch.arange(0, R_, 2, dtype=torch.float32, device=dev) / R_))
                         for R_ in rd}
        left = [k for k in self.qck if k != "norms"]
        assert not left, f"unused checkpoint keys: {left[:8]}"
        meta = [n for n, p in ref.named_parameters() if p.device.type == "meta"]
        assert not meta, f"unloaded params: {meta[:8]}"
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------- buffers
    def _alloc(self):
        dev, s = self.dev, self.spec
        d = s.d_model
        for L in self.layers + ([self.mtp_layer] if self.has_mtp else []):
            self._alloc_layer(L, 2)
        att = next(L.mixer for L in self.layers if L.kind == "attn")
        R_ = att.rotary_dim
        self.inv_freq = (1.0 / (self.cfg.rope_theta ** (torch.arange(0, R_, 2, dtype=torch.int64).to(
            device=dev, dtype=torch.float32) / R_))).contiguous()
        widest_in = max(L.w_in.N for L in self.layers)
        z = lambda *sh, dt=torch.float16: torch.zeros(*sh, dtype=dt, device=dev)  # noqa: E731
        TM = T_MAX
        ow_ = max([att.n_h * att.d_h, 4096] + [L.mixer.n_v * L.mixer.d_v for L in self.layers if L.kind == "gdn"])  # GDN n_v >= 48
        self.h, self.proj, self.o = z(TM, d), z(TM, widest_in), z(TM, ow_)
        self.act = z(TM, 1)
        self.tmp, self.xn = z(TM, d), z(TM, d)
        L0 = self.layers[0]
        E, k, f = L0.E, L0.k, L0.f
        self.r_logits = z(TM, E + 1)
        self.moe_buf = {}
        for T in range(1, TM + 1):
            BB = triton.next_power_of_2(T)
            S = 1 + min(T * k, E)
            self.moe_buf[T] = dict(S=S, BB=BB, ids=torch.full((S,), -1, dtype=torch.int32, device=dev),
                                   wts=z(S, BB, dt=torch.float32), hb=z(S, BB, f),
                                   yd=z(S, BB, d) if self.moe_path == "graph" else None,
                                   v2=MoEV2Buffers(E, d, T, dev, k=k) if self.moe_path != "graph" else None)
        self.logits = z(TM, s.vocab)
        self.hm, self.mtp_in = z(TM, d), z(TM, 2 * d)
        self.tok = z(TM, dt=torch.long)
        self.mtok = z(TM, dt=torch.long)
        self.acc = z(1, dt=torch.int32)
        self.pos = z(1, dt=torch.int32)
        self.cur = z(1, dt=torch.int32)
        self.rep = z(1, dt=torch.int32)
        self.mpos = z(1, dt=torch.int32)
        self.seed = z(1, dt=torch.int32)
        self.invt = torch.ones(1, dtype=torch.float32, device=dev)
        self.stats = z(40, dt=torch.long)
        self.nv = z(1, dt=torch.int32)
        self.stop = z(1, dt=torch.int32)
        self.pmin = z(1, dt=torch.float32)
        self.outbuf = z(1 << 16, dt=torch.long)
        self.nout = z(1, dt=torch.int32)
        self.am = {t: K.ArgmaxWorkspace(t, s.vocab, dev) for t in range(1, TM + 1)}
        self.am_draft = K.ArgmaxWorkspace(2, self.draft_vocab, dev)
        if self.has_mtp:
            self.logits_d = z(1, self.w_d.N)
            self.am_d = K.ArgmaxWorkspace(1, self.w_d.N, dev)

    def set_moe_path(self, path: str, build: bool = True):
        """Switch the MoE FFN implementation ("graph" / "v2" / "v2l2" / "v2l1") and re-capture the step graphs
        (A/B checks on one loaded model)."""
        if path not in ("graph", "v2", "v2l2", "v2l1"):
            raise ValueError(path)
        self.moe_path = path
        L0 = self.layers[0]
        for T, b in self.moe_buf.items():
            if path == "graph" and b["yd"] is None:
                b["yd"] = torch.zeros(b["S"], b["BB"], self.spec.d_model, dtype=torch.float16, device=self.dev)
            if path != "graph" and b["v2"] is None:
                b["v2"] = MoEV2Buffers(L0.E, self.spec.d_model, T, self.dev, k=L0.k)
        self.graphs, self.programs = {}, {}
        if build:
            self.build()

    def set_mma(self, cfg, build: bool = True):
        """Switch the opt-in tensor-core MoE GEMVs on (cfg: T_min int / dict / JSON) or off (None) and re-capture."""
        self.mma_cfg = self._parse_mma(cfg)
        self.auto_k_max = self.auto_k_max_mma if self.mma_cfg else type(self).auto_k_max
        self.graphs, self.programs = {}, {}
        if build:
            self.build()

    @staticmethod
    def _parse_mma(v) -> dict | None:
        if v is None or v == "" or v == 0 or v == "0":
            return None
        if isinstance(v, str):
            v = json.loads(v)
        c = {"T": int(v)} if isinstance(v, (int, float)) else dict(v)
        c.setdefault("T", 5)
        return c

    def _use_mma(self, L: _Layer, T: int) -> bool:
        c = self.mma_cfg
        return bool(c) and self.moe_path == "graph" and T >= c["T"] and L.w_up.fmt in ("int4", "int8") and \
            L.w_down.fmt in ("int4", "int8")

    # ------------------------------------------------------------------------------- step ops
    def _moe_ops(self, i: int, L: _Layer, h: torch.Tensor, T: int) -> list[StepOp]:
        """MoE FFN of rows h [T, d] (in place); the mixer's out_proj result is in self.tmp[:T]."""
        b = self.moe_buf[T]
        E, k, f, d = L.E, L.k, L.f, self.spec.d_model
        xn, tmp, lg = self.xn[:T], self.tmp[:T], self.r_logits[:T]
        eps, off = self.cfg.eps, self.cfg.norm_offset
        S, BB, ids, wts, hb, yd = b["S"], b["BB"], b["ids"], b["wts"], b["hb"], b["yd"]
        cu, cd = self.moe_cfg.get(("up", L.w_up.fmt, T)), self.moe_cfg.get(("down", L.w_down.fmt, T))
        sep = self._shared_sep(L)  # shared expert with its own int8 weights (slot 0), stacks = routed experts only
        gsh, ush, dsh = (L.w_gate_sh, L.w_up_sh, L.w_down_sh) if sep else (None, None, None)
        eb = (L.w_gate.nbytes() + L.w_up.nbytes() + L.w_down.nbytes()) / (E if sep else E + 1)
        if self.moe_path in ("v2l1", "v2l2"):
            self._layer_shared_ok(L, self.moe_path)
            v2, mc = b["v2"], self.moe_cfg
            route = self.moe_path == "v2l1"
            lcfg = mc.get(("v2.layer", L.w_up.fmt, T))
            ops = [StepOp(f"L{i}.moe_norm", "misc", lambda: add_rmsnorm(tmp, h, L.n2_raw, out=xn, eps=eps, offset=off),
                          layer=i)]
            if not route:
                ops.append(StepOp(f"L{i}.moe_route", "moe", lambda: moe_route(
                    xn, L.w_router, lg, ids, wts, v2, k=k, w_up=L.w_up, w_gate=L.w_gate, hs=hb[0], f=f,
                    router_cfg=mc.get(("v2.router", T)), up_cfg=mc.get(("v2.shared_up", L.w_up.fmt, T))),
                    lambda ctx: float(L.w_router.nbytes()) + eb * 2 / 3, i))
            ops.append(StepOp(f"L{i}.moe_layer", "moe", lambda: moe_layer(
                xn, h, L.w_router, L.w_gate, L.w_up, L.w_down, lg, ids, wts, hb, v2, k=k, f=f, d=d, B=T, cfg=lcfg,
                route=route), lambda ctx: eb * (k + (1 if route else 1 / 3)) + (L.w_router.nbytes() if route else 0),
                i))
            return ops
        if self.moe_path == "v2":
            # 3 launches: [add_rmsnorm + router + top-k + shared gate/up] | routed gate/up | down + combine
            v2, mc = b["v2"], self.moe_cfg
            rb = float(L.w_router.nbytes())
            rcfg = mc.get(("v2.router", T))
            fuse = d == 2048 and mc.get("v2.fuse_norm", False)  # exact but slower (per-CTA norm emulation)
            hres = v2.hnew[:T] if fuse else h
            ops = [] if fuse else [StepOp(f"L{i}.moe_norm", "misc", lambda: add_rmsnorm(
                tmp, h, L.n2_raw, out=xn, eps=eps, offset=off), layer=i)]
            nrm = (tmp, h, L.n2_raw, eps, off, hres) if fuse else None
            return ops + [
                StepOp(f"L{i}.moe_route", "moe", lambda: moe_route(
                    xn, L.w_router, lg, ids, wts, v2, k=k, w_up=L.w_up, w_gate=L.w_gate, hs=hb[0], f=f,
                    router_cfg=rcfg, up_cfg=mc.get(("v2.shared_up", L.w_up.fmt, T)), norm=nrm, w_up_sh=ush,
                    w_gate_sh=gsh), lambda ctx: rb + eb * 2 / 3, i),
                StepOp(f"L{i}.moe_up", "moe", lambda: moe_gemv(xn, 0, L.w_up, f, ids[1:], hb[1:], gate=L.w_gate,
                                                               config=cu, B=T), lambda ctx: eb * 2 / 3 * k, i),
                StepOp(f"L{i}.moe_down", "moe", lambda: moe_v2_down(
                    hb, L.w_down, ids, wts, hres, h, v2, B=T, d=d, config=mc.get(("v2.down", L.w_down.fmt, T)),
                    w_down_sh=dsh), lambda ctx: eb / 3 * (1 + k), i)]
        if self._use_mma(L, T):  # tensor-core gate/up + down, used-slot combine (oops.kernels.moe_mma)
            mc = self.mma_cfg
            return [StepOp(f"L{i}.moe_norm", "misc", lambda: add_rmsnorm(tmp, h, L.n2_raw, out=xn, eps=eps, offset=off),
                           layer=i),
                    self._gemv(f"L{i}.router", "gemv", xn, L.w_router, lg, i),
                    StepOp(f"L{i}.topk", "misc", lambda: topk_union_kernel[(1,)](
                        lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=triton.next_power_of_2(E), TOPK=k, SG=True, KDEN=L.kden, TAU=L.tau, TAU_U=L.tau_u,
                        num_warps=_TOPK_NW), layer=i),
                    StepOp(f"L{i}.moe_up", "moe", lambda: moe_mma(xn, 0, L.w_up, f, ids, hb, gate=L.w_gate,
                                                                  config=mc.get("up"), B=T, shared=ush, shared_gate=gsh),
                           lambda ctx: eb * 2 / 3 * (1 + k), i),
                    StepOp(f"L{i}.moe_down", "moe", lambda: moe_mma(hb, hb.stride(0), L.w_down, d, ids, yd, wts=wts,
                                                                    config=mc.get("down"), B=T, role="down", shared=dsh),
                           lambda ctx: eb / 3 * (1 + k), i),
                    StepOp(f"L{i}.combine", "misc", (lambda: combine_rows(yd, ids, h, h, T, d, **_COMBINE_KW)) if mc.get("combine", 1)
                           else (lambda: combine_kernel[(triton.cdiv(d, 128),)](
                               yd, ids, h, h, T, d, S, BB=BB, SP=triton.next_power_of_2(S), BLOCK=128, num_warps=4)),
                           layer=i)]
        ops = [StepOp(f"L{i}.moe_norm", "misc", lambda: add_rmsnorm(tmp, h, L.n2_raw, out=xn, eps=eps, offset=off),
                      layer=i),
               self._gemv(f"L{i}.router", "gemv", xn, L.w_router, lg, i),
               StepOp(f"L{i}.topk", "misc", lambda: topk_union_kernel[(1,)](
                   lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=triton.next_power_of_2(E), TOPK=k, SG=True, KDEN=L.kden, TAU=L.tau, TAU_U=L.tau_u,
                   num_warps=_TOPK_NW1 if BB == 1 else _TOPK_NW), layer=i),
               StepOp(f"L{i}.moe_up", "moe", lambda: moe_gemv(xn, 0, L.w_up, f, ids, hb, gate=L.w_gate, config=cu,
                                                              B=T, shared=ush, shared_gate=gsh),
                      lambda ctx: eb * 2 / 3 * (1 + k), i),
               StepOp(f"L{i}.moe_down", "moe", lambda: moe_gemv(hb, hb.stride(0), L.w_down, d, ids, yd, wts=wts,
                                                                config=cd, B=T, role="down", shared=dsh),
                      lambda ctx: eb / 3 * (1 + k), i),
               StepOp(f"L{i}.combine", "misc", (lambda: combine_rows(yd, ids, h, h, T, d, **_COMBINE_KW))
                      if _COMBINE_PLAIN_ROWS else (lambda: combine_kernel[(triton.cdiv(d, 128),)](
                   yd, ids, h, h, T, d, S, BB=BB, SP=triton.next_power_of_2(S), BLOCK=128, num_warps=4)), layer=i)]
        return ops

    def _layer_ops(self, i, L, h, T, pos=None, replay=False, part="all", skip=None):
        if getattr(L, "ffn_kind", None) != "moe":
            return super()._layer_ops(i, L, h, T, pos=pos, replay=replay, part=part, skip=skip)
        ops = []
        if part in ("all", "mix"):
            ops += super()._layer_ops(i, L, h, T, pos=pos, replay=replay, part="mix", skip=skip)
        if part in ("all", "rest"):
            m = L.mixer
            ow = self.o[:T, :m.n_v * m.d_v] if L.kind == "gdn" else self.o[:T, :m.n_h * m.d_h]
            ops.append(self._gemv(f"L{i}.out_proj", "gemv", ow, L.w_out, self.tmp[:T], i, skip=skip))
            ops += self._moe_ops(i, L, h, T)
        return ops

    # ------------------------------------------------------------------------------- prefill
    @torch.no_grad()
    def prefill(self, ids, mtp: bool = False, temperature: float = 0.0, seed: int = 0) -> int:
        """Chunked reference prefill (quantized weights, dequantized per use) into the kernel state layouts.
        prefill_mode "fast": the same reference model under oops.model.prefill_fast's ops (quantized tensor-core
        GEMMs, grouped MoE, flash attention) and chunk `_fast_chunk()`."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.dev).view(1, -1)
        n = ids.shape[1]
        if n + 64 > self.max_len:
            raise ValueError(f"prompt {n} too long for max_len {self.max_len}")
        layers = []
        for L in self.layers:
            if L.kind == "attn":
                layers.append(_kv_state(L))
            else:
                m = L.mixer
                layers.append(GDNState.alloc(1, m.conv_dim, m.K, m.n_v, m.d_k, m.d_v, torch.float16, self.dev))
        st = ModelState(layers, torch.zeros(1, dtype=torch.long, device=self.dev), self.max_len)
        fast = getattr(self, "prefill_mode", "ref") == "fast"
        C = self._fast_chunk() if fast else self.prefill_chunk
        ops = _prefill_ops(fast)
        if mtp:
            Lm = self.mtp_layer
            mst = ModelState([_kv_state(Lm)], torch.zeros(1, dtype=torch.long, device=self.dev), self.max_len)
        out = hid_last = None
        for a in range(0, n, C):
            b = min(n, a + C)
            with ops():
                out = self.ref(ids[:, a:b], st, logits="last" if b == n else "none")
                if mtp and b < n:  # MTP over this chunk now (its next tokens are known); the last chunk needs x0
                    self.ref.mtp(out.hidden, ids[:, a + 1:b + 1], mst, logits="none")
            hid_last = (a, b, out.hidden) if b == n else None
        last = out.logits[0, -1].float()
        x0 = int(last.argmax())
        for L, s in zip(self.layers, layers):
            if L.kind == "gdn":
                L.S[0].copy_(s.ssm[0])
                L.ring.copy_(K.ring_from_hf(s.conv[0], n, RING_SLOTS))
        self.cur.zero_()
        self.rep.zero_()
        self.nv.fill_(1)
        self.stop.zero_()
        self.pos.fill_(n)
        self.nout.zero_()
        self.stats.zero_()
        if temperature > 0:
            self.seed.fill_(int(seed))
            self.invt.fill_(1.0 / temperature)
            ar = torch.arange(last.shape[0], device=self.dev)
            x0 = int((last / temperature + K.gumbel_torch(seed, torch.full_like(ar, n), ar)).argmax())
        self.tok[0] = x0
        if mtp:
            a, b, hl = hid_last
            nxt = torch.cat([ids[:, a + 1:b], torch.tensor([[x0]], device=self.dev)], 1)
            with ops():
                d = self.ref.mtp(hl, nxt, mst, logits="last")
            dl = d.logits[0, -1].float()
            if temperature > 0:
                ar = torch.arange(dl.shape[0], device=self.dev)
                dl = dl / temperature + K.gumbel_torch(seed, torch.full_like(ar, n + 1), ar)
            self.tok[1] = dl.argmax()
        if self.has_mtp and self.draft_rank:
            self.draft_context(ids[0].tolist() + [x0], reset=True)
        del out, hid_last
        return x0

    def _fast_chunk(self) -> int:
        """Fast-prefill chunk: prefill_chunk_fast / env OOPS_PREFILL_CHUNK, else the largest of 8192 / 4096 / 2048
        whose estimated temporaries fit the free VRAM (allocator cache included) with 1.5x margin."""
        c = self.prefill_chunk_fast or int(os.environ.get("OOPS_PREFILL_CHUNK", "0"))
        if c:
            return c
        from .prefill_fast import chunk_bytes_per_token
        free, _ = torch.cuda.mem_get_info(self.dev)
        free += torch.cuda.memory_reserved(self.dev) - torch.cuda.memory_allocated(self.dev)
        per = chunk_bytes_per_token(self)
        for c in (8192, 4096, 2048):
            if 1.5 * c * per <= free:
                return c
        return min(1024, self.prefill_chunk)

    @property
    def k_limit(self) -> int:
        """Max drafts per verify: the attention step kernel takes <= 64 query rows per KV head (T * n_h / n_kv)."""
        att = next(L.mixer for L in self.layers if L.kind == "attn")
        return max(1, min(K_MAX, 64 // (att.n_h // att.n_kv) - 1))

    # Adaptive-k ceiling: the MoE GEMVs pad T to a power of two, so T = 5..8 (k = 4..7) cost ~2x T = 4 per layer
    # (int4, correlated drafts: 84 vs 43 us; 35B int4 4k: k3 558 vs k4 475 / k5 406 tok/s). Raise after that is fixed.
    auto_k_max = 3
    # with the opt-in tensor-core MoE GEMVs for T >= 5 (self.mma_cfg): PROVISIONAL, pending the e2e bench_spec run
    auto_k_max_mma = 5

    def generate_spec(self, ids, n_new, k=3, *a, k_max: int = 5, ngram_k: int = 7, **kw):
        kl = self.k_limit
        if k != "auto":
            k = min(int(k), kl)
        out = super().generate_spec(ids, n_new, k, *a, k_max=min(k_max, kl), ngram_k=min(ngram_k, kl), **kw)
        self.check_watchdog()
        return out

    def generate(self, ids, n_new, *a, **kw):
        out = super().generate(ids, n_new, *a, **kw)
        self.check_watchdog()
        return out

    def check_watchdog(self):
        """moe_path v2l1 / v2l2 only (moe_layer_kernel spins on inter-CTA flags): raise if any spin wait hit
        MAX_SPIN since the buffers were allocated. The kernel's contract on timeout is "set ERR, finish with wrong
        output" (no hang), so without this check a timeout silently yields wrong tokens. ERR is sticky (the kernel
        never clears it), so one host read after a whole generate / generate_spec covers every step of it; callers
        that replay the graphs directly (run / run_spec) must call this themselves. No GPU work on graph / v2."""
        if self.moe_path not in ("v2l1", "v2l2"):
            return
        bufs = [(T, b["v2"]) for T, b in self.moe_buf.items() if b["v2"] is not None]
        if not bufs or not int(torch.cat([v.err for _, v in bufs]).any()):
            return
        bad = [T for T, v in bufs if int(v.err.item())]
        raise RuntimeError(f"moe_layer_kernel watchdog (moe_path={self.moe_path}): a spin wait hit MAX_SPIN in the "
                           f"T={bad} step(s); the generated tokens are wrong. The flag is sticky: re-create the model "
                           f"(or zero moe_buf[T]['v2'].err) after fixing the cause (co-residency / MAX_SPIN)")

    def _snapshot(self, light: bool = True):
        """Always light here: KV caches are GBs at long context and decoding only writes rows >= pos."""
        return super()._snapshot(light=True)

    def weight_bytes(self) -> dict:
        Ls = self.layers
        def shb(L):
            return sum(q.nbytes() for q in (L.w_gate_sh, L.w_up_sh, L.w_down_sh)) if self._shared_sep(L) else 0
        out = {"attn_gdn": sum(L.w_in.nbytes() + L.w_out.nbytes() for L in Ls),
               "router": sum(L.w_router.nbytes() for L in Ls),
               "experts": sum(L.w_gate.nbytes() + L.w_up.nbytes() + L.w_down.nbytes() + shb(L) for L in Ls),
               "shared_experts": sum(shb(L) for L in Ls),
               "lm_head": self.w_lm.nbytes(), "embed": self.emb.nbytes}
        out["expert_active_per_token"] = sum(
            (L.w_gate.nbytes() + L.w_up.nbytes() + L.w_down.nbytes()) / (L.E if self._shared_sep(L) else L.E + 1) *
            (L.k if self._shared_sep(L) else L.k + 1) + shb(L) for L in Ls)
        if self.has_mtp:
            M = self.mtp_layer
            out["mtp"] = self.w_fc.nbytes() + sum(q.nbytes() for q in (M.w_in, M.w_out, M.w_router, M.w_up, M.w_gate,
                                                                         M.w_down)) + shb(M)
        return out


class RandomCheckpoint:
    """Timing-only stand-in for HFCheckpoint (HWOPT runtime-model validation, 2026-11-20): every tensor a Qwen3.5-MoE
    checkpoint would hold, with the shapes implied by config.json, random N(0, 0.02) for matrices and zeros for vectors
    (zero-centred norms = unit gain, A_log 0, dt_bias 0). Deterministic per name."""

    def __init__(self, cfg: dict):
        t = cfg.get("text_config", cfg)
        self.t, self.lm_prefix = t, ""
        d, nk, nv = t["hidden_size"], t["linear_num_key_heads"], t["linear_num_value_heads"]
        dk, dv, hd = t["linear_key_head_dim"], t["linear_value_head_dim"], t["head_dim"]
        nq, nkv, E, f, fs = t["num_attention_heads"], t["num_key_value_heads"], t["num_experts"], t["moe_intermediate_size"], \
            t["shared_expert_intermediate_size"]
        V, KC = t["vocab_size"], t["linear_conv_kernel_dim"]
        cd = 2 * nk * dk + nv * dv
        self.shapes = {
            "embed_tokens.weight": (V, d), "norm.weight": (d,), "lm_head.weight": (V, d),
            "linear_attn.in_proj_qkv.weight": (cd, d), "linear_attn.in_proj_z.weight": (nv * dv, d),
            "linear_attn.in_proj_b.weight": (nv, d), "linear_attn.in_proj_a.weight": (nv, d),
            "linear_attn.out_proj.weight": (d, nv * dv), "linear_attn.conv1d.weight": (cd, 1, KC),
            "linear_attn.A_log": (nv,), "linear_attn.dt_bias": (nv,), "linear_attn.norm.weight": (dv,),
            "self_attn.q_proj.weight": (nq * hd * (2 if t.get("attn_output_gate", True) else 1), d),
            "self_attn.k_proj.weight": (nkv * hd, d), "self_attn.v_proj.weight": (nkv * hd, d),
            "self_attn.o_proj.weight": (d, nq * hd), "self_attn.q_norm.weight": (hd,), "self_attn.k_norm.weight": (hd,),
            "input_layernorm.weight": (d,), "post_attention_layernorm.weight": (d,),
            "mlp.experts.gate_up_proj": (E, 2 * f, d), "mlp.experts.down_proj": (E, d, f),
            "mlp.shared_expert.gate_proj.weight": (fs, d), "mlp.shared_expert.up_proj.weight": (fs, d),
            "mlp.shared_expert.down_proj.weight": (d, fs), "mlp.gate.weight": (E, d), "mlp.shared_expert_gate.weight": (1, d),
            "fc.weight": (d, 2 * d), "pre_fc_norm_embedding.weight": (d,), "pre_fc_norm_hidden.weight": (d,)}

    def get(self, name: str) -> torch.Tensor:
        key = name
        for pre in ("mtp.layers.0.", "mtp."):
            if key.startswith(pre):
                key = key[len(pre):]
                break
        if key.startswith("layers."):
            key = key.split(".", 2)[2]
        shp = self.shapes[key]
        if len(shp) == 1 or key.endswith(("conv1d.weight",)) and False:
            return torch.zeros(shp, dtype=torch.float16)
        g = torch.Generator(device="cuda").manual_seed(abs(hash(name)) % (2 ** 31))
        return torch.empty(shp, dtype=torch.float16, device="cuda").normal_(0, 0.02, generator=g)


def load_fast(path, **kw):
    """FastMoE for MoE checkpoints (config num_experts), else FastModel."""
    c = json.loads((Path(path) / "config.json").read_text())
    if c.get("text_config", c).get("num_experts"):
        return FastMoE.from_pretrained(path, **kw)
    for k in ("moe_fmt", "prefill_chunk", "moe_cfg", "moe_path", "prefill_chunk_fast", "moe_shared"):
        kw.pop(k, None)
    return FastModel.from_pretrained(path, **kw)
