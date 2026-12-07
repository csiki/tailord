"""OOpS fast decode path for Qwen3.5-style models (GDN + gated attention hybrids) on the RTX 3090 Ti, batch 1.

    from oops.model.fast import FastModel
    fm = FastModel.from_pretrained("models/hf/Qwen3.5-4B-Base", precision="int4", max_len=8192)
    toks = fm.generate(prompt_ids, 128)                 # greedy, CUDA-graph decode
    toks = fm.generate(prompt_ids, 128, mtp=True)       # + MTP self-speculation (greedy-exact)

Precision presets (`PRESETS`, RTN via oops.kernels.quant; int4 = group 128 asymmetric, int8 = per-channel):
    int8     linear int8, lm_head int8          int4     linear int4, lm_head int8
    int4all  linear int4, lm_head int4          fp16     no quantization (fp16)
Embeddings (input gather) stay fp16; norms, conv, A_log, dt_bias unquantized.

Structure
  * `self.ref`: the reference runner (oops.model.OopsModel) in **fp16 with the dequantized weights**, i.e. the
    exact weights the kernels use (the tied lm_head is untied: embed fp16, lm_head = dequant(q)). It serves
    prefill (torch / FLA) and is the correctness reference "at the same quantization".
  * Decode ops are registered in the op registry (oops.model.registry) under impl "triton" (kernels) and "ref"
    (torch, same kernel-native layouts): `fused_linear`, `attn_step`, `gdn_step`. A step program is a flat list
    of `StepOp`s calling `registry.call`, so `with registry.use(gdn_step="ref"): fm.build()` swaps one kernel.
  * Kernel-native state: KV cache [1, KVH, max_len, D] fp16 (shared with the reference prefill), GDN state
    [2, HV, DK, DV] fp32 double buffer + conv ring [RS, C] fp16 (see oops.kernels.step), all positions on GPU.
  * Each step is one CUDA graph; graphs are self-feeding (the next input token, pos, MTP draft and the emitted
    tokens live in device buffers), so many steps are enqueued back to back and read once.
  * Fused weights: GDN in_proj = [qkv | z | b | a] (one GEMV), attention [q|gate , k , v] (one GEMV),
    SwiGLU gate+up (one GEMV, silu*mul epilogue); RMSNorms fused into the GEMV prologues, residual adds into
    the epilogues. Per layer: GDN 4 GEMV + 1 kernel, attention 4 GEMV + 2 kernels.

MTP speculative step (T = 2): verify [x, d] through the main model -> y0, y1; accept iff y0 == d (emits y0, and
y1 if accepted); the MTP head then runs on rows (h0, y0), (h1, y1) (row 1 only matters when accepted) and the
draft is the argmax of row `acc`; GDN rollback is the free double-buffer flip (oops.kernels.step.gdn_step).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from oops.kernels import step as K
from oops.kernels.gemv import gemv
from oops.kernels.quant import QWeight, dequantize, quantize

from . import registry as R
from .layers import GatedAttention, GatedDeltaNet
from .model import ModelConfig, OopsModel
from .state import GDNState, KVCache, ModelState, QKVCache, quant_kv_rows

PRESETS = {
    "int8": dict(linear="int8", lm_head="int8"),
    "int4": dict(linear="int4", lm_head="int8"),
    "int4all": dict(linear="int4", lm_head="int4"),
    "fp16": dict(linear="fp16", lm_head="fp16"),
}
RING_SLOTS = 12  # conv ring slots: >= K-1+T for conv K = 4, T <= 8 (MTP-k verify)
K_MAX = 7        # drafts per MTP-k cycle (verify width T = k + 1 <= 8 = GEMV / attention limit)
T_MAX = K_MAX + 1
ATTN_CFG = dict(fused=False)  # attn_step options (fused=True: last CTA merges the splits; measured slower: serial merge)


# ===================================================================================== registry ops
def _ref_fused_linear(x, qw: QWeight, *, out, norm_w=None, eps=1e-6, gate=None, residual=None, config=None, skip=None):
    """torch reference of oops.kernels.gemv.gemv (fp32 math on the dequantized weights)."""
    h = x.float()
    if norm_w is not None:
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * norm_w.float()
    y = h @ dequantize(qw).t()
    if gate is not None:
        y = F.silu(h @ dequantize(gate).t()) * y
    if residual is not None:
        y = y + residual.float()
    out.copy_(y.to(out.dtype))
    return out


R.register("fused_linear", impl="ref")(_ref_fused_linear)


@R.register("fused_linear", impl="triton")
def _triton_fused_linear(x, qw, *, out, norm_w=None, eps=1e-6, gate=None, residual=None, config=None, skip=None):
    return gemv(x, qw, out=out, norm_w=norm_w, eps=eps, gate=gate, residual=residual, config=config, skip=skip)


R.register("attn_step", impl="triton")(K.attn_step)
R.register("gdn_step", impl="triton")(K.gdn_step)
R.register("gdn_replay", impl="triton_v1")(K.gdn_step_replay)


@R.register("gdn_replay", impl="triton")
def _triton_gdn_replay(*args, **kw):
    """Hoisted-prep replay kernel (1 warp; -27% at T = 4 vs gdn_step_replay). rep <= K_MAX + 1 = 8.
    Few value heads (HWOPT shapes, e.g. HV = 4 -> 32 CTAs): narrower value blocks so the latency-bound kernel spreads
    over more SMs (OOPS_GDN_BV overrides)."""
    if "block_v" not in kw:
        HV = kw.get("HV", 32)
        bv = int(os.environ.get("OOPS_GDN_BV", 0)) or 16   # narrower blocks for few heads measured slower (4 heads:
        # 499 -> 721 us per decode step, hw_rand_opbest_{fix,nogdn}): per-CTA prologue dominates, keep 16
        kw["block_v"] = bv
    return K.gdn_replay2(*args, rmax=K_MAX + 1, **kw)


for _op in ("fused_linear", "attn_step", "gdn_step", "gdn_replay"):  # kernels by default; "ref" for debugging (eager only)
    R.select(_op, "triton")
if os.environ.get("OOPS_GDN_REPLAY"):  # "triton_v1" = the pre-11-06 replay kernel (A/B)
    R.select("gdn_replay", os.environ["OOPS_GDN_REPLAY"])


def _kv_state(L):
    """The reference-runner view of a fast attention layer's cache (prefill writes through it)."""
    if getattr(L, "ks", None) is not None:
        return QKVCache(L.kc, L.vc, L.ks, L.vs)
    return KVCache(L.kc, L.vc)


@R.register("attn_step", impl="ref")
def _ref_attn_step(qg, k, v, pos, k_cache, v_cache, q_norm_w, k_norm_w, inv_freq, *, out, ws=None, eps=1e-6,
                   norm_offset=1.0, **_):
    T, D = qg.shape[0], k_cache.shape[-1]
    KVH = k_cache.shape[1]
    QH = qg.shape[1] // (2 * D)
    p = int(pos[0])
    qq = qg.float().view(1, T, QH, 2 * D)
    q, g = qq[..., :D], qq[..., D:]
    rms = lambda t, w: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * (norm_offset + w.float())  # noqa
    q, kk = rms(q, q_norm_w), rms(k.float().view(1, T, KVH, D), k_norm_w)
    f = (p + torch.arange(T, device=qg.device)).float()[None, :, None] * inv_freq
    e = torch.cat([f, f], -1)
    q, kk = R.lookup("rope", None)(q, kk, e.cos(), e.sin())
    from .ref_ops import _attention
    if k_cache.dtype == torch.int8:
        ks, vs = _.get("k_scale"), _.get("v_scale")
        kq, ksn = quant_kv_rows(kk[0].transpose(0, 1).half())
        vq, vsn = quant_kv_rows(v.view(T, KVH, D).transpose(0, 1).half())
        k_cache[0, :, p:p + T], ks[0, :, p:p + T] = kq, ksn
        v_cache[0, :, p:p + T], vs[0, :, p:p + T] = vq, vsn
        kf = k_cache[:, :, :p + T].float() * ks[:, :, :p + T, None].float()
        vf = v_cache[:, :, :p + T].float() * vs[:, :, :p + T, None].float()
        o = _attention(q, kf, vf, torch.tensor([p], device=qg.device), D ** -0.5)
    else:
        k_cache[0, :, p:p + T] = kk[0].transpose(0, 1).to(k_cache.dtype)
        v_cache[0, :, p:p + T] = v.view(T, KVH, D).transpose(0, 1).to(v_cache.dtype)
        o = _attention(q, k_cache.float(), v_cache.float(), torch.tensor([p], device=qg.device), D ** -0.5)
    out.copy_((o.reshape(T, QH * D) * torch.sigmoid(g.reshape(T, QH * D))).to(out.dtype))
    return out


@R.register("gdn_step", impl="ref")
def _ref_gdn_step(qkv, z, a, b, pos, cur, ring, state, conv_w, A_log, dt_bias, norm_w, *, out, ws=None, HK=16,
                  HV=32, DK=128, DV=128, eps=1e-6, **_):
    T, RS, KC = qkv.shape[0], ring.shape[0], conv_w.shape[1]
    t, c = int(pos[0]), int(cur[0])
    S = state[c].clone()
    nk = HK * DK
    for j in range(T):
        hist = torch.stack([ring[(t + j - (KC - 1) + i) % RS] if t + j - (KC - 1) + i < t else
                            qkv[t + j - (KC - 1) + i - t] for i in range(KC - 1)] + [qkv[j]], -1).float()
        x = F.silu((hist * conv_w.float()).sum(-1))
        q = F.normalize(x[:nk].view(HK, DK), dim=-1, eps=1e-6) * DK ** -0.5
        k = F.normalize(x[nk:2 * nk].view(HK, DK), dim=-1, eps=1e-6)
        q, k = q.repeat_interleave(HV // HK, 0), k.repeat_interleave(HV // HK, 0)
        v = x[2 * nk:].view(HV, DV)
        g = torch.exp(-A_log.float().exp() * F.softplus(a[j].float() + dt_bias.float()))
        beta = torch.sigmoid(b[j].float())
        S = S * g[:, None, None]
        delta = (v - (S * k[:, :, None]).sum(1)) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        o = (S * q[:, :, None]).sum(1)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps) * norm_w.float() * F.silu(z[j].float().view(HV, DV))
        out[j] = o.reshape(-1).to(out.dtype)
        state[c if (T == 1 or j == 0) else 1 - c] = S
    for j in range(T):
        ring[(t + j) % RS] = qkv[j]
    return out


# ===================================================================================== model
@dataclass
class StepOp:
    name: str          # e.g. "L3.gdn"
    kind: str          # gemv | attn | gdn | embed | lm_head | argmax | misc
    fn: Callable
    bytes_fn: Callable = lambda ctx: 0.0  # DRAM bytes at SOL (weights + cache/state) for context ctx
    layer: int = -1


def load_draft_rank(path) -> list[int]:
    """Ranked draft vocabulary: a text file with one token id per line (most frequent first; '#' comments) or a
    JSON list / {"ids": [...]} (scripts/build_draft_vocab.py)."""
    p = Path(path)
    txt = p.read_text()
    if p.suffix == ".json":
        obj = json.loads(txt)
        return [int(t) for t in (obj["ids"] if isinstance(obj, dict) else obj)]
    return [int(ln.split()[0]) for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]


class AdaptiveK:
    """Draft length per chunk of cycles, maximising expected tokens per second.

    E(k) = 1 + sum_{j<=k} prod_{i<=j} p_i with p_i = P(draft i accepted | drafts < i accepted), estimated from
    decayed per-position counts (a position only gets counts when it was verified); cost(k) = measured GPU ms per
    cycle of width k (EMA), unmeasured widths extrapolated linearly from the measured ones. Every `explore`-th
    decision tries k + 1 so that positions beyond the current width keep fresh estimates. (The idea follows
    the adaptive draft length of feveromo/recipes-qwen3.8-27b-5070ti; this is an independent, simpler
    re-implementation: decisions are per chunk because the host only syncs between chunks.)"""

    def __init__(self, k_max: int = 5, prior=(0.8, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5), weight: float = 4.0,
                 gamma: float = 0.9, explore: int = 6, cost_slope: float = 0.04):
        self.k_max, self.gamma, self.explore, self.slope = k_max, gamma, explore, cost_slope
        self.n = [weight] * K_MAX
        self.a = [weight * p for p in prior[:K_MAX]]
        self.cost: dict[int, float] = {}
        self.t = 0
        self.k_last = min(3, k_max)

    def p(self):
        return [a / n if n > 0 else 0.0 for a, n in zip(self.a, self.n)]

    def expect(self, k: int) -> float:
        e, pr = 1.0, 1.0
        for p in self.p()[:k]:
            pr *= p
            e += pr
        return e

    def cost_of(self, k: int) -> float:
        if k in self.cost:
            return self.cost[k]
        if not self.cost:
            return 1.0 + self.slope * k
        ks = sorted(self.cost)
        if len(ks) >= 2:  # linear in k through the two nearest measured widths (never decreasing)
            k0, k1 = sorted(ks, key=lambda x: abs(x - k))[:2]
            k0, k1 = min(k0, k1), max(k0, k1)
            sl = max((self.cost[k1] - self.cost[k0]) / (k1 - k0), 0.0)
            return max(self.cost[k0] + sl * (k - k0), 1e-6)
        k0 = ks[0]
        return self.cost[k0] * (1.0 + self.slope * (k - k0))

    def choose(self) -> int:
        self.t += 1
        best = max(range(1, self.k_max + 1), key=lambda k: self.expect(k) / self.cost_of(k))
        if self.explore and self.t % self.explore == 0 and best < self.k_max:
            best += 1
        self.k_last = best
        return best

    def observe(self, k: int, cycles: int, gpu_ms: float, verified, accepted):
        g = self.gamma
        for j in range(min(k, K_MAX)):
            if verified[j]:
                self.n[j] = self.n[j] * g + verified[j]
                self.a[j] = self.a[j] * g + accepted[j]
        c = gpu_ms / max(cycles, 1)
        self.cost[k] = c if k not in self.cost else 0.7 * self.cost[k] + 0.3 * c


@dataclass
class _Layer:
    kind: str                          # "gdn" | "attn"
    n1: torch.Tensor | None = None     # fused-norm gains (offset + w), fp16
    n2: torch.Tensor | None = None
    w_in: QWeight | None = None        # gdn [qkv|z|b|a] / attn [q|k|v]
    w_out: QWeight | None = None
    w_up: QWeight | None = None
    w_gate: QWeight | None = None
    w_down: QWeight | None = None
    mixer: object = None               # the reference module (norm weights, conv, A_log, ...)
    kc: torch.Tensor | None = None
    vc: torch.Tensor | None = None
    ring: torch.Tensor | None = None
    S: torch.Tensor | None = None
    ws: object = None



def _prefill_mode(v: str | None) -> str:
    """prefill kwarg / env OOPS_PREFILL -> "ref" (default) | "fast" (oops.model.prefill_fast)."""
    v = v or os.environ.get("OOPS_PREFILL", "ref") or "ref"
    if v not in ("ref", "fast"):
        raise ValueError(f"prefill {v!r} (ref | fast)")
    return v


class FastModel:
    def __init__(self, ref: OopsModel, precision: str = "int4", max_len: int = 4096, group: int = 128,
                 sym: bool = False, mtp: bool = True, draft_vocab: int | None = None, qckpt: str | Path | None = None,
                 draft_rank: str | Path | None = None, draft_top: int = 16384, draft_ctx: int = 8192,
                 head: str | None = None, prefill: str | None = None):
        # prefill: "ref" (default) or "fast" (env OOPS_PREFILL): prefill / MTP prefill under oops.model.prefill_fast's
        # ops (flash attention; QTensor linears as quantized GEMMs). The fp16 reference GEMMs are cuBLAS either way.
        self.prefill_mode = _prefill_mode(prefill)
        # qckpt: a prequantized checkpoint (oops.model.qckpt, e.g. GPTQ / mixed int4-int8); its weights replace
        # the RTN quantization of the same keys, keys it lacks fall back to the preset's RTN.
        from .qckpt import load_qckpt
        self.qck = load_qckpt(qckpt, ref.device) if qckpt else {}
        if precision not in PRESETS:
            raise ValueError(f"precision {precision!r} not in {list(PRESETS)}")
        self.ref, self.precision, self.max_len = ref, precision, max_len
        self.fmt = PRESETS[precision]
        # Adaptive-k ceiling: int8 linears double the per-draft weight bytes of the verify GEMV, and positions 4-5
        # are accepted too rarely to pay for that (4B int8 @4k: fixed MTP-3 479 tok/s vs auto over 1..5 461).
        # (11-06 long re-measure, 8 ctx x 512: k4 within +-1% of k3, auto <= 4/5 -2..6% at T = 1 -> cap stays 3)
        self.auto_k_max = int(os.environ.get("OOPS_AUTO_KMAX", 0)) or (3 if precision == "int8" else K_MAX)
        self.group, self.sym = group, sym
        self.cfg = ref.cfg
        self.dev = ref.device
        self.has_mtp = mtp and ref.mtp_head is not None
        # MTP drafts only over token ids < draft_vocab (BPE ids are ordered by merge rank ~ frequency): the
        # draft head reads draft_vocab/V of the lm_head bytes. Verification still uses the full head -> exact.
        self.draft_vocab = min(draft_vocab or ref.spec.vocab, ref.spec.vocab)
        self.spec = ref.spec
        self.draft_rank, self.draft_top, self.draft_ctx = draft_rank, draft_top, draft_ctx
        self._quantize_all()
        if self.has_mtp:
            self._setup_draft_head()
            self.head_name = (f"rank:{draft_rank}:{draft_top}:{draft_ctx}" if draft_rank else
                              f"prefix:{self.draft_vocab}")
        self._alloc()
        self.graphs: dict = {}
        self.programs: dict = {}
        self.gemv_cfg: dict = self._load_tuning()
        self.attn_cfg: dict = dict(ATTN_CFG)
        self._init_head(head)

    # ------------------------------------------------------------------------------- construction
    @classmethod
    def from_pretrained(cls, path, precision="int4", max_len=4096, device="cuda", mtp=True, **kw) -> "FastModel":
        hf_cfg = json.loads((Path(path) / "config.json").read_text())
        cfg = ModelConfig.from_hf(hf_cfg, None, dtype=torch.float16)
        ref = OopsModel.from_pretrained(path, device=device, cfg=cfg, load_mtp=mtp)
        return cls(ref, precision, max_len, mtp=mtp, **kw)

    def _q(self, ws: list[torch.Tensor], fmt: str | None = None, key: str | None = None) -> QWeight:
        """Quantize the row-concatenation of ws (or take `key` from the prequantized checkpoint), write the
        dequantized rows back into the reference params."""
        fmt = fmt or self.fmt["linear"]
        w = torch.cat([p.data for p in ws], 0) if len(ws) > 1 else ws[0].data
        CH = 16384  # rows per chunk (quantization is row-independent): bounds the fp32 temporaries
        if key is not None and key in self.qck:
            qw = self.qck.pop(key)
            assert (qw.N, qw.K) == tuple(w.shape), (key, qw.N, qw.K, tuple(w.shape))
            fmt = qw.fmt
        else:
            parts = [quantize(w[r:r + CH], fmt, group=self.group, sym=self.sym) for r in range(0, w.shape[0], CH)]
            qw = parts[0] if len(parts) == 1 else QWeight(
                fmt, w.shape[0], w.shape[1], torch.cat([q.data for q in parts]),
                scale=torch.cat([q.scale for q in parts]) if parts[0].scale is not None else None,
                sz=torch.cat([q.sz for q in parts]) if parts[0].sz is not None else None, group=parts[0].group,
                sym=parts[0].sym)
            del parts
        del w
        dst = [(p, o) for p, o in zip(ws, [0] + list(torch.tensor([p.shape[0] for p in ws]).cumsum(0)[:-1].tolist()))]
        for r in range(0, qw.N, CH):
            sub = QWeight(fmt, min(CH, qw.N - r), qw.K, qw.data[r:r + CH],
                          scale=qw.scale[r:r + CH] if qw.scale is not None else None,
                          sz=qw.sz[r:r + CH] if qw.sz is not None else None, group=qw.group, sym=qw.sym)
            dq = dequantize(sub).to(ws[0].dtype)
            for p, o in dst:  # rows [r, r+CH) of the concatenation that fall into p
                a, b = max(r, o), min(r + dq.shape[0], o + p.shape[0])
                if a < b:
                    p.data[a - o:b - o].copy_(dq[a - r:b - r])
            del dq
        return qw

    def _gain(self, norm):
        return (self.cfg.norm_offset + norm.weight.float()).half().contiguous()

    def _layer(self, blk, pre: str = "") -> _Layer:
        """pre: checkpoint key prefix of this block ("layers.<i>." / "mtp."); keys <pre>{in,out,up,gate,down}."""
        m = blk.mixer
        if isinstance(m, GatedDeltaNet):
            L = _Layer("gdn", w_in=self._q([m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a], key=pre + "in"),
                       w_out=self._q([m.out_proj], key=pre + "out"), mixer=m)
        elif isinstance(m, GatedAttention):
            L = _Layer("attn", w_in=self._q([m.q_proj, m.k_proj, m.v_proj], key=pre + "in"),
                       w_out=self._q([m.o_proj], key=pre + "out"), mixer=m)
        else:
            raise NotImplementedError(type(m))
        L.n1, L.n2 = self._gain(blk.norm1), self._gain(blk.norm2)
        f = blk.ffn
        L.w_up, L.w_gate = self._q([f.up], key=pre + "up"), self._q([f.gate], key=pre + "gate")
        L.w_down = self._q([f.down], key=pre + "down")
        assert L.w_up.fmt == L.w_gate.fmt, "fused gate+up GEMV needs one format"
        return L

    @torch.no_grad()
    def _quantize_all(self):
        ref = self.ref
        if "norms" in self.qck:  # AWQ-style input scaling folded into the RMSNorm gains (and up rows)
            sd = dict(ref.named_parameters())
            for k, v in self.qck.pop("norms").items():
                sd[k].data.copy_(v.to(sd[k].dtype))
        self.layers = [self._layer(b, f"layers.{i}.") for i, b in enumerate(ref.layers)]
        self.emb = ref.embed.data.half().contiguous()          # input gather table (unquantized)
        head = torch.nn.Parameter(ref.lm_head.data.clone(), requires_grad=False)
        self.w_lm = self._q([head], self.fmt["lm_head"], key="lm_head")
        ref.lm_head = head                                      # untie: ref uses the dequantized head
        self.n_final = self._gain(ref.norm)
        if self.has_mtp:
            mh = ref.mtp_head
            self.w_fc = self._q([mh.fc], key="mtp.fc")
            self.mtp_layer = self._layer(mh.block, "mtp.")
            self.n_mtp = self._gain(mh.norm)
            self.w_mtp_h = mh.norm_hidden.weight.data.half().contiguous()
            self.w_mtp_e = mh.norm_emb.weight.data.half().contiguous()
            self.w_final = ref.norm.weight.data.half().contiguous()
            # chained MTP steps (draft i >= 2): hidden input = the MTP block's residual output normalised with the
            # *main model's* final norm (as if it were a main-model residual). Measured (4 FineWeb contexts, k=5,
            # P(accept) at draft 1..5): final norm .86/.64/.42/.40/.35; mtp.norm (the vLLM / EAGLE convention)
            # .86/.55/.45/.33/.07; no gain .88/.33/.14/0
            self.w_mtp_norm = ref.norm.weight.data.half().contiguous()
        assert not self.qck, f"unused checkpoint keys: {list(self.qck)[:8]}"
        torch.cuda.empty_cache()

    def _alloc_layer(self, L: _Layer, T: int):
        dev = self.dev
        m = L.mixer
        if L.kind == "attn":
            if getattr(self, "kv_fmt", "fp16") == "int8":  # int8 KV + per-(head, token) fp16 absmax scales
                L.kc = torch.zeros(1, m.n_kv, self.max_len, m.d_h, dtype=torch.int8, device=dev)
                L.ks = torch.zeros(1, m.n_kv, self.max_len, dtype=torch.float16, device=dev)
                L.vs = torch.zeros_like(L.ks)
            else:
                L.kc = torch.zeros(1, m.n_kv, self.max_len, m.d_h, dtype=torch.float16, device=dev)
                L.ks = L.vs = None
            L.vc = torch.zeros_like(L.kc)
            ws = K.AttnStepWorkspace(T_MAX, m.n_h, m.d_h, K.attn_nsplit(self.max_len, m.n_kv), dev)
            L.ws = {t: ws for t in range(1, T_MAX + 1)}  # one workspace serves every width
            L.qnw, L.knw = m.q_norm.weight.data.half().contiguous(), m.k_norm.weight.data.half().contiguous()
        else:
            L.ring = torch.zeros(RING_SLOTS, m.conv_dim, dtype=torch.float16, device=dev)
            L.S = torch.zeros(2, m.n_v, m.d_k, m.d_v, dtype=torch.float32, device=dev)
            L.pr = torch.zeros(K.PR_SLOTS, K.pr_width(m.n_k, m.n_v, m.d_k, m.d_v), dtype=torch.float32, device=dev)
            L.ws = K.GdnStepWorkspace(m.n_v, m.d_v, dev, T=T_MAX)
            L.cw = m.conv_w.data.half().contiguous()
            L.alog = m.A_log.data.float().contiguous()
            L.dtb = m.dt_bias.data.float().contiguous()
            L.nw = m.norm_w.data.float().contiguous()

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
        f = max(L.w_up.N for L in self.layers)
        z = lambda *sh, dt=torch.float16: torch.zeros(*sh, dtype=dt, device=dev)  # noqa: E731
        TM = T_MAX
        # mixer output: widest of attention (n_h * d_h) and GDN (n_v * d_v); was max(attn, 4096), which overflowed for
        # GDN n_v >= 48 (HWOPT 2026-11-20)
        ow_ = max([att.n_h * att.d_h, 4096] + [L.mixer.n_v * L.mixer.d_v for L in self.layers if L.kind == "gdn"])
        self.h, self.proj, self.o, self.act = z(TM, d), z(TM, widest_in), z(TM, ow_), z(TM, f)
        self.logits = z(TM, s.vocab)
        self.hm, self.mtp_in = z(TM, d), z(TM, 2 * d)
        self.tok = z(TM, dt=torch.long)           # [pending token, drafts...]
        self.mtok = z(TM, dt=torch.long)          # verify outputs y_0..y_k (MTP catch-up tokens)
        self.acc = z(1, dt=torch.int32)
        self.pos = z(1, dt=torch.int32)
        self.cur = z(1, dt=torch.int32)
        self.rep = z(1, dt=torch.int32)           # GDN tokens to replay (replay rollback)
        self.mpos = z(1, dt=torch.int32)          # MTP chain position
        self.seed = z(1, dt=torch.int32)
        self.invt = torch.ones(1, dtype=torch.float32, device=dev)
        self.stats = z(40, dt=torch.long)         # see oops.kernels.step._verify_k_kernel
        self.nv = z(1, dt=torch.int32)            # valid drafts of the pending verify
        self.stop = z(1, dt=torch.int32)          # confidence cut-off hit in this cycle's chain
        self.pmin = z(1, dt=torch.float32)        # draft-confidence cut-off (0 = off)
        # per-draft drafter probabilities (env OOPS_DPROB=1, read at graph build): per-cycle verify-width policy
        # (generate_spec k="adaptw") and acceptance-calibration traces; off = the original graphs
        self.dprob = z(T_MAX + 1, dt=torch.float32) if os.environ.get("OOPS_DPROB") == "1" else None
        self.outbuf = z(1 << 16, dt=torch.long)
        self.nout = z(1, dt=torch.int32)
        self.am = {t: K.ArgmaxWorkspace(t, s.vocab, dev) for t in range(1, TM + 1)}
        self.am_draft = K.ArgmaxWorkspace(2, self.draft_vocab, dev)
        if self.has_mtp:
            self.logits_d = z(1, self.w_d.N)
            self.am_d = K.ArgmaxWorkspace(1, self.w_d.N, dev)

    # ------------------------------------------------------------------------------- step programs
    def _layer_ops(self, i: int, L: _Layer, h: torch.Tensor, T: int, pos: torch.Tensor | None = None,
                   replay: bool = False, part: str = "all", skip=None) -> list[StepOp]:
        """Ops of one block on residual rows h [T, d] (updated in place). pos: attention position buffer
        (default self.pos); replay: GDN with rollback by replay (MTP-k path) instead of the double buffer;
        part: "all" | "mix" (in_proj + mixer only) | "rest" (out_proj + FFN, mixer output already in self.o)."""
        ops, c, eps, off = [], R.call, self.cfg.eps, self.cfg.norm_offset
        m = L.mixer
        pos = self.pos if pos is None else pos
        proj, o, act = self.proj[:T], self.o[:T], self.act[:T]
        if part in ("all", "mix"):
            ops.append(self._gemv(f"L{i}.in_proj", "gemv", h, L.w_in, proj[:, :L.w_in.N], i, norm_w=L.n1, skip=skip))
        if L.kind == "gdn":
            nqkv, nz = m.conv_dim, m.n_v * m.d_v
            ow = o[:, :nz]
            if part in ("all", "mix"):
                sb = m.n_v * m.d_k * m.d_v * 4
                args = (proj[:, :nqkv], proj[:, nqkv:nqkv + nz], proj[:, nqkv + nz + m.n_v:nqkv + nz + 2 * m.n_v],
                        proj[:, nqkv + nz:nqkv + nz + m.n_v])
                kw = dict(out=ow, ws=L.ws, HK=m.n_k, HV=m.n_v, DK=m.d_k, DV=m.d_v, eps=eps)
                if replay:
                    gdn_bytes = (lambda ctx, sb=sb: 2.0 * sb)  # state read once, written once
                    ops.append(StepOp(f"L{i}.gdn", "gdn", lambda: c(
                        "gdn_replay", *args, pos, self.rep, L.ring, L.pr, L.S, L.cw, L.alog, L.dtb, L.nw, **kw),
                        gdn_bytes, i))
                else:
                    gdn_bytes = (lambda ctx, T=T, sb=sb: sb * (1 + T))  # read once, write T times (rollback buffer)
                    ops.append(StepOp(f"L{i}.gdn", "gdn", lambda: c(
                        "gdn_step", *args, pos, self.cur, L.ring, L.S, L.cw, L.alog, L.dtb, L.nw, **kw), gdn_bytes, i))
        else:
            nq, nkv = m.n_h * m.d_h * 2, m.n_kv * m.d_h
            ow = o[:, :m.n_h * m.d_h]
            if part in ("all", "mix"):
                i8 = L.ks is not None
                kvb = (lambda ctx, m=m, i8=i8: 2.0 * m.n_kv * (m.d_h * (1 if i8 else 2) + (2 if i8 else 0)) * ctx)
                skw = dict(k_scale=L.ks, v_scale=L.vs) if i8 else {}
                ops.append(StepOp(f"L{i}.attn", "attn", lambda: c(
                    "attn_step", proj[:, :nq], proj[:, nq:nq + nkv], proj[:, nq + nkv:nq + 2 * nkv], pos, L.kc, L.vc,
                    L.qnw, L.knw, self.inv_freq, out=ow, ws=L.ws[T], eps=eps, norm_offset=off,
                    **self.attn_cfg, **skw, **({"skip": skip} if skip is not None else {})), kvb, i))
        if part in ("all", "rest"):
            ops.append(self._gemv(f"L{i}.out_proj", "gemv", ow, L.w_out, h, i, residual=h, skip=skip))
            ops.append(self._gemv(f"L{i}.gate_up", "gemv", h, L.w_up, act, i, gate=L.w_gate, norm_w=L.n2, skip=skip))
            ops.append(self._gemv(f"L{i}.down", "gemv", act, L.w_down, h, i, residual=h, skip=skip))
        return ops

    # ------------------------------------------------------------------------------- output layer
    # head="pruned" (or env OOPS_HEAD=pruned): exact bound-pruned lm_head (oops.kernels.head_pruned,
    # docs/head_pruned.md): int4+int2 proxy GEMVs + rigorous per-row bound + exact recompute of the candidate rows
    # with the head GEMV's own arithmetic; the argmax / Gumbel sample is bit-identical to the full head. Default "full".
    PRUNED_TUNE_FILE = Path(__file__).resolve().parents[2] / "data" / "tuning" / "head_pruned_gemv.json"

    def _init_head(self, head: str | None = None):
        self.head_mode = head or os.environ.get("OOPS_HEAD", "full")
        if self.head_mode not in ("full", "pruned"):
            raise ValueError(f"head {self.head_mode!r}")
        self.phead = None
        if self.head_mode == "pruned" and getattr(self, "_phead_obj", None) is not None:
            self.phead = self._phead_obj
        elif self.head_mode == "pruned":
            from oops.kernels.head_pruned import PrunedHead
            try:
                ptun = json.loads(self.PRUNED_TUNE_FILE.read_text())
            except (OSError, ValueError):
                ptun = {}
            self.phead = PrunedHead(self.w_lm, self.n_final, self.cfg.eps, T_max=T_MAX,
                                    spec=os.environ.get("OOPS_HEAD_PROXY", "int4g256+int2g256"),
                                    gemv_cfg={**self.gemv_cfg, **ptun}, device=self.dev)
            self._phead_obj = self.phead
            torch.cuda.empty_cache()

    def set_head(self, head: str):
        """Switch the main lm_head between "full" and "pruned" (drops the captured graphs)."""
        if head != self.head_mode:
            self._init_head(head)
            self.graphs, self.programs = {}, {}

    def _head_ops(self, T: int, h: torch.Tensor, sample: bool = False, pos_off: int = 1) -> list[StepOp]:
        """Main-model lm_head of rows h [T, d] -> self.logits[:T] (full GEMV, or the exact pruned head)."""
        nL = len(self.layers)
        if self.phead is None:
            return [self._gemv("lm_head", "lm_head", h, self.w_lm, self.logits[:T], nL, norm_w=self.n_final)]
        ph = self.phead
        nb = float(ph.proxy_bytes())
        return [StepOp("lm_head", "lm_head", lambda: ph.run(h, self.logits[:T], pos=self.pos, pos_off=pos_off,
                                                           seed=self.seed, invt=self.invt, sample=sample),
                       lambda ctx: nb, nL)]

    def _w_draft(self) -> QWeight:
        q, V = self.w_lm, self.draft_vocab
        if V == q.N:
            return q
        return QWeight(q.fmt, V, q.K, q.data[:V], scale=q.scale[:V] if q.scale is not None else None,
                       sz=q.sz[:V] if q.sz is not None else None, group=q.group, sym=q.sym)

    def _gemv(self, name, kind, x, qw: QWeight, out, layer, gate=None, norm_w=None, residual=None, skip=None) -> StepOp:
        """A fused GEMV op; its kernel config comes from the tuning table (self.gemv_cfg) at build time."""
        key = f"{qw.fmt}|g{qw.group}|N{qw.N}|K{qw.K}|B{x.shape[0]}|gate{int(gate is not None)}|" \
              f"norm{int(norm_w is not None)}|res{int(residual is not None)}"
        eps = self.cfg.eps

        cfg0 = self.gemv_cfg.get(key)
        if qw.fmt == "int8" and getattr(self, "int8_mma_safe", False) and kind != "lm_head":
            # (lm_heads excluded: measured finite with ACC16 on real final states, 35B and 27B, 800 calls each)
            # int8 weights stay unscaled (|q| <= 127) until the epilogue, so fp16 accumulation overflows on large
            # activations: ACC16 tensor-core configs (tuned for speed) gave inf in the 27B mix at L59.in_proj
            # (|x'| 63, found 2026-11-05), and the CUDA-core dot sums 4 fp16 products (inf above |x| ~129).
            # -> fp32-accumulating tensor-core path. Opt-in per model (FastDense); the certified 4B / 35B int8
            # numerics are unchanged.
            if not (cfg0 or {}).get("MMA"):
                from oops.kernels.gemv import default_config as _dc
                cfg0 = dict(_dc("int8", qw.N, qw.K, 8, rmsnorm=norm_w is not None))
                assert cfg0.get("MMA"), cfg0
            elif cfg0.get("ACC16"):
                cfg0 = {**cfg0, "ACC16": 0}

        def fn(cfg=None):
            kw = {"skip": skip} if skip is not None else {}
            return R.call("fused_linear", x, qw, out=out, norm_w=norm_w, eps=eps, gate=gate, residual=residual,
                          config=cfg if cfg is not None else cfg0, **kw)
        nb = float(qw.nbytes() + (gate.nbytes() if gate is not None else 0))
        op = StepOp(name, kind, fn, lambda ctx: nb, layer)
        op.key, op.qw = key, qw
        return op

    def program(self, T: int, mtp: bool) -> list[StepOp]:
        """T = 1: plain greedy decode step. T = 2 with mtp: verify [pending, draft] + MTP draft."""
        assert T == 1 and not mtp or T == 2 and mtp
        h, eps = self.h[:T], self.cfg.eps
        nL = len(self.layers)
        ops = [StepOp("embed", "embed", lambda: torch.index_select(self.emb, 0, self.tok[:T], out=h),
                      lambda ctx: 2.0 * T * self.spec.d_model)]
        for i, L in enumerate(self.layers):
            ops += self._layer_ops(i, L, h, T)
        ops += self._head_ops(T, h)
        am = self.am[T]
        ops.append(StepOp("argmax", "argmax", lambda: K.argmax_partial(self.logits[:T], am), layer=nL))
        if not mtp:
            ops.append(StepOp("finalize", "misc", lambda: K.decode_finalize(am, self.tok, self.pos, self.outbuf,
                                                                            self.nout), layer=nL))
            return ops
        ops.append(StepOp("accept", "misc", lambda: K.verify_accept(am, self.tok, self.mtok, self.acc, self.outbuf,
                                                                    self.nout), layer=nL))
        hm = self.hm[:T]
        ops.append(StepOp("mtp.prep", "misc", lambda: K.mtp_prep(h, self.mtok, self.emb, self.w_final, self.w_mtp_h,
                                                                 self.w_mtp_e, out=self.mtp_in[:T], eps=eps,
                                                                 offset=self.cfg.norm_offset), layer=nL + 1))
        ops.append(self._gemv("mtp.fc", "gemv", self.mtp_in[:T], self.w_fc, hm, nL + 1))
        ops += [StepOp("mtp." + o.name.split(".", 1)[1], o.kind, o.fn, o.bytes_fn, nL + 1)
                for o in self._layer_ops(nL + 1, self.mtp_layer, hm, T)]
        Vd = self.draft_vocab
        ops.append(self._gemv("mtp.lm_head", "lm_head", hm, self._w_draft(), self.logits[:T, :Vd], nL + 1,
                              norm_w=self.n_mtp))
        amd = self.am_draft
        ops.append(StepOp("mtp.argmax", "argmax", lambda: K.argmax_partial(self.logits[:T, :Vd], amd), layer=nL + 1))
        ops.append(StepOp("mtp.finalize", "misc", lambda: K.spec_finalize(amd, self.tok, self.mtok, self.acc, self.pos,
                                                                          self.cur, self.stats), layer=nL + 1))
        return ops

    def _snapshot(self, light: bool = False):
        return [t.clone() for t in self._mutable(light)], light

    def _mutable(self, light: bool = False):
        """State the step graphs mutate. light: without the KV caches (steps only write cache rows >= pos, which
        are rewritten before they are read) - enough to undo warmup replays of a step program."""
        ts = [self.h, self.tok, self.mtok, self.acc, self.pos, self.cur, self.stats, self.nout, self.rep, self.mpos,
              self.nv, self.stop]
        for L in self.layers + ([self.mtp_layer] if self.has_mtp else []):
            if L.kind == "attn":
                ts += [] if light else [L.kc, L.vc] + ([L.ks, L.vs] if getattr(L, "ks", None) is not None else [])
            else:
                ts += [L.ring, L.S, L.pr]
        if getattr(self, "qd", None) is not None:  # speculative-sampling drafts' q (kept last: older snapshots are shorter)
            ts += [self.qd, self.qbuf]
        return ts

    def _restore(self, snap):
        snap, light = snap
        for t, s in zip(self._mutable(light), snap):
            t.copy_(s)

    @torch.no_grad()
    def build(self, graphs: bool = True):
        """Compile + capture the step graphs (state is saved and restored around the warmup)."""
        snap = self._snapshot()
        self.programs = {"decode": self.program(1, False)}
        if self.has_mtp:
            self.programs["spec"] = self.program(2, True)
        self.graphs = {}
        for name, prog in self.programs.items():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    for op in prog:
                        op.fn()
            torch.cuda.current_stream().wait_stream(s)
            self._restore(snap)
            if graphs:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for op in prog:
                        op.fn()
                self.graphs[name] = g
        self._restore(snap)
        torch.cuda.synchronize()

    def run(self, name: str):
        if self.graphs:
            self.graphs[name].replay()
        else:
            for op in self.programs[name]:
                op.fn()

    # ------------------------------------------------------------------------------- prefill / generate
    @torch.no_grad()
    def prefill(self, ids: list[int] | torch.Tensor, mtp: bool = False, temperature: float = 0.0, seed: int = 0) -> int:
        """Run the prompt through the reference path (torch/FLA, dequantized weights), move the state into the
        kernel layouts. Returns the first generated token (also stored as the pending token)."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.dev).view(1, -1)
        if getattr(self.ref, "vocab_map", None) is not None:
            ids = self.ref.vocab_map[ids]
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
        if getattr(self, "prefill_mode", "ref") == "fast":
            from .prefill_fast import fast_ops
            with fast_ops():
                out = self.ref(ids, st, logits="last")
        else:
            out = self.ref(ids, st, logits="last")
        x0 = int(out.logits[0, -1].argmax())
        for L, s in zip(self.layers, layers):
            if L.kind == "gdn":
                L.S[0].copy_(s.ssm[0])
                L.ring.copy_(K.ring_from_hf(s.conv[0], n, RING_SLOTS))
        self.cur.zero_()
        self.rep.zero_()
        self.nv.fill_(1)  # the prefill's MTP draft
        self.stop.zero_()
        self.pos.fill_(n)
        self.nout.zero_()
        self.stats.zero_()
        if temperature > 0:  # Gumbel-max with the kernels' noise g(seed, position, id): exact sample at position n
            self.seed.fill_(int(seed))
            self.invt.fill_(1.0 / temperature)
            V = out.logits.shape[-1]
            ar = torch.arange(V, device=self.dev)
            x0 = int((out.logits[0, -1].float() / temperature + K.gumbel_torch(seed, torch.full_like(ar, n), ar)).argmax())
        self.tok[0] = x0
        if mtp:
            L = self.mtp_layer
            mst = ModelState([_kv_state(L)], torch.zeros(1, dtype=torch.long, device=self.dev), self.max_len)
            nxt = torch.cat([ids[:, 1:], torch.tensor([[x0]], device=self.dev)], 1)
            if getattr(self, "prefill_mode", "ref") == "fast":
                from .prefill_fast import fast_ops
                with fast_ops():
                    d = self.ref.mtp(out.hidden, nxt, mst, logits="last")
            else:
                d = self.ref.mtp(out.hidden, nxt, mst, logits="last")
            dl = d.logits[0, -1].float()
            if temperature > 0:
                ar = torch.arange(dl.shape[0], device=self.dev)
                dl = dl / temperature + K.gumbel_torch(seed, torch.full_like(ar, n + 1), ar)
            self.tok[1] = dl.argmax()
        if self.has_mtp and self.draft_rank:
            self.draft_context(ids[0].tolist() + [x0], reset=True)
        del out
        return x0

    @torch.no_grad()
    def generate(self, ids, n_new: int, mtp: bool = False, stop_ids=(), stop_fn=None, chunk: int = 16) -> list[int]:
        """Greedy decode of n_new tokens (fewer if a stop token / stop_fn(tokens) hits). Returns new tokens."""
        if "decode" not in self.graphs:
            self.build()
        mtp = mtp and self.has_mtp
        x0 = self.prefill(ids, mtp=mtp)
        toks = [x0]
        stop_ids = set(stop_ids)
        name = "spec" if mtp else "decode"
        n_prompt = int(self.pos[0])
        while len(toks) < n_new and not (stop_ids & set(toks)) and not (stop_fn and stop_fn(toks)):
            # each step emits >= 1 token: never run more steps than needed, keep 2 slots of KV headroom
            k = min(chunk, n_new - len(toks), (self.max_len - 2 - int(self.pos[0])) // (2 if mtp else 1))
            if k <= 0:
                break
            for _ in range(k):
                self.run(name)
            nout = int(self.nout[0])
            toks = [x0] + self.outbuf[:nout].tolist()
        toks = toks[:n_new]
        for i, t in enumerate(toks):
            if t in stop_ids:
                toks = toks[:i + 1]
                break
        self.last_stats = dict(prompt=n_prompt, steps=int(self.stats[0]), accepted=int(self.stats[1]))
        return toks

    # ------------------------------------------------------------------------------- MTP-k speculation
    # Cycle (one CUDA graph per (kv, kd, sample)): verify [y, d_1..d_kv] (T = kv + 1) through the main model with
    # GDN rollback by replay -> accept the longest matching prefix a (emit y_0..y_a) -> MTP catch-up over the T
    # verified rows (writes the MTP KV of every row; only row a continues: gather) -> draft d_1 from row a ->
    # kd - 1 autoregressive MTP steps (hidden = the MTP's own normed output, token = previous draft) -> next cycle.
    # The drafter's lm_head is the reduced draft head (self.w_d, ids self.d_idmap); verification is full-vocab.
    @staticmethod
    def _rows(qw: QWeight, idx: torch.Tensor) -> QWeight:
        return QWeight(qw.fmt, idx.numel(), qw.K, qw.data.index_select(0, idx).contiguous(),
                       scale=qw.scale.index_select(0, idx).contiguous() if qw.scale is not None else None,
                       sz=qw.sz.index_select(0, idx).contiguous() if qw.sz is not None else None, group=qw.group,
                       sym=qw.sym)

    def _setup_draft_head(self):
        """Draft lm_head: ranked mode (draft_rank = file of token ids, most frequent first): rows = top draft_top
        ids + draft_ctx context slots (initially the next-ranked ids, replaced by ids seen in the context);
        otherwise the id prefix [0, draft_vocab) (legacy)."""
        V = self.spec.vocab
        if not self.draft_rank:
            self.w_d, self.d_idmap = self._w_draft(), None
            return
        ranked = load_draft_rank(self.draft_rank)
        ranked = [t for t in ranked if 0 <= t < V]
        seen = set(ranked)
        ranked += [t for t in range(V) if t not in seen]  # complete the ranking (unseen ids last)
        nd = self.draft_top + self.draft_ctx
        idx = torch.tensor(ranked[:nd], dtype=torch.long, device=self.dev)
        self.w_d = self._draft_rows(idx)
        self.d_idmap = idx.to(torch.int32).contiguous()
        self._d_ids = ranked[:nd]                        # host mirror of d_idmap
        self._d_slot = {t: j for j, t in enumerate(self._d_ids)}
        self._d_next = 0                                 # round-robin pointer over the context slots

    def _draft_rows(self, idx):
        """Rows idx of the lm_head for the ranked draft head; env OOPS_DRAFT_FMT (e.g. int4) re-quantizes them (RTN,
        group 128) to a smaller format: drafts only, verification stays on the full head -> output unchanged."""
        rows = self._rows(self.w_lm, idx)
        fmt = os.environ.get("OOPS_DRAFT_FMT")
        if not fmt or fmt == rows.fmt:
            return rows
        from oops.kernels.quant import QWeight, dequantize, quantize
        parts = []
        for r0 in range(0, rows.N, 2048):  # chunked: fp32 transients of 2048 rows only
            sub = QWeight(rows.fmt, min(2048, rows.N - r0), rows.K, rows.data[r0:r0 + 2048],
                          scale=rows.scale[r0:r0 + 2048] if rows.scale is not None else None,
                          sz=rows.sz[r0:r0 + 2048] if rows.sz is not None else None, group=rows.group, sym=rows.sym)
            parts.append(quantize(dequantize(sub), fmt, group=128))
        return QWeight(fmt, rows.N, rows.K, torch.cat([p.data for p in parts]).contiguous(),
                       sz=torch.cat([p.sz for p in parts]).contiguous(), group=128, sym=parts[0].sym)

    _HEAD_ATTRS = ("draft_rank", "draft_top", "draft_ctx", "w_d", "d_idmap", "logits_d", "am_d", "_d_ids",
                   "_d_slot", "_d_next")

    def set_draft_head(self, draft_rank=None, draft_top: int = 16384, draft_ctx: int = 8192,
                       draft_vocab: int | None = None):
        """Switch the MTP-k drafter's head (ranked reduced vocab, or id prefix [0, draft_vocab)). Every head keeps
        its own buffers, so the MTP-k graphs captured for it stay valid (graph keys include the head)."""
        name = f"rank:{draft_rank}:{draft_top}:{draft_ctx}" if draft_rank else f"prefix:{draft_vocab or self.draft_vocab}"
        heads = self.__dict__.setdefault("_heads", {})
        cur = getattr(self, "head_name", None)
        if cur is not None:  # store the current head's (mutable) state
            heads[cur] = {a: getattr(self, a, None) for a in self._HEAD_ATTRS}
        if name == cur:
            return
        if name in heads:
            for a, v in heads[name].items():
                setattr(self, a, v)
        else:
            self.draft_rank, self.draft_top, self.draft_ctx = draft_rank, draft_top, draft_ctx
            old = self.draft_vocab
            if draft_vocab:
                self.draft_vocab = min(draft_vocab, self.spec.vocab)
            self._setup_draft_head()
            self.draft_vocab = old
            self.logits_d = torch.zeros(1, self.w_d.N, dtype=torch.float16, device=self.dev)
            self.am_d = K.ArgmaxWorkspace(1, self.w_d.N, self.dev)
            heads[name] = {a: getattr(self, a, None) for a in self._HEAD_ATTRS}
        self.head_name = name

    @torch.no_grad()
    def save_state(self, light: bool = False) -> dict:
        """Full decode state (KV caches, GDN state/rings, bookkeeping, draft-head context) after a prefill, so that
        several decode configs can start from one prefill (load_state). light: without the KV caches (decoding only
        writes cache rows >= pos, rewritten before they are read): valid while no other prefill runs in between."""
        st = dict(snap=self._snapshot(light), seed=self.seed.clone(), invt=self.invt.clone())
        if self.has_mtp and self.draft_rank:
            d = self.w_d
            st["draft"] = (d.data.clone(), d.scale.clone() if d.scale is not None else None,
                           d.sz.clone() if d.sz is not None else None, self.d_idmap.clone(), list(self._d_ids),
                           dict(self._d_slot), self._d_next)
        return st

    @torch.no_grad()
    def load_state(self, st: dict):
        self._restore(st["snap"])
        self.seed.copy_(st["seed"])
        self.invt.copy_(st["invt"])
        if "draft" in st and self.draft_rank:
            data, scale, sz, idm, ids, slot, nxt = st["draft"]
            d = self.w_d
            d.data.copy_(data)
            if scale is not None:
                d.scale.copy_(scale)
            if sz is not None:
                d.sz.copy_(sz)
            self.d_idmap.copy_(idm)
            self._d_ids, self._d_slot, self._d_next = list(ids), dict(slot), nxt
            self._spec_head = None  # token -> draft-slot map (speculative sampling) is rebuilt on next use

    @torch.no_grad()
    def draft_context(self, ids, reset: bool = False):
        """Put ids that are not in the draft head into its context slots (most recent first; round-robin
        replacement of the oldest context entries). Stream-ordered with the queued graphs."""
        if not self.draft_rank:
            return
        top, nc = self.draft_top, self.draft_ctx
        if reset:
            self._d_next = 0
        new, seen = [], set()
        for t in reversed(ids):
            if t not in self._d_slot and t not in seen and 0 <= t < self.spec.vocab:
                new.append(t)
                seen.add(t)
                if len(new) >= nc:
                    break
        if not new:
            return
        slots, olds = [], []
        for t in new:
            j = top + self._d_next
            self._d_next = (self._d_next + 1) % nc
            old = self._d_ids[j]
            if self._d_slot.get(old) == j:
                del self._d_slot[old]
            self._d_ids[j] = t
            self._d_slot[t] = j
            slots.append(j)
            olds.append(old)
        si = torch.tensor(slots, dtype=torch.long, device=self.dev)
        ti = torch.tensor(new, dtype=torch.long, device=self.dev)
        q, d = self.w_lm, self.w_d
        if d.fmt != q.fmt:  # re-quantized draft head (OOPS_DRAFT_FMT)
            q = self._draft_rows(ti)
            ti = torch.arange(len(new), dtype=torch.long, device=self.dev)
            tid = torch.tensor(new, dtype=torch.int32, device=self.dev)
        else:
            tid = ti.to(torch.int32)
        d.data.index_copy_(0, si, q.data.index_select(0, ti))
        if q.scale is not None:
            d.scale.index_copy_(0, si, q.scale.index_select(0, ti))
        if q.sz is not None:
            d.sz.index_copy_(0, si, q.sz.index_select(0, ti))
        self.d_idmap.index_copy_(0, si, tid)
        if getattr(self, "_spec_head", None) == self.head_name:  # speculative sampling: token -> slot map
            self.d_slotmap.index_fill_(0, torch.tensor(olds, dtype=torch.long, device=self.dev), -1)
            self.d_slotmap.index_copy_(0, tid.long(), si.to(torch.int32))

    # ------------------------------------------------------------------------------- exact speculative sampling
    # sampling="spec" | "spec1" (env OOPS_SAMPLING; default "gumbel"): Leviathan / Chen speculative sampling at
    # temperature > 0 instead of the Gumbel-max coupling (kernels: oops.kernels.step, "exact speculative sampling";
    # design and exactness argument: docs/spec_sampling.md). "spec": drafts are samples of the tempered draft-head
    # softmax q (stored per draft in qbuf / qd), accept with min(1, p/q), residual norm(max(0, p - q)); "spec1": the
    # drafter is its argmax (q one-hot), accept with p(d), residual = p without d. Greedy decoding is untouched.
    SAMPLING_MODES = ("gumbel", "spec", "spec1")

    def _sampling_mode(self, sampling: str | None, sample: bool) -> str:
        explicit = sampling or os.environ.get("OOPS_SAMPLING")
        # default at T > 0 (2026-11-05): exact speculative sampling ("spec"); measured faster than Gumbel coupling on
        # every build (4B T=1 +14 %, 35B T=1 +18 %, T=0.7 +5 %, agent replay +7 %); "gumbel" with the pruned head
        v = (explicit or ("gumbel" if getattr(self, "phead", None) is not None else "spec")).lower()
        if v not in self.SAMPLING_MODES:
            raise ValueError(f"sampling {v!r} (one of {self.SAMPLING_MODES})")
        if not sample:
            return "gumbel"  # temperature 0: the greedy graphs, whatever the mode
        if v != "gumbel" and getattr(self, "phead", None) is not None:
            raise ValueError("sampling='spec' needs the full lm_head (head='full'): the pruned head masks logits")
        return v

    def _spec_bufs(self):
        """Buffers of the speculative-sampling verifier (allocated on first use): qd [T_MAX] fp32 = q_i(d_i) per draft
        i (1 for one-hot drafts), qbuf [T_MAX, Nd] fp32 = q_i over the draft head's slots, d_slotmap [V] int32 =
        token id -> slot of the ranked draft head (-1: not in the head; None for the id-prefix head)."""
        dev = self.dev
        if getattr(self, "qd", None) is None:
            self.qd = torch.ones(T_MAX, dtype=torch.float32, device=dev)
        Nd = self.w_d.N
        if getattr(self, "qbuf", None) is None or self.qbuf.shape[1] != Nd:
            self.qbuf = torch.zeros(T_MAX, Nd, dtype=torch.float32, device=dev)
            self.graphs = {k: g for k, g in self.graphs.items() if not (isinstance(k, tuple) and len(k) > 6)}
        if getattr(self, "d_slotmap", None) is None:
            self.d_slotmap = torch.full((self.spec.vocab,), -1, dtype=torch.int32, device=dev)
        if getattr(self, "_spec_head", None) != self.head_name:
            self.d_slotmap.fill_(-1)
            if self.d_idmap is not None:
                self.d_slotmap.index_copy_(0, self.d_idmap.long(),
                                           torch.arange(Nd, dtype=torch.int32, device=dev))
            self._spec_head = self.head_name

    def _draft_ops(self, i: int, kd: int, sample: bool, sampling: str = "gumbel", advance: bool = True) -> list[StepOp]:
        nL = len(self.layers)
        hm = self.hm[:1]
        skip = self.stop if i >= 2 else None
        ops = [self._gemv(f"mtp{i}.lm_head", "lm_head", hm, self.w_d, self.logits_d, nL + 1, norm_w=self.n_mtp,
                          skip=skip)]
        spec_q = sample and sampling == "spec"
        smp = sample and sampling != "spec1"  # "spec1": deterministic (argmax) drafts, q one-hot
        ops.append(StepOp(f"mtp{i}.sample", "argmax", lambda: K.sample_partial(
            self.logits_d, self.am_d, self.mpos, 2, self.seed, self.invt, self.d_idmap, smp,
            conf=i >= 2 or spec_q or self.dprob is not None,
            salt=K.SALT_D if spec_q else 0), layer=nL + 1))
        ops.append(StepOp(f"mtp{i}.finalize", "misc", lambda: K.draft_finalize(
            self.am_d, self.d_idmap, self.tok, i, self.mpos, self.pos, self.rep, self.acc, i == kd and advance, self.nv,
            self.stop, self.pmin, self.logits_d, self.invt, smp, dprob=self.dprob), layer=nL + 1))
        if spec_q:
            ops.append(StepOp(f"mtp{i}.q", "misc", lambda: K.draft_q(self.logits_d, self.am_d, self.invt, self.qbuf,
                                                                    self.qd, i), layer=nL + 1))
        return ops

    def program_spec(self, kv: int, kd: int, sample: bool = False, sampling: str = "gumbel",
                     draft: bool = True) -> list[StepOp]:
        """kv = drafts verified this cycle (0: plain step on the replay path), kd = drafts made for the next.
        sampling (temperature > 0 only): "gumbel" (coupled Gumbel-max) | "spec" | "spec1" (speculative sampling).
        draft=False: verify + the MTP layer's KV rows only (n-gram cycles: the next drafts usually come from the
        n-gram drafter); program_draft(T, kd) makes the drafts later from the same buffers if they are needed."""
        assert 0 <= kv <= K_MAX and 0 <= kd <= K_MAX and (kv == 0) == (kd == 0)
        assert kv == 0 or self.has_mtp
        sampling = sampling if sample else "gumbel"
        if sampling != "gumbel":
            self._spec_bufs()
        T = kv + 1
        h, eps, off = self.h[:T], self.cfg.eps, self.cfg.norm_offset
        nL = len(self.layers)
        ops = [StepOp("embed", "embed", lambda: torch.index_select(self.emb, 0, self.tok[:T], out=h),
                      lambda ctx: 2.0 * T * self.spec.d_model)]
        for i, L in enumerate(self.layers):
            ops += self._layer_ops(i, L, h, T, replay=True)
        ops += self._head_ops(T, h, sample=sample, pos_off=1)
        am = self.am[T]
        if kv == 0 or sampling == "gumbel":  # (the plain step samples with Gumbel-max in every mode: exact)
            ops.append(StepOp("sample", "argmax", lambda: K.sample_partial(
                self.logits[:T], am, self.pos, 1, self.seed, self.invt, None, sample), layer=nL))
        if kv == 0:
            ops.append(StepOp("finalize", "misc", lambda: K.plain_finalize(am, self.tok, self.pos, self.rep,
                                                                           self.outbuf, self.nout), layer=nL))
            return ops
        if sampling == "gumbel":
            ops.append(StepOp("verify", "misc", lambda: K.verify_k(am, self.tok, self.mtok, self.acc, self.pos,
                                                                   self.mpos, self.outbuf, self.nout, self.stats,
                                                                   self.nv, self.stop, T), layer=nL))
        else:
            qb = self.qbuf if sampling == "spec" else None
            smap, vd = (self.d_slotmap, 0) if self.d_idmap is not None else (None, self.w_d.N)
            ops.append(StepOp("spec.stats", "argmax", lambda: K.spec_stats(self.logits[:T], am, self.invt), layer=nL))
            ops.append(StepOp("spec.resid", "argmax", lambda: K.spec_residual(
                self.logits[:T], am, self.pos, 1, self.seed, self.invt, self.tok, self.nv, qb, smap, vd, T),
                layer=nL))
            ops.append(StepOp("verify", "misc", lambda: K.verify_spec(
                self.logits[:T], am, self.invt, self.seed, self.tok, self.qd, self.mtok, self.acc, self.pos,
                self.mpos, self.outbuf, self.nout, self.stats, self.nv, self.stop, T), layer=nL))
        M, hm = self.mtp_layer, self.hm

        def mtp(o, pre):
            return StepOp(pre + o.name.split(".", 1)[1], o.kind, o.fn, o.bytes_fn, nL + 1)
        ops.append(StepOp("mtp.prep", "misc", lambda: K.mtp_prep(h, self.mtok, self.emb, self.w_final, self.w_mtp_h,
                                                                 self.w_mtp_e, out=self.mtp_in[:T], eps=eps,
                                                                 offset=off), layer=nL + 1))
        ops.append(self._gemv("mtp.fc", "gemv", self.mtp_in[:T], self.w_fc, hm[:T], nL + 1))
        ops += [mtp(o, "mtp.") for o in self._layer_ops(nL + 1, M, hm[:T], T, part="mix")]  # MTP KV of all rows
        if not draft:  # the cycle end the last draft_finalize would do: pos += acc + 1, rep = acc + 1
            def _end():
                a1 = self.acc + 1
                self.pos.add_(a1)
                self.rep.copy_(a1)
            ops.append(StepOp("cycle_end", "misc", _end, layer=nL + 1))
            return ops
        return ops + self.program_draft(T, kd, sample, sampling)

    def program_draft(self, T: int, kd: int, sample: bool = False, sampling: str = "gumbel",
                      advance: bool = True) -> list[StepOp]:
        """The draft chain of program_spec after a T-row verify (gather the accepted row, MTP layer rest, kd drafts).
        advance=False: the verify program already ended the cycle (pos / rep), the drafts only."""
        sampling = sampling if sample else "gumbel"
        eps, off = self.cfg.eps, self.cfg.norm_offset
        nL = len(self.layers)
        M, hm = self.mtp_layer, self.hm

        def mtp(o, pre):
            return StepOp(pre + o.name.split(".", 1)[1], o.kind, o.fn, o.bytes_fn, nL + 1)
        ops = []
        ops.append(StepOp("mtp.gather", "misc", lambda: (K.gather_row(self.acc, self.o[:T], self.o[:1]),
                                                         K.gather_row(self.acc, hm[:T], hm[:1])), layer=nL + 1))
        ops += [mtp(o, "mtp.") for o in self._layer_ops(nL + 1, M, hm[:1], 1, part="rest")]
        ops += self._draft_ops(1, kd, sample, sampling, advance)
        for i in range(2, kd + 1):
            ops.append(StepOp(f"mtp{i}.prep", "misc", lambda i=i: K.mtp_prep(
                hm[:1], self.tok[i - 1:i], self.emb, self.w_mtp_norm, self.w_mtp_h, self.w_mtp_e, out=self.mtp_in[:1],
                eps=eps, offset=off), layer=nL + 1))
            ops.append(self._gemv(f"mtp{i}.fc", "gemv", self.mtp_in[:1], self.w_fc, hm[:1], nL + 1, skip=self.stop))
            ops += [mtp(o, f"mtp{i}.") for o in self._layer_ops(nL + 1, M, hm[:1], 1, pos=self.mpos, skip=self.stop)]
            ops += self._draft_ops(i, kd, sample, sampling, advance)
        return ops

    @torch.no_grad()
    def spec_graph(self, kv: int, kd: int, sample: bool = False, sampling: str = "gumbel", draft: bool | str = True):
        """CUDA graph of program_spec(kv, kd, sample), captured on first use (per-width graph cache). The warmup
        replays are undone with a light snapshot (KV rows >= pos are rewritten before they are read)."""
        sampling = sampling if sample else "gumbel"
        key = ("k", kv, kd, bool(sample), getattr(self, "head_name", None), getattr(self, "head_mode", "full"))
        if sampling != "gumbel":
            key += (sampling,)
        if draft is not True:  # False: verify without drafts; "only": the draft chain after a (kv + 1)-row verify
            key += ("draft", draft)
        g = self.graphs.get(key)
        if g is not None:
            return g
        prog = (self.program_draft(kv + 1, kd, sample, sampling, advance=False) if draft == "only"
                else self.program_spec(kv, kd, sample, sampling, draft=draft is True))
        self.programs[key] = prog
        torch.cuda.synchronize()
        snap = self._snapshot(light=True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for op in prog:
                    op.fn()
        torch.cuda.current_stream().wait_stream(s)
        self._restore(snap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for op in prog:
                op.fn()
        self._restore(snap)
        torch.cuda.synchronize()
        self.graphs[key] = g
        return g

    def run_spec(self, kv: int, kd: int, sample: bool = False, sampling: str = "gumbel", draft: bool | str = True):
        self.spec_graph(kv, kd, sample, sampling, draft).replay()

    @torch.no_grad()
    def generate_spec(self, ids, n_new: int, k: int | str = 3, temperature: float = 0.0, seed: int = 0,
                      stop_ids=(), chunk: int = 8, k_max: int = 5, controller: "AdaptiveK | None" = None,
                      ctx_update: bool = True, prefilled: bool = False, pmin: float = 0.0, ngram: int | None = None,
                      ngram_k: int = 7, sampling: str | None = None, stop_fn=None, trace: list | None = None,
                      wpolicy=None) -> list[int]:
        """Decode n_new tokens on the replay path. k = drafts per cycle (0: plain decode, no MTP) or "auto"
        (AdaptiveK over 1..k_max, decided per chunk of `chunk` cycles). temperature > 0: Gumbel-coupled sampling
        (exact samples of softmax(logits / T); the output equals plain sampling with the same seed up to fp
        rounding of the T-row verify). Stats in self.last_stats (per-position acceptance, timing).
        prefilled: skip the prefill (the caller ran prefill(ids, mtp=True, temperature, seed) or load_state).
        pmin: draft-confidence cut-off (drafts 2.. with drafter probability < pmin end the chain; the remaining chain
        steps skip their weight and KV streams). ngram >= 3: per-cycle host sync; when the suffix-match drafter
        (oops.spec.ngram) finds a match of >= ngram tokens, its continuation (<= ngram_k tokens) replaces the MTP
        drafts of the next verify (verification keeps the output exact). sampling (temperature > 0): "gumbel"
        (default, env OOPS_SAMPLING) | "spec" | "spec1": exact speculative sampling, see `_sampling_mode`."""
        # k="adaptw": draft k_max per cycle, the host picks the next verify width w = wpolicy(q) from the drafter's
        # probabilities q[0..k_max-1] of the drafts just made (per-cycle sync; needs OOPS_DPROB=1 graphs). Verifying a
        # prefix of the drafts keeps the output exact. trace (list): per cycle (q of the verified drafts, width,
        # accepted) -> acceptance-calibration data (also with fixed k).
        adaptw = k == "adaptw"
        want_q = adaptw or trace is not None
        if want_q and self.dprob is None:
            raise ValueError("k='adaptw' / trace need the drafter-probability graphs: set OOPS_DPROB=1 before FastModel()")
        if adaptw:
            k = k_max
            wpolicy = wpolicy or (lambda q: len(q))
        if ngram is None:  # served setting (11-11 agent replay: OOPS_NGRAM=6 -> +10-12%); benches / evals pass 0 or leave it unset
            ngram = int(os.environ.get("OOPS_NGRAM", 0))
        sample = temperature > 0
        sampling = self._sampling_mode(sampling, sample)
        auto = k == "auto"
        if not getattr(self, "graphs", None):
            self.graphs, self.programs = {}, {}
        if auto:
            k_max = min(k_max, getattr(self, "auto_k_max", K_MAX))
            ctl = controller or AdaptiveK(k_max)
            ctl.k_max = min(ctl.k_max, k_max)
            kn = ctl.choose()
        else:
            ctl, kn = None, int(k)
        if prefilled:  # state from prefill(ids, mtp=True, temperature, seed) [+ load_state]
            x0 = int(self.tok[0])
        else:
            x0 = self.prefill(ids, mtp=kn > 0 or auto, temperature=temperature, seed=seed)
        n_prompt = int(self.pos[0])
        kv = 1 if kn > 0 else 0
        toks = [x0]
        self.pmin.fill_(float(pmin))
        if sampling != "gumbel" and kn > 0:
            self._spec_bufs()
            self.qd.fill_(1.0)  # the prefill's draft (and "spec1" drafts) are deterministic: q one-hot
            self.qbuf.zero_()
        sd = None
        n_ng, acc_ng = 0, 0
        if ngram and kn > 0:
            from oops.spec.ngram import SuffixDrafter
            sd = SuffixDrafter(min_match=ngram, max_match=max(32, ngram))
            sd.append(list(ids.tolist() if torch.is_tensor(ids) else ids)[-int(os.environ.get("OOPS_NGRAM_WINDOW", 65536)):]
                      + [x0])  # prompt tokens indexed (env OOPS_NGRAM_WINDOW)
        over = False
        nd_ng = sd is not None and os.environ.get("OOPS_NG_NODRAFT", "1") == "1"
        pend = None  # kv of a verify that ran without drafts (draft chain still owed if the next cycle is MTP)
        stop_ids = set(stop_ids)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        gpu_ms, cycles, hist = 0.0, 0, {}
        st_prev = self.stats.clone()
        q_cur, acc_prev, kv_used = None, int(self.stats[1]), kv
        t_wall = 0.0
        import time as _time
        while len(toks) < n_new and not (stop_ids & set(toks)) and not (stop_fn and stop_fn(toks)):
            room = (self.max_len - 2 * T_MAX - 2 - int(self.pos[0])) // max(1, kn + 1)
            n_cyc = 1 if (sd is not None or want_q) else min(chunk, max(1, (n_new - len(toks)) // (kn + 1)), room)
            if n_cyc <= 0 or room <= 0:
                break
            nodraft = nd_ng and over  # n-gram verify: skip the MTP drafts (usually replaced by the next n-gram)
            self.spec_graph(kv, kn, sample, sampling, not nodraft)
            self.spec_graph(kn, kn, sample, sampling)
            if pend is not None and not over:
                self.spec_graph(pend, kn, sample, sampling, "only")
            acc0 = int(self.stats[1]) if over else 0
            t0 = _time.perf_counter()
            ev[0].record()
            kv_used = kv
            for _ in range(n_cyc):
                if pend is not None and not over:  # the previous verify made no drafts: make them now
                    self.run_spec(pend, kn, sample, sampling, "only")
                pend = None
                self.run_spec(kv, kn, sample, sampling, not nodraft)
                pend = kv if nodraft else None
                kv = kn
            ev[1].record()
            nout = int(self.nout[0])  # sync
            if want_q:
                acc_now = int(self.stats[1])
                if trace is not None and q_cur is not None:
                    trace.append((q_cur[:kv_used], kv_used, acc_now - acc_prev))
                acc_prev = acc_now
                q_cur = self.dprob[1:kn + 1].tolist() if kn else []
            t_wall += _time.perf_counter() - t0
            ms = ev[0].elapsed_time(ev[1])
            gpu_ms += ms
            cycles += n_cyc
            hist[kn] = hist.get(kn, 0) + n_cyc
            new = self.outbuf[len(toks) - 1:nout].tolist()
            toks += new
            if ctx_update and self.draft_rank and kn:
                self.draft_context(new)
            was_over = over
            if over:
                n_ng += 1
                acc_ng += int(self.stats[1]) - acc0
            over = False
            if sd is not None:
                sd.append(new)
                prop = sd.propose(ngram_k)
                if prop:  # replace the MTP drafts of the next verify
                    L = len(prop)
                    self.tok[1:1 + L].copy_(torch.tensor(prop, dtype=torch.long))
                    self.nv.fill_(L)
                    if sampling == "spec":  # n-gram drafts are deterministic: q one-hot
                        self.qd[1:1 + L].fill_(1.0)
                        self.qbuf[1:1 + L].zero_()
                    kv, over = L, True
                    self.spec_graph(kv, kn, sample, sampling, not nd_ng)
            if adaptw and not over and q_cur:
                kv = max(1, min(kn, int(wpolicy(q_cur))))
            if ctl is not None and not was_over:
                st = self.stats.clone()
                d = (st - st_prev).tolist()
                st_prev = st
                ctl.observe(kn, n_cyc, ms, d[2:2 + K_MAX], d[18:18 + K_MAX])
                kn = ctl.choose()
        if pend is not None:  # leave the usual post-cycle state (drafts made) for a continuing caller
            self.run_spec(pend, kn, sample, sampling, "only")
        n_gen = len(toks)
        toks = toks[:n_new]
        for i, t in enumerate(toks):
            if t in stop_ids:
                toks = toks[:i + 1]
                break
        st = self.stats.tolist()
        ver, acc = st[2:2 + K_MAX], st[18:18 + K_MAX]
        self.last_stats = dict(prompt=n_prompt, steps=cycles, accepted=st[1], cycles=cycles,
                               gen=n_gen - 1, gpu_ms=gpu_ms, wall_s=t_wall,
                               tok_s_gpu=(n_gen - 1) / (gpu_ms / 1e3) if gpu_ms else 0.0,
                               tok_s_wall=(n_gen - 1) / t_wall if t_wall else 0.0,
                               verified_at=ver, accepted_at=acc, drafted=st[34], ngram_cycles=n_ng,
                               ngram_accepted=acc_ng, sampling=sampling if sample else "greedy",
                               p_at=[a / v if v else float("nan") for a, v in zip(acc, ver)], k_hist=hist)
        if getattr(self, "phead", None) is not None:
            self.last_stats["head"] = self.phead.summary()
        return toks

    # ------------------------------------------------------------------------------- GEMV tuning
    # OOPS_GEMV_TUNE: an alternative table (A/B benches, e.g. data/tuning/fast_gemv.before_wa.json)
    TUNE_FILE = Path(os.environ.get("OOPS_GEMV_TUNE") or
                     Path(__file__).resolve().parents[2] / "data" / "tuning" / "fast_gemv.json")

    def _load_tuning(self) -> dict:
        try:
            t = json.loads(self.TUNE_FILE.read_text())
        except (OSError, ValueError):
            t = {}
        t.update(json.loads(os.environ.get("OOPS_GEMV_EXTRA", "{}")))  # in-situ A/B of single keys
        return t

    @staticmethod
    def _candidates(qw: QWeight, B: int, base: dict):
        """CUDA-core GEMV configs around the default heuristic (B <= 2 at decode); weights-as-A tensor-core configs
        (tile width dividing K, warps along K, split-K when the epilogue allows) when the default is that path."""
        from oops.kernels.gemv import EPW
        words = qw.K // EPW[qw.fmt]
        out = []
        if base.get("WA"):
            for V in (4, 8):
                for WK in (1, 2, 4, 8):
                    if words % (V * 4 * WK):
                        continue
                    for nw in (4, 8):
                        if nw < WK or nw % WK:
                            continue
                        for acc in (0, 1):
                            for sk in ((1,) if base.get("XR") == 2 else (1, 2, 4)):
                                out.append(dict(base, V=V, WK=WK, num_warps=nw, ACC16=acc, SPLIT_K=sk))
            return out
        for R_ in (1, 2, 4):
            for TC in (8, 16, 32):
                for nw in (2, 4):
                    if words % (4 * TC):
                        continue
                    out.append(dict(MMA=False, R=R_, V=4, TC=TC, TR=32 // TC, num_warps=nw, SPLIT_K=base["SPLIT_K"]))
        return out

    @torch.no_grad()
    def tune(self, reps: int = 30, copies: int = 10, log=print):
        """Pick the fastest GEMV config per distinct (format, shape, batch, fusions) of the step programs: each
        candidate is captured `copies` times in one CUDA graph and timed with the harness (median per call).
        Stage 1: tile shape (R, TC, num_warps) at the heuristic split-K; stage 2: split-K x {1/2, 1, 2, 4}.
        Results go to data/tuning/fast_gemv.json (shared by all precisions; keys include the format). Call with
        the GPU lock held; rebuild() afterwards."""
        from oops.bench.harness import measure
        from oops.kernels.gemv import default_config
        if not getattr(self, "programs", None):
            self.build(graphs=False)
        snap = self._snapshot()
        seen = {}
        progs = list(self.programs.values())
        if self.has_mtp:
            try:  # MTP-3 verify shapes (4 rows): tuned too (HWOPT 2026-11-17)
                progs.append(self.program_spec(3, 3))
            except Exception as e:
                log(f"tune: no k3 program ({e})")
        for prog in progs:
            for op in prog:
                if hasattr(op, "key") and op.key not in seen and op.key not in self.gemv_cfg:
                    seen[op.key] = op
        for key, op in seen.items():
            qw = op.qw
            B = int(key.split("|B")[1].split("|")[0])
            base = default_config(qw.fmt, qw.N, qw.K, B, qw.group or 128, rmsnorm="norm1" in key, wa3=True)
            if base["MMA"] and not base.get("WA"):
                continue

            def t(cfg):
                try:
                    op.fn(cfg)
                    torch.cuda.synchronize()
                except AssertionError:
                    return float("inf")
                r = measure(lambda: op.fn(cfg), reps=reps, warmup=3, min_warmup_ms=2, flush_l2=False,
                            use_cuda_graph=True, inner=copies, guard=False)
                return r.stats["median_ms"] * 1e3
            t_base = t(dict(base))
            best, t_best = dict(base), t_base
            for c in self._candidates(qw, B, base):
                tc = t(c)
                if tc < t_best:
                    best, t_best = c, tc
            for f in ((0.5, 2, 4) if best.get("XR") != 2 else ()):
                c = dict(best, SPLIT_K=max(1, int(best["SPLIT_K"] * f)))
                tc = t(c)
                if tc < t_best:
                    best, t_best = c, tc
            self.gemv_cfg[key] = best
            log(f"tune {key}: default {t_base:.1f} us -> {t_best:.1f} us  {best}")
            self._restore(snap)
        self._restore(snap)
        self.TUNE_FILE.parent.mkdir(parents=True, exist_ok=True)
        allc = self._load_tuning()
        allc.update(self.gemv_cfg)
        self.TUNE_FILE.write_text(json.dumps(allc, indent=1, sort_keys=True))

    def weight_bytes(self) -> dict:
        lin = sum(q.nbytes() for L in self.layers for q in (L.w_in, L.w_out, L.w_up, L.w_gate, L.w_down))
        out = {"linear": lin, "lm_head": self.w_lm.nbytes(), "embed": self.emb.nbytes}
        if self.has_mtp:
            M = self.mtp_layer
            out["mtp"] = self.w_fc.nbytes() + sum(q.nbytes() for q in (M.w_in, M.w_out, M.w_up, M.w_gate, M.w_down))
        return out
