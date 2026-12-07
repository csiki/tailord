"""OOpS reference model: an nn.Module built from an ArchSpec, loaded (and optionally sliced) from HF weights.

    from oops.model import OopsModel
    m = OopsModel.from_pretrained("models/hf/Qwen3.5-4B-Base")              # parent, 1:1
    st = m.new_state(batch=2, max_len=4096)
    out = m(ids, st)                       # prefill [B, T] -> out.logits [B, T, V] fp32, out.hidden [B, T, d]
    out = m(next_ids[:, None], st)         # decode step (T = 1); st.lengths advances
    d = m.mtp(out.hidden, next_ids[:, None], st.extra["mtp"])   # MTP draft logits for the token after next

    # pruned / reshaped student from the parent's weights (per-layer overrides in the spec, kept indices in select)
    m = OopsModel.from_pretrained(parent_dir, spec=student_spec, select={3: {"ffn": idx, "kv_heads": [0, 2]}})

ArchSpec carries the shapes; numerics constants not in the spec (norm eps, zero-centered norm, rope theta) come
from `spec.meta` when present, else from the parent's HF config.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from oops.ir.archspec import ArchSpec
from oops.ir.hf import from_hf_config

from . import ref_ops  # noqa: F401  (registers the reference ops)
from .layers import Block, Ctx, RMSNorm, _param, _set
from .registry import ops
from .state import ModelState

ZERO_CENTERED_NORM = {"qwen3_5", "qwen3_5_moe", "qwen3_next"}


@dataclass
class ModelConfig:
    eps: float = 1e-6
    norm_offset: float = 1.0          # 1 = zero-centered RMSNorm weights (x̂ * (1 + w)), 0 = standard
    rope_theta: float = 1e7
    dtype: torch.dtype = torch.bfloat16
    state_dtype: torch.dtype = torch.float32
    mtp_hidden: str = "normed"        # MTP input: "normed" (after final norm) or "raw" (last block output)

    @classmethod
    def from_hf(cls, cfg: dict, meta: dict | None = None, **kw) -> "ModelConfig":
        c = cfg.get("text_config", cfg)
        rope = c.get("rope_parameters") or {}
        meta = meta or {}
        return cls(eps=meta.get("norm_eps", c.get("rms_norm_eps", 1e-6)),
                   norm_offset=meta.get("norm_offset", 1.0 if cfg.get("model_type") in ZERO_CENTERED_NORM else 0.0),
                   rope_theta=meta.get("rope_theta", rope.get("rope_theta", c.get("rope_theta", 1e4))), **kw)


@dataclass
class Output:
    logits: torch.Tensor | None    # [B, T, V] fp32 (or [B, 1, V] with logits="last")
    hidden: torch.Tensor           # [B, T, d] input to the MTP head (see ModelConfig.mtp_hidden)


class MTPHead(nn.Module):
    """DeepSeek-V3-style MTP module (Qwen3.5 layout): h = fc([norm_e(embed(t_{i+1})) ; norm_h(h_i)]) -> block -> norm,
    logits through the shared lm_head. Predicts t_{i+2}. Has its own KV cache (ModelState)."""

    def __init__(self, d, slot, cfg, dtype, device):
        super().__init__()
        self.norm_emb = RMSNorm(d, cfg.eps, cfg.norm_offset, dtype, device)
        self.norm_hidden = RMSNorm(d, cfg.eps, cfg.norm_offset, dtype, device)
        self.fc = _param(d, 2 * d, dtype=dtype, device=device)
        self.block = Block(d, slot, cfg, dtype, device)
        self.norm = RMSNorm(d, cfg.eps, cfg.norm_offset, dtype, device)

    def forward(self, emb, hidden, st, c):
        x = ops.linear(torch.cat([self.norm_emb(emb), self.norm_hidden(hidden)], -1), self.fc)
        return self.norm(self.block(x, st, c))

    def load(self, get, sel, parent_slot, keep_dtype=False):
        self.norm_emb.load(lambda n: get("pre_fc_norm_embedding." + n), keep_dtype=keep_dtype)
        self.norm_hidden.load(lambda n: get("pre_fc_norm_hidden." + n), keep_dtype=keep_dtype)
        _set(self.fc, get("fc.weight"), keep_dtype)
        self.block.load(lambda n: get("layers.0." + n), sel, parent_slot, keep_dtype)
        self.norm.load(lambda n: get("norm." + n), keep_dtype=keep_dtype)


class OopsModel(nn.Module):
    def __init__(self, spec: ArchSpec, cfg: ModelConfig | None = None, device="cuda"):
        super().__init__()
        self.spec, self.cfg = spec, cfg or ModelConfig()
        d, dt = spec.d_model, self.cfg.dtype
        self.embed = _param(spec.vocab, d, dtype=dt, device=device)
        self.layers = nn.ModuleList(Block(d, ly, self.cfg, dt, device) for ly in spec.layers)
        self.norm = RMSNorm(d, self.cfg.eps, self.cfg.norm_offset, dt, device)
        self.lm_head = self.embed if spec.tied else _param(spec.vocab, d, dtype=dt, device=device)
        self.mtp_head = None
        if spec.mtp_heads:
            assert spec.mtp_heads == 1 and spec.mtp_layer is not None, "one MTP module supported"
            self.mtp_head = MTPHead(d, spec.mtp_layer, self.cfg, dt, device)
        rds = {getattr(b.mixer, "rotary_dim", 0) for b in self._blocks()} - {0}
        self._inv_freq = {R: 1.0 / (self.cfg.rope_theta ** (torch.arange(0, R, 2, dtype=torch.float32,
                                                                           device=device) / R)) for R in rds}

    # ------------------------------------------------------------------ layer streaming (models larger than VRAM)
    def stream(self, device="cuda", mtp_resident: bool = True) -> "OopsModel":
        """Keep the decoder blocks in host RAM and move each one to `device` only while it runs (bf16 35B-A3B:
        ~1.7 GB per block over PCIe). Embedding, final norm, lm_head (and the MTP module) live on `device`."""
        self._stream_dev = torch.device(device)
        for name in ("embed", "lm_head"):
            t = getattr(self, name)
            t.data = t.data.to(device)
        self.norm.to(device)
        if self.mtp_head is not None and mtp_resident:
            self.mtp_head.to(device)
        self._inv_freq = {R: v.to(device) for R, v in self._inv_freq.items()}
        for blk in self.layers:
            for p in blk.parameters():
                p._host = p.data
        return self

    def _run_block(self, blk, x, st, c):
        dev = getattr(self, "_stream_dev", None)
        if dev is None or next(blk.parameters()).device == dev:
            return blk(x, st, c)
        ps = list(blk.parameters())
        for p in ps:
            p.data = p._host.to(dev, non_blocking=True)
        try:
            return blk(x, st, c)
        finally:
            for p in ps:
                p.data = p._host

    def _blocks(self):
        return list(self.layers) + ([self.mtp_head.block] if self.mtp_head is not None else [])

    @property
    def device(self):
        return self.embed.device

    # ------------------------------------------------------------------ state
    def new_state(self, batch: int = 1, max_len: int = 4096, mtp: bool = True) -> ModelState:
        dev, dt = self.device, self.cfg.dtype
        st = ModelState([b.new_state(batch, max_len, dt, dev) for b in self.layers],
                        torch.zeros(batch, dtype=torch.long, device=dev), max_len)
        if mtp and self.mtp_head is not None:
            st.extra["mtp"] = ModelState([self.mtp_head.block.new_state(batch, max_len, dt, dev)],
                                         torch.zeros(batch, dtype=torch.long, device=dev), max_len)
        return st

    def _ctx(self, state: ModelState, rows, T: int) -> Ctx:
        if rows is not None:
            rows = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        start = state.lengths if rows is None else state.lengths[rows]
        sh = start.tolist()  # the one host sync per forward; layers read start.oops_host instead of syncing
        if max(sh) + T > state.max_len:
            raise ValueError(f"state overflow: {max(sh)} + {T} > max_len {state.max_len}")
        pos = (start[:, None] + torch.arange(T, device=self.device)[None]).float()
        rope = {}
        for R, inv in self._inv_freq.items():
            f = pos[..., None] * inv
            emb = torch.cat([f, f], -1)
            rope[R] = (emb.cos().to(self.cfg.dtype), emb.sin().to(self.cfg.dtype))
        cs = start.clone()
        cs.oops_host = tuple(sh)
        return Ctx(start=cs, rows=rows, T=T, rope=rope)

    @staticmethod
    def _advance(state, c: Ctx):
        if c.rows is None:
            state.lengths += c.T
        else:
            state.lengths[c.rows] += c.T

    # ------------------------------------------------------------------ forward
    def forward(self, ids: torch.Tensor, state: ModelState, rows=None, logits: str = "all") -> Output:
        """ids [B', T] appended to state rows `rows` (default: all B rows). logits: all | last | none."""
        c = self._ctx(state, rows, ids.shape[1])
        if getattr(self, "vocab_map", None) is not None:
            ids = self.vocab_map[ids]
        x = self.embed[ids]
        for blk, st in zip(self.layers, state.layers):
            x = self._run_block(blk, x, st, c)
        self._advance(state, c)
        h = self.norm(x)
        hs = h if self.cfg.mtp_hidden == "normed" else x
        if logits == "none":
            return Output(None, hs)
        return Output(ops.lm_head(h if logits == "all" else h[:, -1:], self.lm_head), hs)

    def mtp(self, hidden: torch.Tensor, next_ids: torch.Tensor, state: ModelState, rows=None,
            logits: str = "all") -> Output:
        """MTP draft: hidden [B', T, d] = main-model Output.hidden at positions i, next_ids [B', T] = tokens i+1.
        Returns logits for tokens i+2. `state` is the MTP state (main_state.extra['mtp'])."""
        c = self._ctx(state, rows, next_ids.shape[1])
        h = self.mtp_head(self.embed[next_ids], hidden, state.layers[0], c)
        self._advance(state, c)
        if logits == "none":
            return Output(None, h)
        return Output(ops.lm_head(h if logits == "all" else h[:, -1:], self.lm_head), h)

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, n_new: int, state: ModelState | None = None) -> torch.Tensor:
        """Greedy decode. ids [B, T] (equal-length rows). Returns new tokens [B, n_new]."""
        state = state or self.new_state(ids.shape[0], ids.shape[1] + n_new, mtp=False)
        tok = self(ids, state, logits="last").logits[:, -1].argmax(-1)
        out = [tok]
        for _ in range(n_new - 1):
            tok = self(tok[:, None], state, logits="last").logits[:, -1].argmax(-1)
            out.append(tok)
        return torch.stack(out, 1)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, path: str | Path, spec: ArchSpec | None = None, select: dict | None = None,
                        device="cuda", keep_fp32: bool = True, cfg: ModelConfig | None = None,
                        load_mtp: bool = True) -> "OopsModel":
        """Build `spec` (default: the parent's own spec) and fill it from the HF checkpoint at `path`.
        select: {layer index | "mtp" | "vocab": {...}} with kept indices: "ffn", "q_heads", "kv_heads",
        "k_heads", "v_heads" and "parent" (source layer; or spec.meta["parent_layers"]); "vocab": row indices.
        keep_fp32: tensors stored in fp32 in the checkpoint (A_log, GDN norm) stay fp32."""
        path = Path(path)
        from oops.model.variant import resolve as _variant
        wpath, var = _variant(path)
        hf_cfg = json.loads((wpath / "config.json").read_text())
        parent = from_hf_config(hf_cfg, name=wpath.name)
        if var is not None and spec is None:
            spec = from_hf_config(json.loads((path / "config.json").read_text()), name=path.name)
            spec.meta["parent_layers"] = list(var["layers"])
            select = {(int(k) if isinstance(k, str) and k.isdigit() else k): v for k, v in (select or var.get("select") or {}).items()} or None
        spec = spec or parent
        path = wpath
        if not load_mtp and spec.mtp_heads:
            import copy
            spec = copy.deepcopy(spec)
            spec.mtp_heads, spec.mtp_layer = 0, None
        cfg = cfg or ModelConfig.from_hf(hf_cfg, spec.meta)
        with torch.no_grad():
            model = cls(spec, cfg, device)
            if var is not None and var.get("random_init"):
                # timing-only variant (HWOPT): an architecture that has no checkpoint; small random weights, 1-D params 0
                # (zero-centred norms -> unit gain), prompt ids folded into the vocabulary
                g = torch.Generator(device=device).manual_seed(0)
                for n_, prm in model.named_parameters():
                    if prm.dim() >= 2:
                        prm.data = torch.empty(prm.shape, dtype=prm.dtype, device=prm.device).normal_(0, 0.02, generator=g)
                    else:
                        prm.data = torch.zeros(prm.shape, dtype=prm.dtype, device=prm.device)
                V = spec.vocab
                model.vocab_map = torch.arange(int(var.get("tokenizer_vocab", 248320)), device=device) % V
                if model.spec.tied:
                    model.lm_head = model.embed
                return model
            ck = HFCheckpoint(path)
            if var is not None:
                from oops.model.variant import LoraCheckpoint, lora_file
                lp = lora_file(var)
                if lp is not None:
                    ck = LoraCheckpoint(ck, torch.load(lp, map_location="cpu", weights_only=False))
            model.load_hf(ck, parent, select or {}, keep_fp32)
        return model

    def load_hf(self, ck: "HFCheckpoint", parent: ArchSpec, select: dict, keep_dtype: bool):
        s, lm = self.spec, ck.lm_prefix
        if s.d_model != parent.d_model:
            raise NotImplementedError("d_model slicing is not supported")
        vocab = select.get("vocab")
        emb = ck.get(lm + "embed_tokens.weight")
        self.vocab_map = None
        if vocab is not None:  # full-vocab ids -> kept rows (dropped ids -> the last kept row)
            vm = torch.full((emb.shape[0],), len(vocab) - 1, dtype=torch.long, device=self.embed.device)
            vm[torch.as_tensor(vocab, device=vm.device)] = torch.arange(len(vocab), device=vm.device)
            self.vocab_map = vm
        _set(self.embed, emb if vocab is None else emb.index_select(0, torch.as_tensor(vocab)), keep_dtype)
        if not s.tied:
            head = ck.get("lm_head.weight") if not parent.tied else emb
            _set(self.lm_head, head if vocab is None else head.index_select(0, torch.as_tensor(vocab)), keep_dtype)
        self.norm.load(lambda n: ck.get(lm + "norm." + n), keep_dtype=keep_dtype)
        pmap = s.meta.get("parent_layers") or list(range(s.n_layers))
        for i, blk in enumerate(self.layers):
            sel = select.get(i, {})
            j = sel.get("parent", pmap[i])
            blk.load(lambda n, j=j: ck.get(f"{lm}layers.{j}.{n}"), sel, parent.layers[j], keep_dtype)
        if self.mtp_head is not None:
            if not parent.mtp_layer:
                raise ValueError("parent has no MTP weights")
            self.mtp_head.load(lambda n: ck.get("mtp." + n), select.get("mtp", {}), parent.mtp_layer, keep_dtype)
        if self.spec.tied:
            self.lm_head = self.embed


class HFCheckpoint:
    """Lazy tensor access to a (sharded) safetensors checkpoint."""

    def __init__(self, path: Path):
        from safetensors import safe_open
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
        else:
            f = self.path / "model.safetensors"
            with safe_open(f, "pt") as h:
                wm = {k: f.name for k in h.keys()}
        self.weight_map = wm
        self._files = {fn: safe_open(self.path / fn, "pt") for fn in set(wm.values())}
        self.lm_prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) \
            else "model."

    def get(self, name: str) -> torch.Tensor:
        return self._files[self.weight_map[name]].get_tensor(name)
