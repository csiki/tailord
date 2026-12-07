"""FastDense: the dense FastModel decode path for checkpoints whose fp16 reference does not fit the GPU
(Qwen3.8-27B: 55 GB bf16 on a 24 GB card). Opt-in; FastModel itself is unchanged.

    from oops.model.fast_dense import FastDense
    fm = FastDense.from_pretrained("models/hf/Qwen3.8-27B", qckpt=".../qweights_head8.pt", max_len=32768)
    fm.build(); toks = fm.generate_spec(prompt_ids, 256, k=3)

What differs from FastModel (same step programs, kernels, MTP-k / replay / ranked draft head, tuning table):
* No dense reference on the GPU: the reference runner (`self.ref`, OopsModel built on the meta device) holds the
  *quantized* weights as QTensor row views of the fused kernel QWeights (dequantized per matrix on use, like
  FastMoE), so prefill / scoring / "reference at the same quantization" run from ~17-20 GB.
* Loading reads the HF checkpoint zero-copy (oops.model.st_mmap: page cache, no private 55 GB copy) and the qckpt
  with torch.load(mmap=True); keys present in the qckpt are never read from the HF files.
* Prefill is chunked (FastMoE.prefill: `prefill_chunk` tokens, memory-efficient attention); _snapshot is light
  (KV caches are GBs at long context).
`OOpSDenseModel` is the matching eval backend (oops.model.eval_backend.OOpSModel with this loader); it can also
record each request's raw greedy tokens (`draft_db`), which the bf16 parent (oops.model.parent_dense) uses as
verification drafts.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import torch

from oops.ir.hf import from_hf_config
from oops.kernels.quant import QWeight, quantize

from .fast import K_MAX, PRESETS, FastModel, _prefill_mode
from .fast_moe import FastMoE, _swap  # noqa: F401  (also registers attn_prefill/attn_decode impl "memeff")
from .layers import GatedAttention, GatedDeltaNet, SwiGLU
from .model import ModelConfig, OopsModel
from .qckpt import from_dict
from .qtensor import QTensor, _row_view


def load_qckpt_mmap(path, device="cuda") -> dict:
    """oops.model.qckpt.load_qckpt without the private CPU copy (torch.load(mmap=True) -> page cache)."""
    path = Path(path)
    if path.is_dir():
        path = path / "qweights.pt"
    obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    out = {k: from_dict(v, device) for k, v in obj["weights"].items()}
    if obj.get("norms"):
        out["norms"] = {k: v.to(device) for k, v in obj["norms"].items()}
    del obj
    return out


class FastDense(FastModel):
    prefill = FastMoE.prefill          # chunked reference prefill (no super() inside: safe to borrow)
    k_limit = FastMoE.k_limit          # attention verify: <= 64 query rows per KV head
    _fast_chunk = FastMoE._fast_chunk  # opt-in prefill="fast" chunk size

    def __init__(self, ref: OopsModel, hf_path, precision: str = "int4", max_len: int = 4096, group: int = 128,
                 sym: bool = False, mtp: bool = True, qckpt=None, draft_rank=None, draft_top: int = 16384,
                 draft_ctx: int = 8192, draft_vocab: int | None = None, prefill_chunk: int = 4096, device="cuda",
                 mtp_fmt: str | None = None, prefill: str | None = None, prefill_chunk_fast: int | None = None):
        if precision not in PRESETS:
            raise ValueError(precision)
        self.prefill_mode = _prefill_mode(prefill)  # opt-in "fast" (oops.model.prefill_fast); env OOPS_PREFILL
        self.prefill_chunk_fast = prefill_chunk_fast
        self.hf_path = Path(hf_path)
        self.dev = torch.device(device)
        self.qck = load_qckpt_mmap(qckpt, self.dev) if qckpt else {}
        self.qckpt_path = qckpt
        self.ref, self.precision, self.max_len = ref, precision, max_len
        self.fmt = PRESETS[precision]
        self.auto_k_max = 3 if precision == "int8" else K_MAX
        self.group, self.sym = group, sym
        self.cfg = ref.cfg
        self.has_mtp = mtp and ref.mtp_head is not None
        self.draft_vocab = min(draft_vocab or ref.spec.vocab, ref.spec.vocab)
        self.spec = ref.spec
        self.draft_rank, self.draft_top, self.draft_ctx = draft_rank, draft_top, draft_ctx
        self.prefill_chunk = prefill_chunk
        self.mtp_fmt = mtp_fmt  # MTP block linears when not in the qckpt (default: the preset's linear format)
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
        self._init_head(None)  # "full" (default) or "pruned" (env OOPS_HEAD), see FastModel._init_head

    int8_mma_safe = True  # int8 GEMVs on the fp32-accumulating tensor-core path (see FastModel._gemv)

    @classmethod
    def from_pretrained(cls, path, precision="int4", max_len=4096, device="cuda", mtp=True, **kw) -> "FastDense":
        hf_cfg = json.loads((Path(path) / "config.json").read_text())
        cfg = ModelConfig.from_hf(hf_cfg, None, dtype=torch.float16)
        spec = from_hf_config(hf_cfg, name=Path(path).name)
        if not mtp:
            spec.mtp_heads, spec.mtp_layer = 0, None
        ref = OopsModel(spec, cfg, device="meta")
        return cls(ref, path, precision, max_len, mtp=mtp, device=device, **kw)

    # ------------------------------------------------------------------------------- loading
    def _qw(self, key: str, rows_fn, fmt: str | None = None) -> QWeight:
        if key in self.qck:
            return self.qck.pop(key)
        w = rows_fn()
        fmt = fmt or self.fmt["linear"]
        CH = 8192
        parts = [quantize(w[r:r + CH].to(self.dev, torch.float16).float(), fmt, group=self.group, sym=self.sym)
                 for r in range(0, w.shape[0], CH)]
        del w
        if len(parts) == 1:
            return parts[0]
        p0 = parts[0]
        return QWeight(fmt, sum(q.N for q in parts), p0.K, torch.cat([q.data for q in parts]),
                       scale=torch.cat([q.scale for q in parts]) if p0.scale is not None else None,
                       sz=torch.cat([q.sz for q in parts]) if p0.sz is not None else None, group=p0.group, sym=p0.sym)

    def _views(self, qw: QWeight, mod, names_rows):
        o = 0
        for name, n in names_rows:
            _swap(mod, name, QTensor(_row_view(qw, o, n), (n, qw.K), torch.float16))
            o += n
        assert o == qw.N, (names_rows, qw.N)

    def _small(self, t: torch.Tensor, keep_fp32: bool = True) -> torch.Tensor:
        t = t.to(self.dev)
        return t if (keep_fp32 and t.dtype == torch.float32) else t.half()

    def _load_block(self, blk, get, pre: str, fmt: str | None = None):
        from .fast import _Layer
        m = blk.mixer

        def cat(*names):  # rows of the fused group, bf16 (mmap) -> quantized on the GPU in _qw
            return lambda: torch.cat([get(n) for n in names], 0)
        if isinstance(m, GatedDeltaNet):
            p = "linear_attn."
            w_in = self._qw(pre + "in", cat(p + "in_proj_qkv.weight", p + "in_proj_z.weight", p + "in_proj_b.weight",
                                            p + "in_proj_a.weight"), fmt)
            w_out = self._qw(pre + "out", lambda: get(p + "out_proj.weight"), fmt)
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
            w_in = self._qw(pre + "in", cat(p + "q_proj.weight", p + "k_proj.weight", p + "v_proj.weight"), fmt)
            w_out = self._qw(pre + "out", lambda: get(p + "o_proj.weight"), fmt)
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
        f = blk.ffn
        assert isinstance(f, SwiGLU), type(f)
        q = "mlp."
        L.w_up = self._qw(pre + "up", lambda: get(q + "up_proj.weight"), fmt)
        L.w_gate = self._qw(pre + "gate", lambda: get(q + "gate_proj.weight"), fmt)
        L.w_down = self._qw(pre + "down", lambda: get(q + "down_proj.weight"), fmt)
        assert L.w_up.fmt == L.w_gate.fmt, "fused gate+up GEMV needs one format"
        _swap(f, "gate", QTensor(L.w_gate, (L.w_gate.N, L.w_gate.K)))
        _swap(f, "up", QTensor(L.w_up, (L.w_up.N, L.w_up.K)))
        _swap(f, "down", QTensor(L.w_down, (L.w_down.N, L.w_down.K)))
        return L

    @torch.no_grad()
    def _quantize_all(self):
        from .st_mmap import MMapCheckpoint
        ref, dev = self.ref, self.dev
        ck = MMapCheckpoint(self.hf_path)
        lm = ck.lm_prefix
        if "norms" in self.qck:
            raise NotImplementedError("AWQ norm folding is not supported by FastDense")
        emb = ck.get(lm + "embed_tokens.weight").to(dev).half()
        _swap(ref, "embed", emb)
        _swap(ref.norm, "weight", self._small(ck.get(lm + "norm.weight")))
        self.layers = [self._load_block(blk, lambda n, i=i: ck.get(f"{lm}layers.{i}.{n}"), f"layers.{i}.")
                       for i, blk in enumerate(ref.layers)]
        self.emb = emb
        self.w_lm = self._qw("lm_head", lambda: ck.get("lm_head.weight"), self.fmt["lm_head"])
        _swap(ref, "lm_head", QTensor(self.w_lm, (self.w_lm.N, self.w_lm.K)))
        self.n_final = self._gain(ref.norm)
        if self.has_mtp:
            mh = ref.mtp_head
            get = lambda n: ck.get("mtp." + n)  # noqa: E731
            for nm, src in (("norm_emb", "pre_fc_norm_embedding"), ("norm_hidden", "pre_fc_norm_hidden"),
                            ("norm", "norm")):
                _swap(getattr(mh, nm), "weight", self._small(get(src + ".weight")))
            self.w_fc = self._qw("mtp.fc", lambda: get("fc.weight"))
            _swap(mh, "fc", QTensor(self.w_fc, (self.w_fc.N, self.w_fc.K)))
            self.mtp_layer = self._load_block(mh.block, lambda n: get("layers.0." + n), "mtp.", self.mtp_fmt)
            self.n_mtp = self._gain(mh.norm)
            self.w_mtp_h = mh.norm_hidden.weight.data.half().contiguous()
            self.w_mtp_e = mh.norm_emb.weight.data.half().contiguous()
            self.w_final = ref.norm.weight.data.half().contiguous()
            self.w_mtp_norm = ref.norm.weight.data.half().contiguous()
        rd = {getattr(b.mixer, "rotary_dim", 0) for b in ref._blocks()} - {0}
        ref._inv_freq = {R_: 1.0 / (ref.cfg.rope_theta ** (torch.arange(0, R_, 2, dtype=torch.float32, device=dev) / R_))
                         for R_ in rd}
        left = [k for k in self.qck if k != "norms"]
        assert not left, f"unused checkpoint keys: {left[:8]}"
        meta = [n for n, p in ref.named_parameters() if p.device.type == "meta"]
        assert not meta, f"unloaded params: {meta[:8]}"
        del ck
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------- decode
    def _snapshot(self, light: bool = True):
        return FastModel._snapshot(self, light=True)

    def generate_spec(self, ids, n_new, k=3, *a, k_max: int = 5, ngram_k: int = 7, **kw):
        kl = self.k_limit
        if k != "auto":
            k = min(int(k), kl)
        return FastModel.generate_spec(self, ids, n_new, k, *a, k_max=min(k_max, kl), ngram_k=min(ngram_k, kl), **kw)


def load_fast_dense(path, **kw):
    """bench_spec/replay_bench-compatible loader (drops MoE-only kwargs)."""
    for k in ("moe_fmt", "moe_cfg", "moe_path"):
        kw.pop(k, None)
    return FastDense.from_pretrained(path, **kw)


# ----------------------------------------------------------------------------------------------- eval backend
def draft_key(context: str, max_new: int) -> str:
    return hashlib.sha256(f"draft1|{max_new}|{context}".encode()).hexdigest()


try:
    from .eval_backend import OOpSModel as _OOpSModel
except Exception:  # noqa: BLE001
    _OOpSModel = object


@dataclass
class OOpSDenseModel(_OOpSModel):
    """OOpSModel with FastDense (big dense checkpoints). draft_db: sqlite file that receives each generation
    request's raw greedy token ids (up to and including the end token), keyed by draft_key(context, max_new)."""
    prefill_chunk: int = 4096
    draft_db: str | None = None

    def __post_init__(self):
        from transformers import AutoTokenizer
        self.torch = torch
        tag = self.precision + (f"+{Path(self.qckpt).parent.name}" if self.qckpt else "")
        self.name = self.name or f"{Path(self.path).name}@oops-{tag}"
        self.dtype = f"fp16-act/{self.precision}"
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.fm = FastDense.from_pretrained(self.path, precision=self.precision, max_len=self.max_length + 1024,
                                            group=self.group, sym=self.sym, mtp=self.mtp, qckpt=self.qckpt,
                                            prefill_chunk=self.prefill_chunk)
        self.fm.build()
        self.ref = self.fm.ref
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.doc_start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self._fp = None
        self._db = None
        if self.draft_db:
            Path(self.draft_db).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.draft_db)
            self._db.execute("create table if not exists d (k text primary key, toks text)")

    def generate(self, requests):
        from oops.eval.model import cut_at_stop
        from oops.eval.v3t.tasks import THINK_END_TOKENS as _THINK_END
        from oops.eval.v3t.tasks import visible as _visible
        out = []
        eos = self.tok.eos_token_id
        for rq in requests:
            ids = self.enc(rq.context)[-(self.max_length - rq.max_new_tokens):]
            stop = tuple(rq.stop)
            fence = bool(getattr(rq, "think_prefix", False))
            vis = (lambda t, fence=fence: _visible(t, fence)) if getattr(rq, "strip_think", False) else (lambda t: t)

            def stop_fn(toks, stop=stop, vis=vis):
                return bool(stop) and any(s in vis(self.tok.decode(toks, skip_special_tokens=True)) for s in stop)
            ends = {eos} | ({self.tok.convert_tokens_to_ids(x) for x in _THINK_END} if fence else set())
            toks = self.fm.generate(ids, rq.max_new_tokens, mtp=self.mtp, stop_ids=tuple(ends), stop_fn=stop_fn)
            if self._db is not None:
                self._db.execute("insert or replace into d values (?, ?)",
                                 (draft_key(rq.context, rq.max_new_tokens), json.dumps(toks)))
                self._db.commit()
            cut = [i for i, x in enumerate(toks) if x in ends]
            if cut:
                toks = toks[:cut[0]]
            self.stats["generated_tokens"] += len(toks)
            self.stats["forward_tokens"] += len(ids)
            self.stats["gen_steps"] += self.fm.last_stats["steps"]
            self.stats["gen_accepted"] += self.fm.last_stats["accepted"]
            out.append(cut_at_stop(vis(self.tok.decode(toks, skip_special_tokens=True)), stop))
        return out
