"""Exact bf16 parent reference for dense models that do not fit the 24 GB card (Qwen3.8-27B: 55 GB bf16), RAM-safe.

Weights are never copied into private RAM: every tensor is a zero-copy view of the mmap'd safetensors files
(oops.model.st_mmap -> page cache, shared and reclaimable). Small per-block tensors (norms, conv, A_log, dt_bias)
live on the GPU; the big ones (projections, FFN: ~0.77 GB per block, 48.7 GB in all) and the lm_head (2.5 GB, in
65536-row chunks) are *streamed* through two GPU buffers in every pass: a prefetch thread copies block i+1
mmap -> pinned staging -> GPU (side stream) while block i computes. The embedding stays in the mapping (rows are
gathered on the CPU). One pass costs ~51 GB over the gen3 x4 link (~3.3 GB/s): ~16 s, whatever it computes, so
everything is organised to do as much work per pass as possible ("layer-major"):

* Scoring (loglikelihood / rolling): all sequences of a pass (<= `pass_tokens` tokens) go through block i before
  block i+1 is used; per block only the activations persist (fresh per-call layer state: no state between blocks),
  the head is applied chunk-wise with a running logsumexp / argmax. Same math as the reference forward
  (oops.model OopsModel blocks, right-padded rows: every mixer is causal).
* Generation (greedy): continuous batching of up to B rows (GPU state budget), and *verification of drafts*: every
  pass feeds each row [u_1..u_m | d_1..d_j] (T = m + j = `verify_T`): u = tokens already verified by the parent but
  not yet in the state (the previous pass's accepted drafts + its correction), d = drafts. The output keeps the
  longest prefix of drafts equal to the parent's own argmax plus the parent's next token, so every emitted token is
  the bf16 parent's greedy token given the emitted prefix (exact; only the multi-token evaluation differs from a
  T = 1 step by fp rounding, as with any batched/speculative decode). State rollback = replay: GDN / conv state is
  committed after the m verified tokens only (registry impls "commit" below), KV rows past the committed length are
  rewritten before they are read. New rows are prefilled inside the same pass (their own calls per block).
  Drafts (`DraftSource`): the child's own greedy tokens for the same request when available (a FastDense child eval
  with `draft_db`; positional while the parent agrees, suffix-match re-sync after a divergence), else prompt lookup.
  Drafts never change the output, only the number of passes.
"""
from __future__ import annotations

import hashlib
import json
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from . import fast_moe  # noqa: F401  (registers attn_prefill / attn_decode impl "memeff")
from . import registry as R
from .layers import Ctx, GatedAttention, GatedDeltaNet
from .ref_ops import _attention, _conv, _l2norm, gdn_chunked, gdn_recurrent

BACKEND_VERSION = "oops-parent-dense-1"
COMMIT: dict = {"m": None}   # per-row committed token counts of the current call (LongTensor [B']) or None


# ----------------------------------------------------------------------------------------------- registry impls
@R.register("conv_prefill", impl="commit")
@R.register("conv_decode", impl="commit")
def conv_commit(x, conv_state, w):
    m = COMMIT["m"]
    if m is None:
        return _conv(x, conv_state, w)
    B, T, C = x.shape
    K = w.shape[1]
    xs = torch.cat([conv_state.to(x.dtype), x.transpose(1, 2)], dim=-1)          # [B, C, K-1+T]
    idx = (m[:, None] + torch.arange(K - 1, device=x.device)[None])              # state after m tokens
    conv_state.copy_(xs.gather(2, idx[:, None, :].expand(B, C, K - 1)))
    out = F.conv1d(xs.to(w.dtype), w.unsqueeze(1), groups=C)
    return F.silu(out).to(x.dtype).transpose(1, 2)


@R.register("gdn_prefill", impl="commit")
@R.register("gdn_decode", impl="commit")
def gdn_commit(q, k, v, g, beta, state):
    """Gated delta rule token by token in fp32 (oops.model.ref_ops.gdn_recurrent semantics, matmul form); the state
    keeps the value after COMMIT['m'][b] tokens of row b (0: unchanged)."""
    m = COMMIT["m"]
    if m is None:
        return (gdn_recurrent if q.shape[1] == 1 else gdn_chunked)(q, k, v, g, beta, state)
    out_dtype = v.dtype
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2], v.shape[3]
    q, k = _l2norm(q.float()), _l2norm(k.float())
    if Hv != Hk:
        q, k = q.repeat_interleave(Hv // Hk, dim=2), k.repeat_interleave(Hv // Hk, dim=2)
    q = q * Dk ** -0.5
    v, g, beta = v.float(), g.float(), beta.float()
    S = state.float().clone().view(B * Hv, Dk, Dv)
    out = torch.empty(B, T, Hv, Dv, device=v.device, dtype=torch.float32)
    for t in range(T):
        S.mul_(g[:, t].exp().reshape(B * Hv, 1, 1))
        kt = k[:, t].reshape(B * Hv, 1, Dk)
        kv = torch.bmm(kt, S).view(B, Hv, Dv)
        delta = ((v[:, t] - kv) * beta[:, t, :, None]).reshape(B * Hv, 1, Dv)
        S.baddbmm_(kt.transpose(1, 2), delta)
        out[:, t] = torch.bmm(q[:, t].reshape(B * Hv, 1, Dk), S).view(B, Hv, Dv)
        sel = (m == t + 1)
        if bool(sel.any()):
            state[sel] = S.view(B, Hv, Dk, Dv)[sel].to(state.dtype)
    return out.to(out_dtype)


def _attn_ragged(q, k_cache, v_cache, start, scale, qblock: int = 512):
    """Causal attention of T queries per row at per-row offsets `start` without expanding K/V to all query heads:
    the G query heads of a KV head are folded into the query axis (memory-efficient SDPA backend)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    B, T, H, D = q.shape
    KVH = k_cache.shape[1]
    G = H // KVH
    if bool((start == start[0]).all()):
        if T == 1:
            return _attention(q, k_cache, v_cache, start, scale)
        from .fast_moe import attn_prefill_memeff
        return attn_prefill_memeff(q, k_cache, v_cache, start, scale)
    L = int(start.max()) + T
    k, v = k_cache[:, :, :L], v_cache[:, :, :L]
    qh = q.transpose(1, 2).reshape(B, KVH, G * T, D)
    qpos = (start[:, None] + torch.arange(T, device=q.device)[None]).repeat(1, G)      # [B, G*T] (g-major)
    out = torch.empty_like(qh)
    Lp = (L + 15) // 16 * 16
    kpos = torch.arange(L, device=q.device)
    for a in range(0, G * T, qblock):
        b = min(G * T, a + qblock)
        msk = torch.zeros(B, b - a, Lp, dtype=q.dtype, device=q.device)[:, :, :L]
        msk.masked_fill_(kpos[None, None] > qpos[:, a:b, None], float("-inf"))
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out[:, :, a:b] = F.scaled_dot_product_attention(qh[:, :, a:b], k, v, attn_mask=msk[:, None], scale=scale)
    return out.view(B, KVH, G, T, D).reshape(B, H, T, D).transpose(1, 2)


R.register("attn_prefill", impl="ragged")(_attn_ragged)
R.register("attn_decode", impl="ragged")(_attn_ragged)


def _head_logits(h, W):
    """fp32 logits of the bf16 head GEMM (fp32 accumulate, no final bf16 rounding: bf16 logits have a resolution of
    0.0625-0.125 at typical top logits, i.e. frequent exact top-2 ties whose argmax then depends on the code path)."""
    return torch.mm(h, W.t(), out_dtype=torch.float32)


# ----------------------------------------------------------------------------------------------- streamer
def _big_map(blk) -> list[tuple[torch.nn.Parameter, str]]:
    """(param, HF name under the decoder-layer prefix) of a block's streamed tensors."""
    m, f = blk.mixer, blk.ffn
    if isinstance(m, GatedDeltaNet):
        p = "linear_attn."
        mix = [(m.in_proj_qkv, p + "in_proj_qkv.weight"), (m.in_proj_z, p + "in_proj_z.weight"),
               (m.in_proj_b, p + "in_proj_b.weight"), (m.in_proj_a, p + "in_proj_a.weight"),
               (m.out_proj, p + "out_proj.weight")]
    else:
        p = "self_attn."
        mix = [(m.q_proj, p + "q_proj.weight"), (m.k_proj, p + "k_proj.weight"), (m.v_proj, p + "v_proj.weight"),
               (m.o_proj, p + "o_proj.weight")]
    return mix + [(f.gate, "mlp.gate_proj.weight"), (f.up, "mlp.up_proj.weight"), (f.down, "mlp.down_proj.weight")]


def _small_map(blk) -> list[tuple[torch.nn.Parameter, str, bool]]:
    """(param, HF name, squeeze(1)) of the GPU-resident tensors."""
    m = blk.mixer
    out = [(blk.norm1.weight, "input_layernorm.weight", False), (blk.norm2.weight, "post_attention_layernorm.weight",
                                                                False)]
    if isinstance(m, GatedDeltaNet):
        p = "linear_attn."
        out += [(m.conv_w, p + "conv1d.weight", True), (m.A_log, p + "A_log", False), (m.dt_bias, p + "dt_bias", False),
                (m.norm_w, p + "norm.weight", False)]
    else:
        out += [(m.q_norm.weight, "self_attn.q_norm.weight", False), (m.k_norm.weight, "self_attn.k_norm.weight", False)]
    return out


class DenseStreamer:
    """bf16 OopsModel (meta-built) whose big block tensors and lm_head are streamed per pass (see module doc)."""

    HEAD_CHUNK = 65536

    def __init__(self, path, device="cuda", lossless: str | None = None):
        from oops.ir.hf import from_hf_config
        from .model import ModelConfig, OopsModel
        from .st_mmap import MMapCheckpoint
        self.path = Path(path)
        self.dev = torch.device(device)
        hf_cfg = json.loads((self.path / "config.json").read_text())
        self.cfg = ModelConfig.from_hf(hf_cfg, None, dtype=torch.bfloat16)
        spec = from_hf_config(hf_cfg, name=self.path.name)
        spec.mtp_heads, spec.mtp_layer = 0, None
        self.spec = spec
        self.model = OopsModel(spec, self.cfg, device="meta")
        shapes = [[tuple(p.shape) for p, _ in _big_map(b)] for b in self.model.layers]
        for mod in self.model.modules():  # empty cuda params: .data can then point at GPU buffers / copies
            for nm, p in list(mod._parameters.items()):
                mod._parameters[nm] = torch.nn.Parameter(torch.empty(0, dtype=p.dtype, device=self.dev),
                                                         requires_grad=False)
        self.ck = ck = MMapCheckpoint(self.path)
        lm = ck.lm_prefix
        self.embed = ck.get(lm + "embed_tokens.weight")            # CPU mapping, rows gathered on demand
        self.head = ck.get("lm_head.weight")
        self.norm_w = ck.get(lm + "norm.weight").to(self.dev)
        self.big, sizes, big_names = [], [], []
        for i, blk in enumerate(self.model.layers):
            for p, nm, sq in _small_map(blk):
                t = ck.get(f"{lm}layers.{i}.{nm}")
                p.data = (t.squeeze(1) if sq else t).to(self.dev).clone()
            items = [(p, ck.get(f"{lm}layers.{i}.{nm}")) for p, nm in _big_map(blk)]
            big_names.append([nm for _, nm in _big_map(blk)])
            for sh, (_, t) in zip(shapes[i], items):
                assert sh == tuple(t.shape), (i, sh, tuple(t.shape))
            self.big.append(items)
            sizes.append(sum(t.numel() for _, t in items))
        V = self.head.shape[0]
        self.head_chunks = [(r, min(self.HEAD_CHUNK, V - r)) for r in range(0, V, self.HEAD_CHUNK)]
        n = max(max(sizes), self.HEAD_CHUNK * self.head.shape[1])
        self.gbuf = [torch.empty(n, dtype=torch.bfloat16, device=self.dev) for _ in range(2)]
        self.cstream = torch.cuda.Stream(self.dev)
        # opt-in lossless streaming (OOPS_PARENT_LOSSLESS=1 or a store dir; docs/lossless_stream.md): the compressed
        # unit files are streamed instead (~0.67x the bytes) and decoded on the GPU into gbuf (bit-identical bf16).
        import os
        flag = os.environ.get("OOPS_PARENT_LOSSLESS", "") if lossless is None else lossless
        self.ll = lld = None
        if flag and flag not in ("0", "off", "false"):
            from oops.lossless.stream import DenseLossless, store_dir
            lld = store_dir(flag, self.path.name)
            self.ll = DenseLossless(lld, self.big, self.head_chunks, self.head.shape[1], lm, big_names)
            self.pz = [torch.empty(self.ll.max_bytes, dtype=torch.uint8).pin_memory() for _ in range(2)]
            self.gz = [torch.empty(self.ll.max_bytes, dtype=torch.uint8, device=self.dev) for _ in range(2)]
            self.dstream = torch.cuda.Stream(self.dev)
            self._ll_warmup()
            print(f"parent: lossless streaming from {lld} ({self.ll.bytes_per_pass() / 1e9:.1f} GB/pass)", flush=True)
        else:
            self.pbuf = [torch.empty(n, dtype=torch.bfloat16).pin_memory() for _ in range(2)]
        R_ = next(b.mixer.rotary_dim for b in self.model.layers if isinstance(b.mixer, GatedAttention))
        self.inv_freq = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, R_, 2, dtype=torch.float32, device=self.dev)
                                                       / R_))
        self.R = R_
        self.stats = dict(passes=0, pass_s=0.0, wait_s=0.0, h2d_bytes=0)

    # ---------------------------------------------------------------------- lossless (opt-in)
    def _ll_stage(self, job, b: int):
        """worker side of the lossless path: unit file -> pz[b] -> gz[b] (cstream) -> decode -> gbuf[b] (dstream).
        Returns (event recorded after the decode, bytes moved)."""
        from oops.lossless.gpu import decode_unit
        u = self.ll.unit_of(job)
        src = self.ll.store.data(u)
        n = src.numel()
        self.pz[b][:n].copy_(src)
        with torch.cuda.stream(self.cstream):
            self.gz[b][:n].copy_(self.pz[b][:n], non_blocking=True)
            ce = torch.cuda.Event()
            ce.record(self.cstream)
        with torch.cuda.stream(self.dstream):
            self.dstream.wait_event(ce)
            decode_unit(self.gz[b], self.ll.store.segments(u), self.gbuf[b])
            de = torch.cuda.Event()
            de.record(self.dstream)
        return de, n

    def _ll_warmup(self):
        """compile the decode kernel specialisations (N % 16 == 0 or not) on the main thread, not in the worker."""
        seen = set()
        for job in [("blk", i) for i in range(len(self.model.layers))] + \
                [("head", r0, n) for r0, n in self.head_chunks]:
            flags = {m["N"] % 16 == 0 for m in self.ll.store.segments(self.ll.unit_of(job))}
            if flags <= seen:
                continue
            seen |= flags
            ev, _ = self._ll_stage(job, 0)
            ev.synchronize()

    def verify_lossless(self, jobs=None) -> list:
        """bit-compare decoded GPU units with the raw mmap tensors (H2D of the raw bytes); returns mismatches."""
        bad = []
        jobs = jobs or [("blk", i) for i in range(len(self.model.layers))] + \
            [("head", r0, n) for r0, n in self.head_chunks]
        for job in jobs:
            ev, _ = self._ll_stage(job, 0)
            ev.synchronize()
            srcs = [t for _, t in self.big[job[1]]] if job[0] == "blk" else [self.head[job[1]:job[1] + job[2]]]
            o = 0
            for t in srcs:
                ref = t.reshape(-1).to(self.dev)
                if not torch.equal(self.gbuf[0][o:o + t.numel()].view(torch.int16), ref.view(torch.int16)):
                    bad.append((job, o))
                o += t.numel()
        return bad

    # ---------------------------------------------------------------------- helpers
    def ctx(self, start: torch.Tensor, rows, T: int) -> Ctx:
        pos = (start[:, None] + torch.arange(T, device=self.dev)[None]).float()
        f = pos[..., None] * self.inv_freq
        emb = torch.cat([f, f], -1)
        return Ctx(start=start.clone(), rows=rows, T=T, rope={self.R: (emb.cos().to(torch.bfloat16),
                                                                       emb.sin().to(torch.bfloat16))})

    def embed_rows(self, ids) -> torch.Tensor:
        ids = torch.as_tensor(ids, dtype=torch.long).cpu()
        return self.embed[ids.reshape(-1)].view(*ids.shape, -1).to(self.dev)

    def final_norm(self, x):
        return R.call("rmsnorm", x, self.norm_w, self.cfg.eps, self.cfg.norm_offset)

    # ---------------------------------------------------------------------- one streamed pass
    def run_pass(self, layer_fn, head_fn=None):
        """Stream every block (and, with head_fn, the lm_head chunks) through the GPU once.
        layer_fn(i, blk): compute with block i resident. head_fn(r0, W [n, d] bf16 view): vocab rows r0..r0+n."""
        jobs = [("blk", i) for i in range(len(self.model.layers))]
        if head_fn is not None:
            jobs += [("head", r0, n) for r0, n in self.head_chunks]
        ready = [threading.Event() for _ in jobs]
        done_ev = [None] * len(jobs)
        done_set = [threading.Event() for _ in jobs]
        h2d_ev = [torch.cuda.Event() for _ in jobs]
        err = []
        moved = [0]
        t0 = time.time()

        def worker():
            try:
                for j, job in enumerate(jobs):
                    b = j % 2
                    if j >= 2:
                        done_set[j - 2].wait()
                        done_ev[j - 2].synchronize()          # compute that used gbuf[b] finished
                        h2d_ev[j - 2].synchronize()           # pbuf[b] no longer read by the previous H2D
                    if self.ll is not None:
                        h2d_ev[j], nb = self._ll_stage(job, b)
                        moved[0] += nb
                        ready[j].set()
                        continue
                    srcs = [t for _, t in self.big[job[1]]] if job[0] == "blk" else \
                        [self.head[job[1]:job[1] + job[2]]]
                    o = 0
                    for t in srcs:
                        n = t.numel()
                        self.pbuf[b][o:o + n].copy_(t.reshape(-1))
                        o += n
                    with torch.cuda.stream(self.cstream):
                        self.gbuf[b][:o].copy_(self.pbuf[b][:o], non_blocking=True)
                        h2d_ev[j].record(self.cstream)
                    moved[0] += 2 * o
                    ready[j].set()
            except BaseException as e:  # noqa: BLE001
                err.append(e)
                for r in ready:
                    r.set()

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        cur = torch.cuda.current_stream()
        tw = 0.0
        try:
            for j, job in enumerate(jobs):
                b = j % 2
                tq = time.time()
                ready[j].wait()
                tw += time.time() - tq
                if err:
                    raise err[0]
                cur.wait_event(h2d_ev[j])
                buf = self.gbuf[b]
                if job[0] == "blk":
                    i = job[1]
                    o = 0
                    for p, t in self.big[i]:
                        p.data = buf[o:o + t.numel()].view(t.shape)
                        o += t.numel()
                    layer_fn(i, self.model.layers[i])
                    for p, t in self.big[i]:
                        p.data = torch.empty(0, dtype=torch.bfloat16, device=self.dev)
                else:
                    r0, n = job[1], job[2]
                    head_fn(r0, buf[:n * self.head.shape[1]].view(n, self.head.shape[1]))
                ev = torch.cuda.Event()
                ev.record(cur)
                done_ev[j] = ev
                done_set[j].set()
        finally:
            for j in range(len(jobs)):  # release the worker if we bail out
                if not done_set[j].is_set():
                    e = torch.cuda.Event()
                    e.record(cur)
                    done_ev[j] = e
                    done_set[j].set()
            th.join()
        torch.cuda.synchronize()
        self.stats["passes"] += 1
        self.stats["pass_s"] += time.time() - t0
        self.stats["wait_s"] += tw
        self.stats["h2d_bytes"] += moved[0]


# ----------------------------------------------------------------------------------------------- drafts
class DraftSource:
    """Drafts for one generation row: the child's greedy continuation (positional while the parent's output equals
    the child's, then suffix-match re-sync against prompt + child output), else prompt lookup on prompt + output."""

    def __init__(self, prompt: list[int], child: list[int] | None, min_match: int = 3, max_match: int = 24):
        self.prompt, self.child = prompt, child or []
        self.min_match, self.max_match = min_match, max_match
        self.ref = prompt + self.child
        self.idx: dict = {}
        for e in range(2, len(self.ref)):
            self.idx.setdefault((self.ref[e - 2], self.ref[e - 1], self.ref[e]), []).append(e)

    def propose(self, gen: list[int], j: int) -> list[int]:
        if j <= 0:
            return []
        n = len(gen)
        if self.child and gen == self.child[:n]:
            return self.child[n:n + j]
        hist = self.prompt + gen
        if len(hist) < 3:
            return []
        best, best_len = None, 0
        for src, idx in ((self.ref, self.idx), (hist, None)):
            if idx is None:   # lookup in the generated part (the prompt is indexed in self.idx), most recent first
                key = tuple(hist[-3:])
                lo = max(2, len(self.prompt))
                cands = [e for e in range(len(hist) - 2, lo - 1, -1) if tuple(hist[e - 2:e + 1]) == key][:4]
            else:
                cands = idx.get(tuple(hist[-3:]), [])[-8:][::-1]
            for e in cands:
                if e + 1 >= len(src):
                    continue
                L = 3
                while L < self.max_match and e - L >= 0 and len(hist) - 1 - L >= 0 and src[e - L] == hist[-1 - L]:
                    L += 1
                if L > best_len:
                    best, best_len = (src, e), L
            if best is not None and best_len >= 8:
                break
        if best is None or best_len < self.min_match:
            return []
        src, e = best
        return src[e + 1:e + 1 + j]


# ----------------------------------------------------------------------------------------------- eval Model
try:
    from oops.eval.model import HFModel as _HFModel
except Exception:  # noqa: BLE001
    _HFModel = object


class ChunkBudget(Exception):
    """Raised between passes once the lock-hold budget is used (finished requests are cached)."""


@dataclass
class ParentDenseModel(_HFModel):
    """oops.eval Model for the streamed bf16 parent. Generation and scoring results are cached per request in
    `partial_cache` (sqlite), so a chunk that hits `budget_s` (ChunkBudget) loses at most one pass."""
    max_length: int = 40_960
    verify_T: int = 24
    state_budget_gb: float = 15.0
    max_batch: int = 96
    pass_tokens: int = 400_000
    call_tokens: int = 16_384
    prefill_chunk: int = 8192
    budget_s: float = 0.0
    draft_db: str | None = None
    partial_cache: str | None = None
    stats: dict = field(default_factory=lambda: dict(forward_tokens=0, generated_tokens=0, gen_passes=0,
                                                     gen_rows=0, drafted=0, accepted=0, score_passes=0))

    def __post_init__(self):
        from transformers import AutoTokenizer
        from oops.eval.model import hash_weights
        self.torch = torch
        self.name = self.name or f"{Path(self.path).name}@bf16-streamed"
        self.dtype = "bf16 (streamed from mmap)"
        self.tok = AutoTokenizer.from_pretrained(self.path)
        t0 = time.time()
        self.S = DenseStreamer(self.path)
        print(f"parent (streamed) ready in {time.time() - t0:.0f}s", flush=True)
        self._t_start = time.time()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.doc_start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self._fp = hashlib.sha256(f"{BACKEND_VERSION}|{hash_weights(self.path)}|torch{torch.__version__}".encode()
                                  ).hexdigest()[:24]
        pc = Path(self.partial_cache or (Path(__file__).resolve().parents[2] / "data/evals/cache"))
        pc.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(pc / f"partial_{self._fp}.sqlite")
        self.db.execute("create table if not exists c (k text primary key, v text)")
        self.ddb = sqlite3.connect(self.draft_db) if self.draft_db and Path(self.draft_db).exists() else None

    def fingerprint(self) -> str:
        return self._fp

    def _budget(self):
        if self.budget_s and time.time() - self._t_start > self.budget_s:
            raise ChunkBudget()

    # ---------------------------------------------------------------------- scoring (layer-major)
    @staticmethod
    def _skey(seq, cand) -> str:
        return hashlib.sha256(json.dumps(["s1", seq[0], seq[1], cand]).encode()).hexdigest()

    def _score(self, seqs, cands=None):
        cands = cands or {}
        out: list = [None] * len(seqs)
        keys = [self._skey(s, cands.get(i)) for i, s in enumerate(seqs)]
        for i, k in enumerate(keys):
            row = self.db.execute("select v from c where k = ?", (k,)).fetchone()
            if row:
                v = json.loads(row[0])
                out[i] = (v[0], v[1], tuple(v[2]) if v[2] is not None else None)
        todo = sorted((i for i in range(len(seqs)) if out[i] is None), key=lambda i: (-len(seqs[i][0]), i))
        while todo:
            self._budget()
            # one pass: microbatches (right-padded, <= call_tokens) until pass_tokens
            mbs, used = [], 0
            while todo and used < self.pass_tokens:
                L = len(seqs[todo[0]][0]) - 1
                bs = max(1, min(64, self.call_tokens // max(L, 1)))
                mb = todo[:bs]
                todo = todo[bs:]
                mbs.append(mb)
                used += L * len(mb)
            res = self._score_pass([seqs[j] for mb in mbs for j in mb], [cands.get(j) for mb in mbs for j in mb],
                                   [len(mb) for mb in mbs])
            flat = [j for mb in mbs for j in mb]
            for j, r in zip(flat, res):
                out[j] = r
                self.db.execute("insert or replace into c values (?, ?)", (keys[j], json.dumps(r)))
            self.db.commit()
            self.stats["score_passes"] += 1
            print(f"  [parent score] pass {self.stats['score_passes']}: {len(flat)} seqs, {used} tokens, "
                  f"{len(todo)} left", flush=True)
        return out

    @torch.no_grad()
    def _score_pass(self, seqs, cands, mb_sizes):
        S, dev = self.S, self.S.dev
        xs, metas, o = [], [], 0
        for n in mb_sizes:
            part = seqs[o:o + n]
            L = len(part[0][0]) - 1
            ids = torch.full((n, L), self.pad_id, dtype=torch.long)
            for r, (t, _) in enumerate(part):
                ids[r, :len(t) - 1] = torch.tensor(t[:-1])
            xs.append(S.embed_rows(ids))
            metas.append((o, n, L))
            o += n
        ctxs = [S.ctx(torch.zeros(n, dtype=torch.long, device=dev), None, L) for _, n, L in metas]

        def layer_fn(i, blk):
            for k_, (x, c) in enumerate(zip(xs, ctxs)):
                st = blk.new_state(x.shape[0], x.shape[1], torch.bfloat16, dev)
                with R.use(attn_prefill="memeff"):
                    xs[k_] = blk(x, st, c)
                del st
        # targets: per seq the positions n-k .. n-1 (n = len(t) - 1) predicting t[-k:]
        H, T_ids, owner = [], [], []
        stats = None

        def collect():
            nonlocal stats
            for (o_, n, L), x in zip(metas, xs):
                h = S.final_norm(x)
                for r in range(n):
                    t, k = seqs[o_ + r]
                    m = len(t) - 1
                    H.append(h[r, m - k:m])
                    T_ids.append(torch.tensor(t[-k:], device=dev))
                    owner.append(o_ + r)
            xs.clear()
            hh = torch.cat(H)
            tt = torch.cat(T_ids)
            N = hh.shape[0]
            stats = dict(h=hh, t=tt, m=torch.full((N,), -float("inf"), device=dev), s=torch.zeros(N, device=dev),
                         tl=torch.zeros(N, device=dev), am=torch.full((N,), -float("inf"), device=dev),
                         ai=torch.zeros(N, dtype=torch.long, device=dev))
            H.clear()
        cand_lg = {}

        cpos, p_ = [], 0
        for j, (t, k) in enumerate(seqs):
            p_ += k
            if cands[j] is not None:
                cpos.append((j, p_ - 1))

        def head_fn(r0, W):
            if stats is None:
                collect()
            hh, tt = stats["h"], stats["t"]
            for a in range(0, hh.shape[0], 4096):
                b = min(hh.shape[0], a + 4096)
                lg = _head_logits(hh[a:b], W)
                mx, ix = lg.max(-1)
                upd = mx > stats["am"][a:b]
                stats["am"][a:b] = torch.where(upd, mx, stats["am"][a:b])
                stats["ai"][a:b] = torch.where(upd, ix + r0, stats["ai"][a:b])
                m_old = stats["m"][a:b]
                m_new = torch.maximum(m_old, mx)
                stats["s"][a:b] = stats["s"][a:b] * torch.exp(m_old - m_new) + torch.exp(lg - m_new[:, None]).sum(-1)
                stats["m"][a:b] = m_new
                ti = tt[a:b] - r0
                inr = (ti >= 0) & (ti < W.shape[0])
                g = lg.gather(1, ti.clamp(0, W.shape[0] - 1)[:, None])[:, 0]
                stats["tl"][a:b] = torch.where(inr, g, stats["tl"][a:b])
                for j, f in cpos:
                    if a <= f < b:
                        cc = cands[j]
                        ct = torch.tensor(cc, device=dev)
                        loc = ct - r0
                        ok = (loc >= 0) & (loc < W.shape[0])
                        if bool(ok.any()):
                            cl = cand_lg.setdefault(j, torch.full((len(cc),), float("nan"), device=dev))
                            cl[ok] = lg[f - a, loc[ok]]
                del lg
        S.run_pass(layer_fn, head_fn)
        lse = stats["m"] + stats["s"].log()
        lp = (stats["tl"] - lse).tolist()
        gr = (stats["ai"] == stats["t"]).tolist()
        lse_l, am_l = lse.tolist(), stats["am"].tolist()
        out, p = [], 0
        for j, (t, k) in enumerate(seqs):
            co = None
            if cands[j] is not None:
                f = p + k - 1
                cl = cand_lg[j]
                co = ((cl - lse_l[f]).tolist(), (cl >= am_l[f]).tolist())
            out.append((lp[p:p + k], gr[p:p + k], co))
            p += k
            self.stats["forward_tokens"] += len(t) - 1
        return out

    # ---------------------------------------------------------------------- generation (verified drafts)
    @staticmethod
    def _gkey(rq) -> str:
        from dataclasses import asdict
        return hashlib.sha256(("gen-d1" + json.dumps(asdict(rq), sort_keys=True)).encode()).hexdigest()

    def _child_tokens(self, rq):
        if self.ddb is None:
            return None
        from .fast_dense import draft_key
        row = self.ddb.execute("select toks from d where k = ?", (draft_key(rq.context, rq.max_new_tokens),)).fetchone()
        return json.loads(row[0]) if row else None

    def generate(self, requests):
        from oops.eval.model import cut_at_stop
        from oops.eval.v3t.tasks import THINK_END_TOKENS, visible
        out: list = [None] * len(requests)
        self.last_tokens = {}      # request index -> raw greedy tokens (this call's fresh generations)
        keys = [self._gkey(r) for r in requests]
        for i, k in enumerate(keys):
            row = self.db.execute("select v from c where k = ?", (k,)).fetchone()
            if row:
                out[i] = json.loads(row[0])
        todo = [i for i in range(len(requests)) if out[i] is None]
        if not todo:
            return out
        encs = {i: self.enc(requests[i].context)[-(self.max_length - requests[i].max_new_tokens):] for i in todo}
        todo.sort(key=lambda i: len(encs[i]))
        eos = self.tok.eos_token_id
        think_end = {self.tok.convert_tokens_to_ids(x) for x in THINK_END_TOKENS}

        def finish(i, toks):
            rq = requests[i]
            fz = bool(getattr(rq, "think_prefix", False))
            ends = {eos} | (think_end if fz else set())
            cut = [p for p, x in enumerate(toks) if x in ends]
            if cut:
                toks = toks[:cut[0]]
            self.last_tokens[i] = list(toks)
            self.stats["generated_tokens"] += len(toks)
            t = self.tok.decode(toks, skip_special_tokens=True)
            if getattr(rq, "strip_think", False):
                t = visible(t, fz)
            out[i] = cut_at_stop(t, tuple(rq.stop))
            self.db.execute("insert or replace into c values (?, ?)", (keys[i], json.dumps(out[i])))
            self.db.commit()
        # waves of similar prompt length (one state allocation each)
        while todo:
            self._budget()
            L0 = len(encs[todo[0]])
            wave = [i for i in todo if len(encs[i]) <= max(2 * L0, L0 + 2048)]
            todo = todo[len(wave):]
            self._gen_wave(requests, encs, wave, finish, eos, think_end)
        return out

    def _rows_for(self, max_len):
        sp = self.S.spec
        gdn = [ly.mixer.hp for ly in sp.layers if ly.mixer.op == "GatedDeltaNet"]
        att = [ly.mixer.hp for ly in sp.layers if ly.mixer.op != "GatedDeltaNet"]
        per_row = sum(h["n_v"] * h["d_k"] * h["d_v"] * 4 + (2 * h["n_k"] * h["d_k"] + h["n_v"] * h["d_v"]) * 3 * 2
                      for h in gdn) + sum(2 * h["n_kv"] * h["d_h"] * 2 * max_len for h in att)
        return max(1, min(self.max_batch, int(self.state_budget_gb * 1e9 // per_row)))

    @torch.no_grad()
    def _gen_wave(self, requests, encs, wave, finish, eos, think_end):
        from oops.eval.v3t.tasks import visible
        from .state import ModelState
        S, dev, Tv = self.S, self.S.dev, self.verify_T
        n_new_max = max(requests[i].max_new_tokens for i in wave)
        max_len = max(len(encs[i]) for i in wave) + n_new_max + Tv + 8
        B = min(self._rows_for(max_len), len(wave))
        st = ModelState([b.new_state(B, max_len, torch.bfloat16, dev) for b in S.model.layers],
                        torch.zeros(B, dtype=torch.long, device=dev), max_len)
        pending = list(wave)
        slot = [None] * B         # dict(i, src, gen, u, ends, n_new, stop, vis)
        t_wave = time.time()
        while pending or any(s is not None for s in slot):
            self._budget()
            new = []
            for r in range(B):
                if slot[r] is None and pending:
                    i = pending.pop(0)
                    rq = requests[i]
                    fz = bool(getattr(rq, "think_prefix", False))
                    slot[r] = dict(i=i, src=DraftSource(encs[i], self._child_tokens(rq)), gen=[], u=list(encs[i]),
                                   ends={eos} | (think_end if fz else set()), n_new=rq.max_new_tokens,
                                   stop=tuple(rq.stop),
                                   vis=(lambda t, fz=fz: visible(t, fz)) if getattr(rq, "strip_think", False)
                                   else (lambda t: t))
                    new.append(r)
                    for s_ in st.layers:              # fresh row state
                        if hasattr(s_, "ssm"):
                            s_.conv[r].zero_()
                            s_.ssm[r].zero_()
                    st.lengths[r] = 0
            act = [r for r in range(B) if slot[r] is not None and r not in new]
            # verify-group inputs (all B rows; idle / new rows: commit 0, pad tokens)
            xv = torch.full((B, Tv), self.pad_id, dtype=torch.long)
            commit = torch.zeros(B, dtype=torch.long)
            drafts = {}
            for r in act:
                s = slot[r]
                j = Tv - len(s["u"])
                d = s["src"].propose(s["gen"], j)
                drafts[r] = d
                row = s["u"] + d
                xv[r, :len(row)] = torch.tensor(row)
                commit[r] = len(s["u"])
                self.stats["drafted"] += len(d)
            ndraft = {}
            for r in new:
                d = slot[r]["src"].propose([], Tv - 1)
                drafts[r] = d
                ndraft[r] = d
            start_v = st.lengths.clone()
            commit_d = commit.to(dev)
            cv = S.ctx(start_v, None, Tv) if act else None
            xv_h = S.embed_rows(xv) if act else None
            # new rows: prompt (committed) in chunks, then [last prompt pos | drafts] read for logits
            xp = {r: S.embed_rows(torch.tensor([slot[r]["u"]])) for r in new}
            xd = {r: S.embed_rows(torch.tensor([ndraft[r]])) for r in new if ndraft[r]}
            rows_t = {r: torch.tensor([r], device=dev) for r in new}
            C = self.prefill_chunk
            pctx = {r: [(a, min(len(slot[r]["u"]), a + C), S.ctx(torch.tensor([a], device=dev), rows_t[r],
                                                                  min(len(slot[r]["u"]), a + C) - a))
                        for a in range(0, len(slot[r]["u"]), C)] for r in new}
            dctx = {r: S.ctx(torch.tensor([len(slot[r]["u"])], device=dev), rows_t[r], len(ndraft[r]))
                    for r in new if ndraft[r]}
            xp_last = {}

            def layer_fn(i, blk):
                nonlocal xv_h
                ls = st.layers[i]
                if act:
                    COMMIT["m"] = commit_d
                    try:
                        with R.use(conv_prefill="commit", conv_decode="commit", gdn_prefill="commit",
                                   gdn_decode="commit", attn_prefill="ragged", attn_decode="ragged"):
                            xv_h = blk(xv_h, ls, cv)
                    finally:
                        COMMIT["m"] = None
                for r in new:
                    x = xp[r]
                    ys = []
                    for a, b, c in pctx[r]:
                        with R.use(attn_prefill="memeff"):
                            ys.append(blk(x[:, a:b], ls, c))
                    xp[r] = torch.cat(ys, 1) if len(ys) > 1 else ys[0]
                    if r in xd:
                        COMMIT["m"] = torch.zeros(1, dtype=torch.long, device=dev)
                        try:
                            with R.use(conv_prefill="commit", conv_decode="commit", gdn_prefill="commit",
                                       gdn_decode="commit", attn_prefill="ragged", attn_decode="ragged"):
                                xd[r] = blk(xd[r], ls, dctx[r])
                        finally:
                            COMMIT["m"] = None
            # positions whose argmax is needed: verify rows: u[-1] .. end; new rows: last prompt pos + drafts
            am = {}

            def head_fn(r0, W):
                if "h" not in am:
                    hs, own = [], []
                    if act:
                        hv = S.final_norm(xv_h)
                        for r in act:
                            m = int(commit[r])
                            hs.append(hv[r, m - 1:])
                            own.append((r, hs[-1].shape[0]))
                    for r in new:
                        h = S.final_norm(xp[r][:, -1:])[0]
                        if r in xd:
                            h = torch.cat([h, S.final_norm(xd[r])[0]])
                        hs.append(h)
                        own.append((r, h.shape[0]))
                    xp.clear()
                    xd.clear()
                    am["h"] = torch.cat(hs)
                    am["own"] = own
                    N = am["h"].shape[0]
                    am["v"] = torch.full((N,), -float("inf"), device=dev)
                    am["i"] = torch.zeros(N, dtype=torch.long, device=dev)
                h = am["h"]
                for a in range(0, h.shape[0], 4096):
                    lg = _head_logits(h[a:a + 4096], W)
                    mx, ix = lg.max(-1)
                    upd = mx > am["v"][a:a + 4096]
                    am["v"][a:a + 4096] = torch.where(upd, mx, am["v"][a:a + 4096])
                    am["i"][a:a + 4096] = torch.where(upd, ix + r0, am["i"][a:a + 4096])
            S.run_pass(layer_fn, head_fn)
            self.stats["gen_passes"] += 1
            ys = am["i"].tolist()
            st.lengths += commit_d
            for r in new:
                st.lengths[r] = len(slot[r]["u"])
            p = 0
            n_emit = 0
            for r, n in am["own"]:
                y = ys[p:p + n]
                p += n
                s = slot[r]
                d = drafts[r]
                a = 0
                while a < len(d) and d[a] == y[a]:
                    a += 1
                emit = d[:a] + [y[a]]
                self.stats["accepted"] += a
                s["gen"] += emit
                s["u"] = emit
                n_emit += len(emit)
                g = s["gen"]
                hit = [q for q, x in enumerate(g) if x in s["ends"]]
                done = bool(hit) or len(g) >= s["n_new"]
                if not done and s["stop"]:
                    done = any(x in s["vis"](self.tok.decode(g, skip_special_tokens=True)) for x in s["stop"])
                if done:
                    finish(s["i"], g[:hit[0] + 1] if hit else g[:s["n_new"]])
                    self.stats["gen_rows"] += 1
                    slot[r] = None
                    st.lengths[r] = 0      # idle rows still run (commit 0) in the verify group
            el = time.time() - t_wave
            if self.stats["gen_passes"] % 4 == 0 or not pending:
                print(f"  [parent gen] pass {self.stats['gen_passes']}: B={B} active {len(act)} new {len(new)} "
                      f"emitted {n_emit} ({n_emit / max(1, len(act) + len(new)):.2f}/row) pending {len(pending)} "
                      f"wave {el:.0f}s", flush=True)
        del st
        torch.cuda.empty_cache()
