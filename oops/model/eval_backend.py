"""`Model`-protocol backend (oops.eval.model) for the OOpS fast runner (oops.model.fast.FastModel), e.g. RTN int8 / int4 children.
(Lives outside oops/eval so the eval suite fingerprint, which hashes oops/eval/*.py, is unchanged.)

    m = OOpSModel("models/hf/Qwen3.5-4B-Base", precision="int4")
    run_suite(CachedModel(m, CACHE_DIR), tasks)

* loglikelihood / loglikelihood_rolling: the request handling (tokenization, context/continuation split, rolling
  windows, single-token candidate sharing) is HFModel's; scoring runs the OOpS reference runner with the
  *dequantized* weights (exactly what the kernels multiply with), batched by right-padding: every mixer is causal
  (softmax attention and the GDN recurrence), so trailing pad tokens never influence real positions.
* generate: greedy on the fast path itself (CUDA-graph decode, MTP self-speculation by default; greedy-exact),
  one request at a time, stopping at EOS / the first stop string.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from oops.eval.model import HFModel, cut_at_stop, hash_weights

from oops.eval.v3t.tasks import THINK_END_TOKENS as _THINK_END
from oops.eval.v3t.tasks import visible as _visible

from . import registry as R

BACKEND_VERSION = "oops-fast-1"


_SERVED_ENVS = ("OOPS_MOE_K", "OOPS_MOE_KDEN", "OOPS_MOE_TAU", "OOPS_MOE_TAU_U", "OOPS_MOE_TAU_G", "OOPS_MOE_LOWBIT_TAU",
                "OOPS_MOE_TAU_CAUSAL", "OOPS_EVAL_SPEC_K")


def _served_tag() -> str:
    """Fingerprint part for the opt-in lossy serving envs (served-k / expert drop) and the eval decode width; empty
    when none is set, so existing caches stay valid."""
    v = [f"{e[5:].lower()}={os.environ[e]}" for e in _SERVED_ENVS if os.environ.get(e)]
    return ("served:" + ",".join(v) + "|") if v else ""


@dataclass
class OOpSModel(HFModel):
    precision: str = "int4"
    group: int = 128
    sym: bool = False
    mtp: bool = True
    moe_fmt: str | None = None  # MoE models: expert format when not in the qckpt (enters the name / fingerprint)
    qckpt: str | None = None  # prequantized checkpoint (oops.model.qckpt); its sha256 enters the fingerprint
    max_length: int = 40_960
    loglik_token_budget: int = 16_384
    max_rows: int = 16
    stats: dict = field(default_factory=lambda: dict(forward_tokens=0, generated_tokens=0, gen_steps=0,
                                                     gen_accepted=0))

    def __post_init__(self):
        import torch
        from transformers import AutoTokenizer

        import json

        from .fast import FastModel
        from .fast_moe import FastMoE

        self.torch = torch
        hf_cfg = json.loads((Path(self.path) / "config.json").read_text())
        FM = FastMoE if hf_cfg.get("text_config", hf_cfg).get("num_experts") else FastModel  # MoE: quantized ref
        tag = self.precision + (f"+moe{self.moe_fmt}" if self.moe_fmt else "") + \
            (f"+{Path(self.qckpt).parent.name}" if self.qckpt else "") + \
            (f"+sh{os.environ['OOPS_MOE_SHARED']}" if FM is FastMoE and os.environ.get("OOPS_MOE_SHARED") else "") + \
            ("+kv8" if FM is FastMoE and os.environ.get("OOPS_KV") == "int8" else "")
        self.name = self.name or f"{Path(self.path).name}@oops-{tag}"
        self.dtype = f"fp16-act/{self.precision}"
        self.tok = AutoTokenizer.from_pretrained(self.path)
        mkw = dict(moe_fmt=self.moe_fmt, prefill_chunk=2048) if FM is FastMoE else {}
        self.fm = FM.from_pretrained(self.path, precision=self.precision, max_len=self.max_length + 1024,
                                            group=self.group, sym=self.sym, mtp=self.mtp, qckpt=self.qckpt, **mkw)
        self.fm.build()
        self.ref = self.fm.ref
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.doc_start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self._fp = None

    def fingerprint(self) -> str:
        if self._fp is None:
            import triton
            qh = ""
            if self.qckpt:
                h = hashlib.sha256()
                with open(self.qckpt, "rb") as f:
                    for blk in iter(lambda: f.read(1 << 24), b""):
                        h.update(blk)
                qh = "|q" + h.hexdigest()
            self._fp = hashlib.sha256(
                f"{BACKEND_VERSION}|{hash_weights(self.path)}|{self.precision}|g{self.group}|sym{int(self.sym)}{qh}|"
                f"{'moe' + self.moe_fmt + '|' if self.moe_fmt else ''}"
                f"{'sh' + self.fm.moe_shared + '|' if getattr(self.fm, 'moe_shared', None) else ''}"
                f"{'kv8|' if getattr(self.fm, 'kv_fmt', 'fp16') == 'int8' else ''}"
                f"{'salt' + os.environ['OOPS_EVAL_SALT'] + '|' if os.environ.get('OOPS_EVAL_SALT') else ''}"
                f"{_served_tag()}"
                f"torch{self.torch.__version__}|triton{triton.__version__}".encode()).hexdigest()[:24]
        return self._fp

    # ------------------------------------------------------------------ scoring (reference path, quantized weights)
    def _score(self, seqs, cands=None):
        cands = cands or {}
        torch = self.torch
        ref = self.ref
        order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i][0]), i))
        out: list = [None] * len(seqs)
        HC = 256  # head rows per chunk: [256, 248k] fp32 = 254 MB (1024 rows = 1 GB OOM'd next to the 20.8 GB 35B build)
        i = 0
        while i < len(order):
            L = len(seqs[order[i]][0]) - 1
            bs = max(1, min(self.max_rows, self.loglik_token_budget // max(L, 1)))  # GDN state: 48 MB / row
            batch = order[i:i + bs]
            i += len(batch)
            ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
            for r, j in enumerate(batch):  # right-padded
                t = seqs[j][0][:-1]
                ids[r, :len(t)] = torch.tensor(t)
            ids = ids.cuda()
            with torch.inference_mode():
                st = ref.new_state(len(batch), L, mtp=False)
                hid = ref(ids, st, logits="none").hidden  # [B, L, d] (final-normed)
                del st
                for r, j in enumerate(batch):
                    t, k = seqs[j]
                    n = len(t) - 1
                    tt = torch.tensor(t[-k:], device=hid.device)
                    lp, gr, co = [], [], None
                    for c0 in range(0, k, HC):  # chunk the 248K-vocab head: bounded fp32 logits memory
                        a, b = n - k + c0, min(n, n - k + c0 + HC)
                        lg = R.call("lm_head", hid[r, a:b], ref.lm_head)  # == F.linear(.).float(); QTensor ok
                        lse = torch.logsumexp(lg, -1)
                        tc = tt[c0:c0 + HC]
                        lp += (lg.gather(-1, tc[:, None])[:, 0] - lse).tolist()
                        gr += (lg.argmax(-1) == tc).tolist()
                        if j in cands and b == n:
                            ct = torch.tensor(cands[j], device=lg.device)
                            co = ((lg[-1, ct] - lse[-1]).tolist(), (lg[-1].argmax() == ct).tolist())
                        del lg
                    out[j] = (lp, gr, co)
                    self.stats["forward_tokens"] += n
            del hid
        return out

    # ------------------------------------------------------------------ generation (fast path)
    def generate(self, requests):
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
            spec_k = int(os.environ.get("OOPS_EVAL_SPEC_K", 0) or 0)
            if spec_k and self.mtp:  # greedy MTP-k on the replay path (the deployment verify width T = k + 1)
                toks = self.fm.generate_spec(ids, rq.max_new_tokens, k=spec_k, stop_ids=tuple(ends), stop_fn=stop_fn)
            else:
                toks = self.fm.generate(ids, rq.max_new_tokens, mtp=self.mtp, stop_ids=tuple(ends), stop_fn=stop_fn)
            cut = [i for i, x in enumerate(toks) if x in ends]
            if cut:
                toks = toks[:cut[0]]
            self.stats["generated_tokens"] += len(toks)
            self.stats["forward_tokens"] += len(ids)
            self.stats["gen_steps"] += self.fm.last_stats["steps"]
            self.stats["gen_accepted"] += self.fm.last_stats["accepted"]
            out.append(cut_at_stop(vis(self.tok.decode(toks, skip_special_tokens=True)), stop))
        return out
