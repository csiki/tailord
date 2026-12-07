"""The `Model` protocol the inner eval talks to, an HF-transformers implementation, and a disk cache.

Any backend (HF transformers today, the OOpS reference runner in `oops/model/` later) only needs:

    name: str
    fingerprint() -> str                                    # changes whenever the weights/numerics change
    loglikelihood(list[LoglikRequest]) -> list[(logprob: float, is_greedy: bool)]
    loglikelihood_rolling(list[RollingRequest]) -> list[(logprob: float, n_tokens: int)]
    generate(list[GenRequest]) -> list[str]                 # greedy; output cut at the first stop string

Requests are plain strings: tokenization belongs to the backend, so a vocab-trimmed child is scored on
the same text as its parent (perplexity is reported in bits per *byte* for the same reason).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class LoglikRequest:
    context: str
    continuation: str


@dataclass(frozen=True)
class RollingRequest:
    text: str


@dataclass(frozen=True)
class GenRequest:
    context: str
    max_new_tokens: int = 256
    stop: tuple[str, ...] = ()


@runtime_checkable
class Model(Protocol):
    name: str

    def fingerprint(self) -> str: ...

    def loglikelihood(self, requests: Sequence[LoglikRequest]) -> list[tuple[float, bool]]: ...

    def loglikelihood_rolling(self, requests: Sequence[RollingRequest]) -> list[tuple[float, int]]: ...

    def generate(self, requests: Sequence[GenRequest]) -> list[str]: ...


def cut_at_stop(text: str, stop: Sequence[str]) -> str:
    idx = [i for s in stop if s and (i := text.find(s)) >= 0]
    return text[: min(idx)] if idx else text


# ----------------------------------------------------------------------------------------------------------
# weight fingerprint (content hash, memoized on (path, size, mtime))
# ----------------------------------------------------------------------------------------------------------
def hash_weights(path: str | Path, patterns=("*.safetensors", "*.bin", "*.pt", "config.json", "tokenizer.json")) -> str:
    import xxhash

    path = Path(path)
    files = sorted({f for p in patterns for f in path.glob(p)})
    if not files:
        raise FileNotFoundError(f"no weight files in {path}")
    memo_p = Path(__file__).resolve().parents[2] / "data" / "evals" / "cache" / "weight_hashes.json"
    memo = json.loads(memo_p.read_text()) if memo_p.exists() else {}
    h = hashlib.sha256()
    for f in files:
        st = f.stat()
        key = f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if key not in memo:
            x = xxhash.xxh3_128()
            with open(f, "rb") as fh:
                while chunk := fh.read(1 << 24):
                    x.update(chunk)
            memo[key] = x.hexdigest()
        h.update(f"{f.name}:{memo[key]}\n".encode())
    memo_p.parent.mkdir(parents=True, exist_ok=True)
    memo_p.write_text(json.dumps(memo, indent=0))
    return h.hexdigest()[:24]


# ----------------------------------------------------------------------------------------------------------
# HF transformers backend
# ----------------------------------------------------------------------------------------------------------
@dataclass
class HFModel:
    path: str
    dtype: str = "bfloat16"
    max_length: int = 40_960
    loglik_token_budget: int = 24_576     # padded tokens per forward for loglik / rolling
    gen_token_budget: int = 48_000        # padded (ctx + new) tokens per generate batch
    max_gen_batch: int = 64
    name: str = ""
    stats: dict = field(default_factory=lambda: dict(forward_tokens=0, generated_tokens=0))

    def __post_init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = self.name or Path(self.path).name
        from oops.model import variant as _variant
        self._variant = _variant.load(self.path)
        wpath = self._variant["base"] if self._variant else self.path
        self.tok = AutoTokenizer.from_pretrained(wpath)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(wpath, dtype=getattr(torch, self.dtype), device_map="cuda")
        if self._variant and self._variant.get("retrofit"):    # QUALITY_V3 retrofit checkpoint (oops/model/retrofit.py)
            from oops.model import retrofit as _rf
            _rf.load_into(self.model, Path(self._variant["dir"]))
        elif self._variant:
            lp = _variant.lora_file(self._variant)
            after = _variant.lora_after_edit(self._variant)
            if lp is not None and not after:
                _variant.merge_lora_hf(self.model, torch.load(lp, map_location="cpu", weights_only=False))
            _variant.apply_hf(self.model, self._variant)
            if lp is not None and after:  # LoRA keys name the edited (pruned, renumbered) modules
                _variant.merge_lora_hf(self.model, torch.load(lp, map_location="cpu", weights_only=False))
        self.model.eval()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        # document-start token for rolling loglik: BOS if the tokenizer has one, else EOS (Qwen convention)
        self.doc_start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self._fp = None

    def fingerprint(self) -> str:
        if self._fp is None:
            import transformers
            self._fp = hashlib.sha256(
                f"hf|{hash_weights(self._variant['base'] if self._variant else self.path)}|"
                f"{json.dumps(self._variant['layers']) + json.dumps(self._variant.get('select', {})) if self._variant else ''}|"
                f"{hash_weights(self._variant['dir'], patterns=('lora.pt',)) if self._variant and (Path(self._variant['dir']) / 'lora.pt').exists() else ''}|"
                f"{hash_weights(self._variant['dir'], patterns=(self._variant['weights'],)) if self._variant and self._variant.get('retrofit') else ''}|"
                f"{self.dtype}|tf{transformers.__version__}|torch{self.torch.__version__}".encode()
            ).hexdigest()[:24]
        return self._fp

    def enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    # -- core: batched forward returning per-position target logprobs for the last K positions -------------
    def _score(self, seqs: list[tuple[list[int], int]], cands: dict | None = None):
        """seqs[i] = (tokens, n_tgt). Returns logprob of tokens[-n_tgt:] given the prefix, and greedy flags.
        cands[i] = token ids: also return (logprob, is_argmax) of each candidate at seq i's last position
        (one forward serves all single-token continuations of a shared context, e.g. MC letters)."""
        cands = cands or {}
        torch = self.torch
        order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i][0]), i))
        out: list = [None] * len(seqs)
        i = 0
        while i < len(order):
            L = len(seqs[order[i]][0]) - 1
            bs = max(1, self.loglik_token_budget // max(L, 1))
            batch = order[i : i + bs]
            i += len(batch)
            K = max(seqs[j][1] for j in batch)
            ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            tgt = torch.full((len(batch), K), 0, dtype=torch.long)
            for r, j in enumerate(batch):
                t = seqs[j][0]
                n = len(t) - 1
                ids[r, L - n :] = torch.tensor(t[:-1])
                mask[r, L - n :] = 1
                k = seqs[j][1]
                tgt[r, K - k :] = torch.tensor(t[-k:])
            n_real = int(mask.sum())
            ids, tgt = ids.cuda(), tgt.cuda()
            mask = mask.cuda() if n_real < mask.numel() else None  # all-ones mask -> None keeps the fast SDPA path
            cand_out = {}
            with torch.inference_mode():
                h = self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -K:]
                h = h.reshape(-1, h.shape[-1])
                t_flat = tgt.reshape(-1)
                lps, grs = [], []
                head = self.model.get_output_embeddings()
                for c in range(0, h.shape[0], 2048):  # chunk the 248K-vocab head: bounded fp32 logits memory
                    lg = head(h[c : c + 2048]).float()
                    tt = t_flat[c : c + 2048]
                    lse = torch.logsumexp(lg, -1)
                    am = lg.argmax(-1)
                    lps.append(lg.gather(-1, tt[:, None])[:, 0] - lse)
                    grs.append(am == tt)
                    for r, j in enumerate(batch):
                        f = r * K + K - 1 - c
                        if j in cands and 0 <= f < lg.shape[0]:
                            ct = torch.tensor(cands[j], device=lg.device)
                            cand_out[j] = ((lg[f, ct] - lse[f]).tolist(), (am[f] == ct).tolist())
                    del lg
                tok_lp = torch.cat(lps).view(len(batch), K).cpu()
                greedy = torch.cat(grs).view(len(batch), K).cpu()
            del h
            self.stats["forward_tokens"] += n_real
            for r, j in enumerate(batch):
                k = seqs[j][1]
                out[j] = (tok_lp[r, K - k :].tolist(), greedy[r, K - k :].tolist(), cand_out.get(j))
        return out

    def loglikelihood(self, requests):
        seqs, splits = [], []
        for rq in requests:
            ctx, cont = rq.context, rq.continuation
            n_sp = len(ctx) - len(ctx.rstrip())
            if n_sp:  # lm-eval convention: move trailing whitespace of the context onto the continuation
                cont, ctx = ctx[-n_sp:] + cont, ctx[:-n_sp]
            whole = self.enc(ctx + cont)
            c = self.enc(ctx)
            if not c:
                c = [self.doc_start]
                whole = c + whole
            n_ctx = len(c)
            # tokenization of ctx+cont may merge across the boundary; trust the whole encoding
            while n_ctx > 0 and whole[:n_ctx] != c[:n_ctx]:
                n_ctx -= 1
            n_ctx = max(1, min(n_ctx, len(whole) - 1))
            toks = whole[-self.max_length:]
            seqs.append((toks, len(whole) - n_ctx))
        # single-token continuations sharing a context -> one forward; everything else deduped by full sequence
        single: dict = {}
        multi: dict = {}
        for s in seqs:
            if s[1] == 1:
                single.setdefault(tuple(s[0][:-1]), {}).setdefault(s[0][-1], None)
            else:
                multi.setdefault((tuple(s[0]), s[1]), None)
        mkeys, skeys = list(multi), list(single)
        work = [(list(k[0]), k[1]) for k in mkeys] + [(list(p) + [next(iter(single[p]))], 1) for p in skeys]
        cands = {len(mkeys) + i: list(single[p]) for i, p in enumerate(skeys)}
        res = self._score(work, cands)
        mtable = {k: (float(sum(r[0])), bool(all(r[1]))) for k, r in zip(mkeys, res)}
        stable = {}
        for i, p in enumerate(skeys):
            lp, gr = res[len(mkeys) + i][2]
            for t, a, b in zip(single[p], lp, gr):
                stable[(p, t)] = (float(a), bool(b))
        return [stable[(tuple(s[0][:-1]), s[0][-1])] if s[1] == 1 else mtable[(tuple(s[0]), s[1])] for s in seqs]

    def loglikelihood_rolling(self, requests, window: int = 4096):
        seqs, owners = [], []
        for qi, rq in enumerate(requests):
            t = self.enc(rq.text)
            pos = 0
            while pos < len(t):  # disjoint windows; window w>0 is conditioned on the previous window tail
                n = min(window, len(t) - pos)
                ctx = [self.doc_start] if pos == 0 else t[max(0, pos - window // 2) : pos]
                seqs.append((ctx + t[pos : pos + n], n))
                owners.append(qi)
                pos += n
        res = self._score(seqs)
        tot = [[0.0, 0] for _ in requests]
        for qi, (lps, _, _), (_, n) in zip(owners, res, seqs):
            tot[qi][0] += float(sum(lps))
            tot[qi][1] += n
        return [tuple(x) for x in tot]

    def generate(self, requests):
        torch = self.torch
        enc = [self.enc(r.context)[-(self.max_length - r.max_new_tokens):] for r in requests]
        # group by identical (max_new_tokens, stop) so one generate() call serves a batch
        order = sorted(range(len(requests)), key=lambda i: (requests[i].max_new_tokens, requests[i].stop, -len(enc[i]), i))
        out: list = [None] * len(requests)
        i = 0
        while i < len(order):
            r0 = requests[order[i]]
            L = len(enc[order[i]])
            bs = max(1, min(self.max_gen_batch, self.gen_token_budget // (L + r0.max_new_tokens)))
            batch = [j for j in order[i : i + bs] if (requests[j].max_new_tokens, requests[j].stop) == (r0.max_new_tokens, r0.stop)]
            i += len(batch)
            ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for r, j in enumerate(batch):
                ids[r, L - len(enc[j]) :] = torch.tensor(enc[j])
                mask[r, L - len(enc[j]) :] = 1
            kw = dict(max_new_tokens=r0.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                      pad_token_id=self.pad_id, eos_token_id=self.tok.eos_token_id)
            if r0.stop:
                kw.update(stop_strings=list(r0.stop), tokenizer=self.tok)
            with torch.inference_mode():
                g = self.model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), **kw)
            g = g[:, L:].cpu()
            for r, j in enumerate(batch):
                row = g[r].tolist()
                if self.pad_id in row and self.pad_id == self.tok.eos_token_id:
                    row = row[: row.index(self.pad_id)]
                self.stats["generated_tokens"] += len(row)
                out[j] = cut_at_stop(self.tok.decode(row, skip_special_tokens=True), requests[j].stop)
            self.stats["forward_tokens"] += int(mask.sum())
        return out


# ----------------------------------------------------------------------------------------------------------
# disk cache: (model fingerprint, request) -> result. Lets a re-run (or a crashed run) resume instantly.
# ----------------------------------------------------------------------------------------------------------
class CachedModel:
    def __init__(self, inner, cache_dir: str | Path):
        self.inner = inner
        self.name = inner.name
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_dir / f"{inner.fingerprint()}.sqlite")
        self.db.execute("create table if not exists c (k text primary key, v text)")
        self.hits = self.misses = 0

    def fingerprint(self):
        return self.inner.fingerprint()

    def _run(self, kind, requests, fn):
        keys = [hashlib.sha256((kind + json.dumps(asdict(r), sort_keys=True)).encode()).hexdigest() for r in requests]
        got = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            q = f"select k, v from c where k in ({','.join('?' * len(chunk))})"
            got.update(dict(self.db.execute(q, chunk).fetchall()))
        miss = sorted({k: i for i, k in enumerate(keys) if k not in got}.values())
        self.hits += len(keys) - len(miss)
        self.misses += len(miss)
        if miss:
            res = fn([requests[i] for i in miss])
            rows = [(keys[i], json.dumps(v)) for i, v in zip(miss, res)]
            self.db.executemany("insert or replace into c values (?, ?)", rows)
            self.db.commit()
            got.update(dict(rows))
        return [json.loads(got[k]) for k in keys]

    def loglikelihood(self, requests):
        return [tuple(x) for x in self._run("ll", requests, self.inner.loglikelihood)]

    def loglikelihood_rolling(self, requests):
        return [tuple(x) for x in self._run("roll", requests, self.inner.loglikelihood_rolling)]

    def generate(self, requests):
        return self._run("gen", requests, self.inner.generate)
