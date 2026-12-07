"""Inner-eval tasks. Each task builds string requests for a `Model`, scores them per item and returns
items [{id, s, w, ...}]; the task score is sum(s*w)/sum(w). Item selection is seeded and fixed.

Category       task                     scoring
knowledge      mmlu_pro                 loglik over option letters A..J (k-shot, same-category exemplars)
knowledge      arc_challenge            loglik over answer texts, acc_norm by byte length
math           gsm8k                    8-shot CoT (lm-eval gsm8k-cot exemplars), greedy, exact match
code           humanevalplus            greedy completion, base+plus tests in a sandbox, pass@1
instruction    ifeval (optional: base)  greedy, lm-eval IFEval checkers, prompt-level strict
long_context   niah/vt @8k,32k; multihop @2k,4k greedy short answer, strict match (see longctx.py)
lm             lm_fineweb_edu, lm_code  bits per byte (lower is better), tokenizer-independent
"""
from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import longctx
from .code_exec import run_many
from .data import load
from .model import GenRequest, LoglikRequest, RollingRequest

LETTERS = "ABCDEFGHIJKLMNOP"


@dataclass
class Task:
    name: str
    category: str
    metric: str = "acc"
    higher_is_better: bool = True
    optional: bool = False

    def config(self) -> dict:
        return asdict(self)

    def run(self, model) -> list[dict]:
        raise NotImplementedError


def _seeded_subset(rows, n, seed, key=None):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [rows[i] for i in sorted(idx[:n])] if n and n < len(rows) else list(rows)


# ------------------------------------------------------------------------------------------------ knowledge
@dataclass
class MMLUPro(Task):
    name: str = "mmlu_pro"
    category: str = "knowledge"
    n: int = 1000
    shots: int = 1
    seed: int = 0

    def items(self):
        rows = load("mmlu_pro_test")
        by = defaultdict(list)
        for r in rows:
            by[r["category"]].append(r)
        # proportional stratified allocation (largest remainder), then a seeded sample within each category
        cats = sorted(by)
        quota = {c: self.n * len(by[c]) / len(rows) for c in cats}
        alloc = {c: int(quota[c]) for c in cats}
        for c in sorted(cats, key=lambda c: -(quota[c] - alloc[c]))[: self.n - sum(alloc.values())]:
            alloc[c] += 1
        out = []
        for c in cats:
            rs = sorted(by[c], key=lambda r: r["id"])
            out += _seeded_subset(rs, alloc[c], f"{self.seed}|{c}")
        return out

    @staticmethod
    def fmt(r, with_answer):
        s = f"Question: {r['question'].strip()}\nOptions:\n"
        s += "".join(f"{LETTERS[i]}. {o}\n" for i, o in enumerate(r["options"]))
        s += "Answer:"
        if with_answer:
            s += f" {LETTERS[r['answer_index']]}\n\n"
        return s

    def run(self, model):
        shots = defaultdict(list)
        for r in load("mmlu_pro_validation"):
            shots[r["category"]].append(r)
        items = self.items()
        reqs, owners = [], []
        for r in items:
            ctx = f"The following are multiple choice questions (with answers) about {r['category']}.\n\n"
            ctx += "".join(self.fmt(s, True) for s in shots[r["category"]][: self.shots]) + self.fmt(r, False)
            for i in range(len(r["options"])):
                reqs.append(LoglikRequest(ctx, f" {LETTERS[i]}"))
                owners.append(r["id"])
        ll = model.loglikelihood(reqs)
        per = defaultdict(list)
        for o, (lp, _) in zip(owners, ll):
            per[o].append(lp)
        return [dict(id=r["id"], s=float(max(range(len(per[r["id"]])), key=per[r["id"]].__getitem__) == r["answer_index"]),
                     w=1.0, cat=r["category"]) for r in items]


@dataclass
class ARCChallenge(Task):
    name: str = "arc_challenge"
    category: str = "knowledge"
    metric: str = "acc_norm"
    n: int = 0  # 0 = all 1172

    def run(self, model):
        items = _seeded_subset(load("arc_challenge_test"), self.n, 0)
        reqs, owners = [], []
        for r in items:
            ctx = f"Question: {r['question']}\nAnswer:"
            for c in r["choices"]:
                reqs.append(LoglikRequest(ctx, f" {c}"))
                owners.append(r["id"])
        ll = model.loglikelihood(reqs)
        per = defaultdict(list)
        for o, (lp, _) in zip(owners, ll):
            per[o].append(lp)
        out = []
        for r in items:
            norm = [lp / len((" " + c).encode()) for lp, c in zip(per[r["id"]], r["choices"])]
            pred = max(range(len(norm)), key=norm.__getitem__)
            out.append(dict(id=r["id"], s=float(r["labels"][pred] == r["answer"]), w=1.0))
        return out


# ------------------------------------------------------------------------------------------------ math
def _gsm8k_fewshot():
    import yaml
    import lm_eval

    p = Path(lm_eval.__file__).parent / "tasks/gsm8k/gsm8k-cot.yaml"
    return yaml.safe_load(p.read_text())["fewshot_config"]["samples"]


def _norm_num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        if v != v or v in (float("inf"), float("-inf")):    # degenerate outputs (e.g. a 400-digit number) never match
            return s
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


@dataclass
class GSM8K(Task):
    name: str = "gsm8k"
    category: str = "math"
    metric: str = "exact_match_flexible"
    n: int = 250
    max_new_tokens: int = 320

    def run(self, model):
        shots = _gsm8k_fewshot()[:8]
        prefix = "".join(f"Q: {s['question']}\nA: {s['target']}\n\n" for s in shots)
        items = _seeded_subset(load("gsm8k_test"), self.n, 0)
        outs = model.generate([GenRequest(prefix + f"Q: {r['question']}\nA:", self.max_new_tokens,
                                          ("Q:", "\n\n", "</s>", "<|im_end|>")) for r in items])
        res = []
        for r, o in zip(items, outs):
            gold = _norm_num(r["answer"])
            m = re.search(r"The answer is (\-?[0-9\.\,]+)", o)
            strict = bool(m) and _norm_num(m.group(1)) == gold
            nums = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", o)
            flex = bool(nums) and _norm_num([x for x in nums[-1] if x][0]) == gold
            res.append(dict(id=r["id"], s=float(flex), w=1.0, strict=float(strict)))
        return res


# ------------------------------------------------------------------------------------------------ code
@dataclass
class HumanEvalPlus(Task):
    name: str = "humanevalplus"
    category: str = "code"
    metric: str = "pass@1_plus"
    n: int = 0  # 0 = all 164
    max_new_tokens: int = 512
    timeout_s: float = 30.0

    def run(self, model):
        items = _seeded_subset(load("humanevalplus"), self.n, 0)
        stop = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert ", '\n"""', "\n```")
        outs = model.generate([GenRequest(r["prompt"], self.max_new_tokens, stop) for r in items])
        progs = [r["prompt"] + o + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n" for r, o in zip(items, outs)]
        res = run_many(progs, self.timeout_s)
        return [dict(id=r["id"], s=float(ok), w=1.0, err=msg[-160:]) for r, (ok, msg) in zip(items, res)]


# ------------------------------------------------------------------------------------------------ instruction
@dataclass
class IFEval(Task):
    name: str = "ifeval"
    category: str = "instruction"
    metric: str = "prompt_level_strict_acc"
    optional: bool = True       # only meaningful for instruct models
    n: int = 200
    max_new_tokens: int = 512
    chat_template: bool = False  # set True for instruct models (the backend's own template is not applied here)

    def run(self, model):
        from lm_eval.tasks.ifeval.utils import process_results

        items = _seeded_subset(load("ifeval"), self.n, 0)
        if self.chat_template:
            ctxs = [f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n" for r in items]
            stop = ("<|im_end|>",)
        else:
            ctxs = [f"{r['prompt']}\n\n" for r in items]
            stop = ("<|endoftext|>",)
        outs = model.generate([GenRequest(c, self.max_new_tokens, stop) for c in ctxs])
        res = []
        for r, o in zip(items, outs):
            doc = dict(r, kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]])
            m = process_results(doc, [o])
            res.append(dict(id=r["key"], s=float(m["prompt_level_strict_acc"]), w=1.0,
                            inst_strict=sum(m["inst_level_strict_acc"]) / len(m["inst_level_strict_acc"]),
                            prompt_loose=float(m["prompt_level_loose_acc"])))
        return res


# ------------------------------------------------------------------------------------------------ long context
@dataclass
class LongCtx(Task):
    name: str = ""
    category: str = "long_context"
    kind: str = "niah_single"
    length: int = 8192
    n: int = 20
    seed: int = 0

    def __post_init__(self):
        self.name = self.name or f"{self.kind}_{self.length // 1024}k"
        self.metric = "jaccard" if self.kind == "vt" else "acc"

    def run(self, model):
        items = longctx.make_items(self.kind, self.length, self.n, self.seed)
        outs = model.generate([GenRequest(it["context"], it["max_new_tokens"], ("\n\n",)) for it in items])
        outs = [(o.strip().split("\n") or [""])[0] for o in outs]  # score the first non-empty line only
        return [dict(id=it["id"], s=longctx.score(it, o), w=1.0, out=o[:80]) for it, o in zip(items, outs)]


# ------------------------------------------------------------------------------------------------ language modeling
@dataclass
class BitsPerByte(Task):
    name: str = ""
    category: str = "lm"
    metric: str = "bits_per_byte"
    higher_is_better: bool = False
    source: str = "ppl_fineweb_edu"
    max_chars: int = 1_500_000
    doc_chars: int = 12_000  # docs are truncated (at a line break when possible) to bound sequence length

    def __post_init__(self):
        self.name = self.name or f"lm_{self.source.removeprefix('ppl_')}"

    def docs(self):
        out, tot = [], 0
        for r in load(self.source):
            t = r["text"]
            if len(t) > self.doc_chars:
                cut = t.rfind("\n", 0, self.doc_chars)
                t = t[: cut if cut > self.doc_chars // 2 else self.doc_chars]
            out.append((r["id"], t))
            tot += len(t)
            if tot >= self.max_chars:
                break
        return out

    def run(self, model):
        docs = self.docs()
        ll = model.loglikelihood_rolling([RollingRequest(t) for _, t in docs])
        res = []
        for (i, t), (lp, ntok) in zip(docs, ll):
            nb = len(t.encode())
            res.append(dict(id=str(i), s=-lp / math.log(2) / nb, w=float(nb), tokens=int(ntok)))
        return res


def default_suite(instruct: bool = False, ifeval: bool | None = None) -> list[Task]:
    """The fixed inner suite. Sizes were set so the parent (Qwen3.5-4B-Base bf16, HF) runs in < 20 min."""
    tasks: list[Task] = [
        BitsPerByte(source="ppl_fineweb_edu", max_chars=1_500_000),
        BitsPerByte(source="ppl_code", max_chars=600_000),
        MMLUPro(n=1000, shots=1),
        ARCChallenge(),
        GSM8K(n=250),
        HumanEvalPlus(),
    ]
    for length, n in ((8192, 20), (32768, 12)):
        for kind in ("niah_single", "niah_multikey", "vt"):
            tasks.append(LongCtx(kind=kind, length=length, n=n))
    # 2-hop QA: the 4B parent is at chance (1/4) from 8k up (0.60 @1k, 0.35 @4k, 0.25 @8k), so it is run
    # where it still discriminates
    for length in (2048, 4096):
        tasks.append(LongCtx(kind="multihop", length=length, n=30))
    if ifeval if ifeval is not None else True:
        tasks.append(IFEval(n=200 if instruct else 100, optional=not instruct, chat_template=instruct))
    return tasks
