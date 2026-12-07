"""Suite v3 tasks = v2 tasks + LiveCodeBench (code) + code_ll; long_context n=100 per task/length.

Category       task                      n        scoring
lm             lm_fineweb_edu, lm_code   as v1    bits per byte (lower is better)
code_ll        cll_humanevalplus         164      bits/byte of the canonical solution given the HE+ prompt (lower better)
code_ll        cll_mbppplus              378      bits/byte of the reference code given the MBPP+ docstring prompt
knowledge      mmlu_pro 3000, arc_challenge 1172                     (as v2)
math           gsm8k 1319                                            (as v2)
code           humanevalplus 164, mbppplus 378, lcb (all LiveCodeBench lite v1-v6 problems with tests)
long_context   niah_single/multikey/vt @8k,32k + multihop @2k,4k: n=100 each
instruction    ifeval 100 (optional for base)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..code_exec import run_many
from ..data import load
from ..model import GenRequest, LoglikRequest
from ..tasks import ARCChallenge, BitsPerByte, GSM8K, HumanEvalPlus, IFEval, LongCtx, MMLUPro, Task
from ..v2.tasks import MBPPPlus
from . import lcb

SUITE_ID = "inner-v3"


@dataclass
class LCB(Task):
    name: str = "lcb"
    category: str = "code"
    metric: str = "pass@1"
    max_new_tokens: int = 640

    def run(self, model):
        items = list(load("lcb"))
        stop = ("```", "\n### ")
        outs = model.generate([GenRequest(lcb.prompt(r), self.max_new_tokens, stop) for r in items])
        progs = [lcb.program(r, o) for r, o in zip(items, outs)]
        res = run_many(progs, max(lcb.timeout_s(r) for r in items))
        return [dict(id=r["id"], s=float(ok), w=1.0, err=msg[-160:]) for r, (ok, msg) in zip(items, res)]


@dataclass
class CodeLL(Task):
    name: str = ""
    category: str = "code_ll"
    metric: str = "bits_per_byte"
    higher_is_better: bool = False
    source: str = "humanevalplus"

    def __post_init__(self):
        self.name = self.name or f"cll_{self.source}"

    def pairs(self):
        if self.source == "humanevalplus":
            return [(r["id"], r["prompt"], r["canonical_solution"]) for r in load("humanevalplus_canonical")]
        return [(r["id"], MBPPPlus.prompt(r), r["code"].strip("\n") + "\n") for r in load("mbppplus")]

    def run(self, model):
        pairs = self.pairs()
        ll = model.loglikelihood([LoglikRequest(c, s) for _, c, s in pairs])
        out = []
        for (i, _, s), (lp, _) in zip(pairs, ll):
            nb = len(s.encode())
            out.append(dict(id=str(i), s=-lp / math.log(2) / nb, w=float(nb)))
        return out


def suite_v3(instruct: bool = False, ifeval: bool = True) -> list[Task]:
    tasks: list[Task] = [
        BitsPerByte(source="ppl_fineweb_edu", max_chars=1_500_000),
        BitsPerByte(source="ppl_code", max_chars=600_000),
        CodeLL(source="humanevalplus"),
        CodeLL(source="mbppplus"),
        MMLUPro(n=3000, shots=1),
        ARCChallenge(),
        GSM8K(n=1319),
        HumanEvalPlus(),
        MBPPPlus(),
        LCB(),
    ]
    for length in (8192, 32768):
        for kind in ("niah_single", "niah_multikey", "vt"):
            tasks.append(LongCtx(kind=kind, length=length, n=100))
    for length in (2048, 4096):
        tasks.append(LongCtx(kind="multihop", length=length, n=100))
    if ifeval:
        tasks.append(IFEval(n=200 if instruct else 100, optional=not instruct, chat_template=instruct))
    return tasks
