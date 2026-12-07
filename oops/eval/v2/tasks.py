"""Suite v2 tasks: v1 tasks at larger n, plus MBPP+.

Category       task                         n       scoring
lm             lm_fineweb_edu, lm_code      as v1   bits per byte (lower is better)
knowledge      mmlu_pro                     3000    1-shot, letter loglik, stratified by MMLU-Pro category
knowledge      arc_challenge                1172    full test, acc_norm
math           gsm8k                        1319    full test, 8-shot CoT, greedy, flexible exact match
code           humanevalplus                164     greedy, base+plus tests
code           mbppplus                     378     zero-shot evalplus-style docstring prompt, greedy, plus tests
long_context   niah_single/multikey/vt      50 each at 8k and 32k
long_context   multihop                     50 each at 2k and 4k
instruction    ifeval (optional for base)   100
"""
from __future__ import annotations

from dataclasses import dataclass

from ..code_exec import run_many
from ..data import load
from ..model import GenRequest
from ..tasks import (ARCChallenge, BitsPerByte, GSM8K, HumanEvalPlus, IFEval, LongCtx, MMLUPro, Task,
                     _seeded_subset)

SUITE_ID = "inner-v2"


@dataclass
class MBPPPlus(Task):
    name: str = "mbppplus"
    category: str = "code"
    metric: str = "pass@1_plus"
    n: int = 0  # 0 = all 378
    max_new_tokens: int = 512
    timeout_s: float = 60.0

    @staticmethod
    def prompt(r) -> str:
        return f'"""\n{r["prompt"].strip()}\n{r["test_list"][0]}\n"""\n'

    def run(self, model):
        items = _seeded_subset(load("mbppplus"), self.n, 0)
        stop = ('\n"""', "\nassert", "\nif __name__", "\nprint(", "\n```", "\n# Test", "\n#Test", "\n\n\n\n")
        outs = model.generate([GenRequest(self.prompt(r), self.max_new_tokens, stop) for r in items])
        progs = ["\n".join(r["test_imports"]) + "\n" + o + "\n\n" + r["test"] + "\n" for r, o in zip(items, outs)]
        res = run_many(progs, self.timeout_s)
        return [dict(id=r["id"], s=float(ok), w=1.0, err=msg[-160:]) for r, (ok, msg) in zip(items, res)]


def suite_v2(instruct: bool = False, ifeval: bool = True) -> list[Task]:
    tasks: list[Task] = [
        BitsPerByte(source="ppl_fineweb_edu", max_chars=1_500_000),
        BitsPerByte(source="ppl_code", max_chars=600_000),
        MMLUPro(n=3000, shots=1),
        ARCChallenge(),
        GSM8K(n=1319),
        HumanEvalPlus(),
        MBPPPlus(),
    ]
    for length in (8192, 32768):
        for kind in ("niah_single", "niah_multikey", "vt"):
            tasks.append(LongCtx(kind=kind, length=length, n=50))
    for length in (2048, 4096):
        tasks.append(LongCtx(kind="multihop", length=length, n=50))
    if ifeval:
        tasks.append(IFEval(n=200 if instruct else 100, optional=not instruct, chat_template=instruct))
    return tasks
