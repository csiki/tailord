"""Expose any `oops.eval.model.Model` to lm-evaluation-harness, for the finalist suite or one-off tasks:

    import lm_eval
    from oops.eval.lm_eval_adapter import OOpSLM
    from oops.eval.model import HFModel, CachedModel
    lm = OOpSLM(CachedModel(HFModel("models/hf/Qwen3.5-4B-Base"), "data/evals/cache"))
    lm_eval.simple_evaluate(model=lm, tasks=["arc_easy"], num_fewshot=0)

The inner suite itself does not go through lm-eval (it needs fixed seeded subsets, per-item records for
paired bootstraps and strict long-context scoring), but it reuses lm-eval's GSM8K-CoT exemplars and its
IFEval instruction checkers.
"""
from __future__ import annotations

from lm_eval.api.model import LM

from .model import GenRequest, LoglikRequest, RollingRequest


class OOpSLM(LM):
    def __init__(self, model, max_gen_toks: int = 256):
        super().__init__()
        self.m = model
        self.max_gen_toks = max_gen_toks

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        return self.m.loglikelihood([LoglikRequest(*r.args) for r in requests])

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        return [lp for lp, _ in self.m.loglikelihood_rolling([RollingRequest(r.args[0]) for r in requests])]

    def generate_until(self, requests, disable_tqdm: bool = False):
        reqs = []
        for r in requests:
            ctx, kw = r.args
            until = kw.get("until", [])
            until = [until] if isinstance(until, str) else list(until)
            reqs.append(GenRequest(ctx, int(kw.get("max_gen_toks", self.max_gen_toks)), tuple(until)))
        return self.m.generate(reqs)
