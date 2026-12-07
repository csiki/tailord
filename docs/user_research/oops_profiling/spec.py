"""Speculative decoding on sim3: MTP heads + CUDA-core n-gram (suffix-match) drafting, with DeltaNet rollback.

Per step: with prob p_hit the context contains a suffix match -> n-gram draft of up to k tokens (lookup on CUDA
cores, ~0.5 us/token ASSUMED, on the critical path); otherwise MTP drafts m tokens. One verify pass of n tokens.
Accepted given an n-gram hit: sum_{i<=k} q^i drafted + 1 bonus.
Anchor: SuffixDecoding on SWE-Bench (OpenHands, Llama-3.1-8B, batch 1) = 7.82 accepted tokens/step with ~26
speculated -> p_hit 0.8, q 0.9 reproduces 7.7.  Chat/non-agent workload: p_hit 0.2 (ASSUMED).
"""
import graph3
from graph3 import build, build_draft
from sim3 import simulate3
from arch import acceptance, CHARS_PER_TOKEN

Q = 0.9
LOOKUP_US = 0.5
SCEN = {"agent": 0.8, "chat": 0.2}
_cache = {}


def t_verify(g, gpu, n, rb_tok, parallel=True):
    key = (id(g), n, round(rb_tok, 2))
    if key not in _cache:
        graph3.ROLLBACK_TOK = rb_tok
        _cache[key] = simulate3(build(g, gpu, n_tok=n, parallel=parallel), gpu, K=3)["time"]
    return _cache[key]


def tok_per_s_spec(g, gpu, k=0, p_hit=0.8, parallel=True):
    acc_m = acceptance(g)
    t_dr = simulate3(build_draft(g, gpu), gpu, K=3)["time"] if g.mtp else 0.0
    t_mtp = g.mtp * t_dr + t_verify(g, gpu, g.mtp + 1, acc_m, parallel)
    if k == 0:
        return CHARS_PER_TOKEN[g.vocab] / 4.2 * acc_m / t_mtp, acc_m
    acc_ng = 1 + sum(Q ** i for i in range(1, k + 1))
    t_ng = k * LOOKUP_US * 1e-6 + t_verify(g, gpu, k + 1, acc_ng, parallel)
    tokens = p_hit * acc_ng + (1 - p_hit) * acc_m
    time = p_hit * t_ng + (1 - p_hit) * t_mtp
    return CHARS_PER_TOKEN[g.vocab] / 4.2 * tokens / time, tokens
