"""Mixed multi-agent objective: 8 agents, each paused while waiting on tools.

Active-agent count A ~ Binomial(8, 0.5), evaluated at A in {1,2,4,8} with weights {0.04,0.22,0.60,0.14}.
Per active count:
  * adaptive drafting: MTP depth m_A = min(m, 16//A - 1) so verified tokens per step stay ~<=16
  * decode time per generated token (fast surrogate, batch = A, KV for A agents at 128k, states not resident if A>1)
  * prefill of tool outputs: rho prefill tokens per generated token (ASSUMED rho=5 for agentic coding),
    compute-bound on tensor cores (48 TF effective = 60% of the GeForce 80 TF FP32-accumulate rate),
    plus one full-weight read per 4096-token chunk (a big chunk touches ~all experts).
  * co-scheduling: chunked prefill fills idle tensor-core time during decode:
        t_gen = max(t_decode, t_decode_tc + rho * t_prefill_token)
Objective  J_mix = N_eq x sum_A w_A * aggregate_tok_s(A), with floors: >=100 tok/s at A=1, >=25 tok/s/agent at A=8.
"""
import json, sys, random
from hw import RTX3090TI as G
import perf, search, arch
from perf import from_genes, token_time_fast, SPACE
from arch import forward_ops, acceptance, memory, counts, CHARS_PER_TOKEN
from quality import n_eq
from memo import fits_and_ok

W = {1: 0.04, 2: 0.22, 4: 0.60, 8: 0.14}
RHO = 5.0
CTX = 131072
TC_EFF = 0.6 * G.tc_flops_fp32acc
CHUNK = 4096


def adapt(g, A):
    m = min(g.mtp, max(0, 16 // A - 1))
    return g.copy(batch=A, mtp=m, draft_vocab=g.draft_vocab if m else 0, ctx=CTX, ctx_max=CTX)


def prefill_tok(g):
    c = counts(g)
    passes = g.unit_passes / g.n_units
    fl = 2 * c["active_nonemb"] * passes
    ng, _ = arch.kv_layers(g)
    fl += 4 * g.hq * g.hd * (CTX / 2) * ng * passes                      # attention over avg context
    fl += 12 * g.hv * g.dk * g.dk * g.n_lin * passes                     # chunked DeltaNet
    w_all = memory(g, G)["weights"]
    return max(fl / TC_EFF, w_all / (G.eta_stream * G.dram_peak * CHUNK))


def rates(g, rho=RHO):
    out = {}
    pf = rho * prefill_tok(g)
    for A in W:
        ga = adapt(g, A)
        dec = token_time_fast(ga, G)                                      # s per generated token (aggregate)
        tc = sum(o.flops for o in forward_ops(ga, G, ga.mtp + 1) if o.unit == "tc") / G.tc_flops_fp32acc
        tc_tok = tc / (acceptance(ga) * A)
        t = max(dec, tc_tok + pf)
        out[A] = CHARS_PER_TOKEN[g.vocab] / 4.2 / t
    return out


def evaluate(x, gpu, cache):
    key = tuple(sorted(x.items()))
    if key in cache:
        return cache[key]
    g = from_genes(x)
    if not fits_and_ok(g, gpu) or not memory(g.copy(batch=8, ctx=CTX, ctx_max=CTX), gpu)["fits"]:
        r = (0.0, 0.0, 0.0)
    else:
        rt = rates(g)
        ok = rt[1] >= 100 and rt[8] / 8 >= 25
        agg = sum(W[A] * rt[A] for A in W)
        n = n_eq(g)
        r = (n * agg if ok else 0.0, n, agg)
    cache[key] = r
    return r


if __name__ == "__main__":
    perf.fit_surrogate(G, 40, 15)
    search.evaluate = evaluate
    best, cache = None, {}
    for s in range(2):
        b, cache = search.evolve(G, seed=s, pop=160, gens=80, cache=cache)
        b = search.local_polish(b, G, cache)
        j, n, a = evaluate(b, G, cache)
        print(f"seed {s}: N_eq {n/1e9:.1f}B  mixed agg {a:.0f} tok/s  {b}", flush=True)
        if best is None or j > evaluate(best, G, cache)[0]:
            best = b
    json.dump(best, open("best_mix.json", "w"))
    print("evaluated", len(cache))
