import json, quality, arch, perf
from hw import RTX3090TI as G
from search import evaluate, local_polish
from perf import from_genes
perf.fit_surrogate(G, 40, 10, verbose=False)
x = json.load(open("search_result.json"))["best"]
orig_n = quality.n_eq
def run(label):
    c = {}
    j0, n0, t0 = evaluate(x, G, c)
    xb = local_polish(dict(x), G, c)
    jb, nb, tb = evaluate(xb, G, c)
    ch = {k: (x[k], xb[k]) for k in x if x[k] != xb[k]}
    print(f"{label:38s} winner J {j0/1e12:5.1f} | re-opt J {jb/1e12:5.1f} N_eq {nb/1e9:5.1f}B {tb:5.0f} tok/s  changes {ch}")
run("baseline")
# 1) 3-bit costs more
import quality as q
src = open("quality.py").read()
def patch_q(q3):
    def n_eq_p(g, a=None, detail=False):
        r = orig_n(g, a, detail)
        if g.wbits == 3 and not detail:
            return q.n_of(q.loss_of(r) + 0) * 1.0 if False else r * (q3 / 0.88) ** 1.0
        return r
    return n_eq_p
import search
for q3 in (0.80, 0.70):
    search.n_eq = patch_q(q3); run(f"3-bit quality factor {q3} (was 0.88)")
search.n_eq = orig_n
# 2) MTP acceptance
orig_acc = arch.acceptance
def acc_low(g):
    e, p = 1.0, 1.0
    for i in range(g.mtp):
        p *= 0.65 * 0.9 ** i; e += p
    return e
arch.acceptance = acc_low; perf.acceptance = acc_low
run("MTP 1st-token acceptance 0.65 (was 0.85)")
arch.acceptance = orig_acc; perf.acceptance = orig_acc
# 3) stricter MoE clamp
quality.R_MIN = 0.04; run("MoE activation clamp 4% (was 2%)")
quality.R_MIN = 0.02; quality.N_ACT_FULL = 4e9; run("full leverage needs 4B active (was 2B)")
quality.N_ACT_FULL = 2e9
