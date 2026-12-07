import json, sys, perf, search
from hw import RTX3090TI as G
B = int(sys.argv[1])
orig = perf.from_genes
def fg(x):
    return orig(x).copy(batch=B, ctx_max=8192)
perf.fit_surrogate(G, 40, 15)
perf.from_genes = fg; search.from_genes = fg
search.FLOOR = 100.0 * B   # same per-seq floor (100 tok/s)
best = None
cache = {}
for s in range(2):
    b, cache = search.evolve(G, seed=s, pop=180, gens=100, cache=cache)
    b = search.local_polish(b, G, cache)
    if best is None or search.evaluate(b, G, cache)[0] > search.evaluate(best, G, cache)[0]:
        best = b
j, n, t = search.evaluate(best, G, cache)
g8 = fg(best); g1 = orig(best).copy(ctx_max=8192)
from quality import n_eq
print(f"B={B}-optimized: N_eq {n/1e9:.1f}B  agg(surrogate) {t:.0f}  exact agg {perf.tok_per_s(g8,G,True):.0f}  "
      f"exact B=1 {perf.tok_per_s(g1,G,True):.0f}  genes {best}")
json.dump(best, open(f"best_B{B}.json", "w"))
