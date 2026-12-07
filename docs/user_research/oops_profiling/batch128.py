import json, sys, perf, search
from hw import RTX3090TI as G
from quality import n_eq
B = int(sys.argv[1])
orig = perf.from_genes
def fg(x):
    return orig(x).copy(batch=B, ctx=131072, ctx_max=131072)
perf.fit_surrogate(G, 40, 15)
perf.from_genes = fg; search.from_genes = fg
search.FLOOR = 50.0 * B          # >= 50 tok/s per agent
best, cache = None, {}
for s in range(2):
    b, cache = search.evolve(G, seed=s, pop=200, gens=110, cache=cache)
    b = search.local_polish(b, G, cache)
    if best is None or search.evaluate(b, G, cache)[0] > search.evaluate(best, G, cache)[0]:
        best = b
json.dump(best, open(f"best_B{B}_128k.json", "w"))
print("done", best)
