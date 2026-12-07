"""Global architecture search for OOpS_<gpu>_txt.

Objective  J = N_eq x tok/s  ==  dense-equivalent capacity per unit of op time
           (unit elasticity: giving up 1% speed is worth it only for >1% more capacity)
Constraints: fits VRAM incl. 32k-ctx KV; >= 6 global-attention layers (long context);
             tok/s >= floor (interactive).
Also keeps the full (N_eq, tok/s) Pareto front.
"""
import json, math, random, sys
from hw import RTX3090TI
import perf
from perf import SPACE, from_genes, random_genes, tok_per_s
from quality import n_eq, n_bench
from memo import fits_and_ok
from arch import memory, counts, asdict

FLOOR = 100.0
OBJ = "J"          # "J" = N_eq x tok/s ; "N" = max N_eq subject to tok/s >= FLOOR


def evaluate(x, gpu, cache):
    key = tuple(sorted(x.items()))
    if key in cache:
        return cache[key]
    g = from_genes(x)
    if not fits_and_ok(g, gpu):
        r = (0.0, 0.0, 0.0)
    else:
        n = n_bench(g) if OBJ == "B" else n_eq(g)
        t = tok_per_s(g, gpu)
        score = (n * t if OBJ == "J" else n) if t >= FLOOR else 0.0
        r = (score, n, t)
    cache[key] = r
    return r


def mutate(x, rng, k=None):
    y = dict(x)
    for _ in range(k or rng.choice([1, 1, 2, 3])):
        gene = rng.choice(list(SPACE))
        vals = SPACE[gene]
        i = vals.index(y[gene])
        if rng.random() < 0.7:
            i = max(0, min(len(vals) - 1, i + rng.choice([-1, 1])))
        else:
            i = rng.randrange(len(vals))
        y[gene] = vals[i]
    return y


def crossover(a, b, rng):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in SPACE}


def evolve(gpu, seed=0, pop=240, gens=140, cache=None, seeds=None):
    rng = random.Random(seed)
    cache = {} if cache is None else cache
    P = list(seeds or [])
    while len(P) < pop:
        x = random_genes(rng)
        if evaluate(x, gpu, cache)[0] > 0:
            P.append(x)
    for gen in range(gens):
        scored = sorted(P, key=lambda x: -evaluate(x, gpu, cache)[0])
        elite = scored[: pop // 6]
        children = []
        while len(children) < pop - len(elite):
            a, b = rng.sample(scored[: pop // 2], 2)
            c = crossover(a, b, rng) if rng.random() < 0.5 else dict(a)
            c = mutate(c, rng)
            if evaluate(c, gpu, cache)[0] > 0:
                children.append(c)
        P = elite + children
    best = max(P, key=lambda x: evaluate(x, gpu, cache)[0])
    return best, cache


def local_polish(x, gpu, cache):
    """Exhaustive single-gene and pair hill climb from the best point."""
    improved = True
    while improved:
        improved = False
        base = evaluate(x, gpu, cache)[0]
        for gene, vals in SPACE.items():
            for v in vals:
                y = dict(x); y[gene] = v
                if evaluate(y, gpu, cache)[0] > base * 1.0001:
                    x, base, improved = y, evaluate(y, gpu, cache)[0], True
    return x


def pareto(cache):
    pts = [(n, t, k) for k, (j, n, t) in cache.items() if n > 0 and t >= 30]
    pts.sort(key=lambda p: -p[1])
    front, best_n = [], 0
    for n, t, k in pts:
        if n > best_n:
            front.append((n, t, dict(k)))
            best_n = n
    return front


if __name__ == "__main__":
    gpu = RTX3090TI
    if len(sys.argv) > 1:
        OBJ, FLOOR = sys.argv[1], float(sys.argv[2])
    if "--parent" in sys.argv:
        import memo
        memo.CONSTRAIN_PARENT = True
        SPACE["vocab"] = [151936]
        SPACE["hd"] = [128, 256]
    if "--v2" not in sys.argv:          # v1 search space: freeze the new genes
        for k, v in dict(vq=[False], loops=[1], loop_frac=[1.0], pregate=[True], reg_state=[False]).items():
            SPACE[k] = v
    if "--ctx128k" in sys.argv:          # evaluate decode AND size KV at 128k context
        _fg = perf.from_genes
        def fg128(x):
            return _fg(x).copy(ctx=131072, ctx_max=131072)
        perf.from_genes = fg128
        globals()["from_genes"] = fg128
    perf.fit_surrogate(gpu, n_train=50, n_test=25)
    cache = {}
    bests = []
    for s in range(3):
        b, cache = evolve(gpu, seed=s, cache=cache)
        b = local_polish(b, gpu, cache)
        bests.append(b)
        j, n, t = evaluate(b, gpu, cache)
        print(f"seed {s}: J={j/1e12:.2f}  N_eq={n/1e9:.2f}B  tok/s={t:.0f}  {b}", flush=True)
    best = max(bests, key=lambda x: evaluate(x, gpu, cache)[0])
    front = pareto(cache)
    out = dict(best=best, evaluated=len(cache),
               front=[dict(N_eq=n, tps=t, genes=k) for n, t, k in front])
    tag = ("" if OBJ == "J" else f"_{OBJ}{int(FLOOR)}") + ("_v2" if "--v2" in sys.argv else "") + ("_parent" if "--parent" in sys.argv else "") + ("_128k" if "--ctx128k" in sys.argv else "")
    json.dump(out, open(f"search_result{tag}.json", "w"), indent=1)
    print(f"evaluated {len(cache)} architectures; Pareto front {len(front)} points")
