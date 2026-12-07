"""Scenario runner: re-run the user's headline predictions with our measured 3090 Ti constants + patches."""
import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time
from dataclasses import replace
import hw, perf, mix, arch, graph3, spec, sim3, sim
from perf import from_genes

ORIG = dict(gemm=graph3.gemm, fwd=arch.forward_ops, mtp=arch.mtp_ops, acc=arch.acceptance, s3=sim3.simulate3,
            union=arch.expected_union_b)
G0 = hw.RTX3090TI
MEAS4 = dict(eta_stream=930/1008, cap_sm=52.8e9, t_sync=0.87e-6, t_task=0.21e-6)
MEASALL = dict(MEAS4, clock_hz=2.025e9, tc_flops_fp32acc=83.85e12, cuda_flops=37.35e12)
INSITU = dict(MEASALL, t_sync=1.37e-6, t_task=1.1e-6)
GEMV_EFF_N = {1: 1.0, 2: 0.94, 3: 0.87, 4: 0.80, 8: 0.77}   # our int4 GEMV %SOL at B rows / B=1 (data/measurements/gemv)

def eff_n(n):
    ks = sorted(GEMV_EFF_N)
    if n >= ks[-1]: return GEMV_EFF_N[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= n <= b: return GEMV_EFF_N[a] + (GEMV_EFF_N[b] - GEMV_EFF_N[a]) * (n - a) / (b - a)

class P:   # patch knobs
    verify = 0.0      # 0 = their model; 1 = full measured GEMV ladder penalty (bytes / eff_n); fractional allowed
    moe_eff = 1.0     # extra efficiency factor on routed-expert GEMV bytes
    dec3 = None       # flop-eq/weight decode cost for 3-bit (their: 2 int, 3 LUT)
    a1 = None         # MTP 1st-token acceptance (their 0.85*0.97 w/ subset head)
    decay = 0.92
    attn_eff = 0.8
    page = 64 * 1024
    union_corr = 0.7  # their n_eff = 1+0.7(n-1)
    force = {}
    crit_us = 0.0     # extra fixed critical-path us per verify step (e.g. Engram PCIe fetch of draft tokens)

def wfac(name, n):
    f = 1.0
    if n > 1 and P.verify: f *= 1 + P.verify * (1 / eff_n(n) - 1)
    if name in ("exp_up", "exp_down"): f /= P.moe_eff
    return f

def gemm(name, params, g, n_tok, deps, bits=None, vq=None, local=False, nopf=False):
    o = ORIG["gemm"](name, params, g, n_tok, deps, bits, vq, local, nopf)
    o["w"] *= wfac(name, n_tok)
    b = bits or g.wbits
    if P.dec3 is not None and b == 3 and not (g.vq if vq is None else vq):
        base = 3.0 if (g.lut and b == g.wbits) else 2.0
        o["fc"] += params * (P.dec3 - base)
    return o

def _post(ops, n, g):
    for o in ops:
        if o.w > 0:
            o.w *= wfac(o.name, n)
            if P.dec3 is not None and g.wbits == 3 and o.name not in ("lm_head",):
                base = 5.0 if g.lut else 4.0
                extra = (P.dec3 - (base - 2)) * o.w / arch.wbytes(3, g.vq, g.lut)
                o.flops += extra if o.unit == "cuda" else extra * G0.tc_flops_fp32acc / G0.cuda_flops
    return ops

def fwd(g, gpu, n_tok=1, units=None):
    return _post(ORIG["fwd"](g, gpu, n_tok, units), n_tok * g.batch, g)

def mtp(g, gpu):
    return _post(ORIG["mtp"](g, gpu), g.batch, g)

def acc(g):
    if P.a1 is None and P.decay == 0.92: return ORIG["acc"](g)
    a1 = (0.85 if P.a1 is None else P.a1) * (0.97 if g.draft_vocab else 1.0)
    e, p = 1.0, 1.0
    for i in range(g.mtp):
        p *= a1 * (P.decay ** i); e += p
    return e

def union_b(E, K, n, b):
    n_eff = b * (1 + P.union_corr * (n - 1))
    return E * (1 - (1 - K / E) ** n_eff) if n_eff > 1 else K

def s3(ops, gpu, K=3, page=None, attn_eff=None, **kw):
    r = ORIG["s3"](ops, gpu, K=K, page=P.page, attn_eff=P.attn_eff, **kw)
    if P.crit_us and any(o["name"] == "lm_head" for o in ops):
        r = dict(r, time=r["time"] + P.crit_us * 1e-6)
    return r

def install():
    graph3.gemm = gemm
    for m in (perf, mix): m.forward_ops = fwd
    perf.mtp_ops = mtp
    for m in (graph3, spec, perf, mix, arch): m.acceptance = acc
    arch.expected_union_b = union_b; graph3.expected_union_b = union_b
    sim3.simulate3 = s3; spec.simulate3 = s3

def designs():
    two = json.load(open("final_two.json"))
    return {"Lite": from_genes(two["lite"]["genes"]), "main": from_genes(two["main"]["genes"]),
            "XL": from_genes(json.load(open("v5_J.json"))["best"]),
            "Pool": from_genes(json.load(open("best_mix.json"))),
            "Deep": from_genes(json.load(open("v5_B400.json"))["best"])}

def run(G, names=None, ngram=True, mixed=True):
    install()
    G = replace(G, page_bytes=P.page)
    mix.G = G; mix.TC_EFF = 0.6 * G.tc_flops_fp32acc
    perf.MEGA_ATTN_EFF = P.attn_eff
    perf.fit_surrogate(G, 30, 10, verbose=False)
    out = {}
    for name, g0 in designs().items():
        if names and name not in names: continue
        g = g0.copy(ctx=131072, ctx_max=131072, **P.force)
        spec._cache.clear()                                   # their cache keys on id(g): stale across designs
        t1, v = graph3.tok_per_s3(g, G, parallel=True, attn_eff=P.attn_eff)
        r = dict(t1=t1)
        if ngram:
            spec._cache.clear(); r["tn"] = spec.tok_per_s_spec(g, G, 8, 0.8)[0]
        if mixed:
            mr = mix.rates(g); r["mixed"] = sum(mix.W[A] * mr[A] for A in mix.W); r["a8"] = mr[8]
            r["fits8"] = arch.memory(g.copy(batch=8), G)["fits"]
        out[name] = r
    return out

def winner(G):
    """report.html headline: v1 winner, 8k ctx, pre-gated, sim.py megakernel exact = 1,240 tok/s."""
    install()
    G = replace(G, page_bytes=P.page)
    perf.MEGA_ATTN_EFF = P.attn_eff
    g = from_genes(json.load(open("search_result.json"))["best"]).copy(pregate=True)
    return perf.tok_per_s(g, G, exact=True)

def build_G(spec_):
    kw = {}
    for part in spec_.get("gpu", []):
        kw.update(globals()[part] if isinstance(part, str) else part)
    return replace(G0, **kw)

def apply_P(d):
    for k, v in d.items(): setattr(P, k, v)

if __name__ == "__main__":
    name = sys.argv[1]; sc = json.loads(sys.argv[2]); names = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else None
    apply_P(sc.get("P", {}))
    G = build_G(sc)
    t = time.time()
    res = dict(winner=winner(G))
    res.update(run(G, names, ngram=sc.get("ngram", True), mixed=sc.get("mixed", True)))
    res["sec"] = time.time() - t
    os.makedirs("out", exist_ok=True)
    json.dump(dict(scenario=sc, res=res), open(f"out/{name}.json", "w"), indent=1)
    print(name, json.dumps(res))
