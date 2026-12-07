"""Final comparison: exact sim3 at 128k (parallel blocks), single-agent with n-gram drafting (agent workload),
and the mixed 8-agent objective (with prefill)."""
import json
from hw import RTX3090TI as G
import perf, mix, arch
from perf import from_genes
from graph3 import tok_per_s3
from spec import tok_per_s_spec
from quality import n_eq, n_bench
from models import QWEN3_30B_A3B
from arch import memory

perf.fit_surrogate(G, 30, 10, verbose=False)


def feats(g):
    f = []
    f.append("MoE %d/top%d" % (g.E, g.K) if g.E else "dense")
    f.append("%s%d" % ("lut" if g.lut else "int", g.wbits))
    if g.r:
        f.append("DeltaNet %d:1 dk%d%s" % (g.r, g.dk, " bf16" if g.state_bf16 else ""))
    if g.pregate: f.append("pre-gated")
    if g.mtp: f.append("MTP%d" % g.mtp)
    if g.loops > 1: f.append("loop x%d (%.0f%%)" % (g.loops, g.loop_frac * 100))
    if g.core_mp: f.append("core %dMx%d" % (g.core_mp, g.core_iters))
    if g.engram_B: f.append("Engram %dB host" % g.engram_B)
    return ", ".join(f)


rows = [("Qwen3-30B-A3B int4 (our runtime)", QWEN3_30B_A3B.copy(wbits=4, attn_bits=0, head_bits=8))]
v1 = json.load(open("search_result.json"))["best"]
rows.append(("v1 winner (8k-era)", from_genes(dict(v1, pregate=True))))
rows.append(("v4 speed (pre-correction)", from_genes(json.load(open("search_result_v2_128k_nocore.json"))["best"])))
rows.append(("v5 speed (corrected)", from_genes(json.load(open("v5_J.json"))["best"])))
rows.append(("v5 quality@400 (corrected)", from_genes(json.load(open("v5_B400.json"))["best"])))
try:
    rows.append(("v6 multi-agent mixed", from_genes(json.load(open("best_mix.json")))))
except FileNotFoundError:
    pass

out = []
for name, g0 in rows:
    g = g0.copy(ctx=131072, ctx_max=131072)
    t1, _ = tok_per_s3(g, G, parallel=True)
    tng = tok_per_s_spec(g, G, 8, 0.8)[0] if g.mtp or True else t1
    mr = mix.rates(g)
    mixed = sum(mix.W[A] * mr[A] for A in mix.W)
    m = memory(g, G)
    r = dict(name=name, N_eq=n_eq(g) / 1e9, N_bench=n_bench(g) / 1e9, tps=t1, tps_agent=tng,
             mixed=mixed, a8=mr[8] / 8, vram=m["total"] / 2**30, host=g.engram_B, feats=feats(g))
    out.append(r)
    print(f"{name:30s} Neq {r['N_eq']:5.1f}B bench {r['N_bench']:5.1f}B | 1 agent {t1:5.0f} / +ngram {tng:5.0f} | "
          f"8-agent mixed {mixed:5.0f} agg ({r['a8']:.0f}/agent at 8) | VRAM {r['vram']:.1f}GB | {r['feats']}", flush=True)
json.dump(out, open("final_table.json", "w"), indent=1)
