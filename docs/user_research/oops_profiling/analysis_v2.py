"""v2 analysis: exact sims, resource utilisation, elasticities on new primitives, comparisons."""
import json, math, sys
from hw import RTX3090TI as G
import perf, arch, quality
from perf import from_genes, SPACE
from arch import forward_ops, mtp_ops, acceptance, memory, counts, state_bytes, state_resident, CHARS_PER_TOKEN
from quality import n_eq, n_bench
from sim import simulate
from dataclasses import replace
from models import QWEN3_30B_A3B

GM = replace(G, attn_eff=perf.MEGA_ATTN_EFF)


def exact(g):
    v = simulate(forward_ops(g, G, g.mtp + 1), GM, "mega")
    d = simulate(mtp_ops(g, G), GM, "mega") if g.mtp else dict(time=0.0)
    acc = acceptance(g)
    t_tok = (g.mtp * d["time"] + v["time"]) / acc
    return dict(tps=CHARS_PER_TOKEN[g.vocab] / 4.2 / t_tok, t_tok=t_tok, dram_util=v["dram_util"])


def util(g, t_tok):
    acc = acceptance(g)
    cuda = tc = dram = 0.0
    for ops, m in ((forward_ops(g, G, g.mtp + 1), 1 / acc), (mtp_ops(g, G) if g.mtp else [], g.mtp / acc)):
        for o in ops:
            dram += (o.w + o.s) * m
            if o.unit == "tc":
                tc += o.flops * m
            else:
                cuda += o.flops * m
    cap = G.resident_state_bytes + (arch.REG_STATE_BYTES if g.reg_state else 0)
    return {"DRAM bandwidth": dram / t_tok / G.dram_peak,
            "Tensor cores": tc / t_tok / G.tc_flops_fp32acc,
            "CUDA cores": cuda / t_tok / G.cuda_flops,
            "VRAM capacity": memory(g, G)["total"] / G.usable_vram,
            "On-chip state budget": (state_bytes(g) / cap) if state_resident(g, G) else 0.0}


def describe(g, tag):
    e = exact(g)
    c = counts(g)
    return dict(tag=tag, d=g.d, layers_unique=g.L, layer_passes=g.unit_passes * (g.r + 1),
                r=g.r, units=g.n_units, attn=f"{g.hq}q/{g.hkv}kv x{g.hd}", gdn=f"{g.hk}k/{g.hv}v x{g.dk}",
                moe=f"E{g.E} top{g.K} f{g.f} shared{g.fs}" if g.E else f"dense {g.f_dense}",
                weights=f"{'vq' if g.vq else 'int'}{g.wbits}", head=g.head_bits, kv=g.kv_bits, vocab=g.vocab,
                mtp=g.mtp, draft_vocab=g.draft_vocab, loops=g.loops, loop_frac=g.loop_frac if g.loops > 1 else None,
                pregate=g.pregate, reg_state=g.reg_state, state_resident=state_resident(g, G),
                state_MB=state_bytes(g) / 2**20,
                total_B=(c["total_nonemb"] + c["head"]) / 1e9, active_B=(c["active_nonemb"] + c["head"]) / 1e9,
                vram_GB=memory(g, G)["total"] / 2**30, N_eq_B=n_eq(g) / 1e9, N_bench_B=n_bench(g) / 1e9,
                tps=e["tps"], util={k: round(v * 100, 1) for k, v in util(g, e["t_tok"]).items()})


def elasticity(x, obj):
    g0 = from_genes(x)
    n0, t0 = obj(g0), 1 / perf.tok_per_s(g0, G)
    rows = []
    for gene in ["vq", "loops", "loop_frac", "pregate", "reg_state", "dk", "mtp", "wbits", "E", "K", "n_units", "d"]:
        vals = SPACE[gene]
        if x[gene] not in vals:
            continue
        i = vals.index(x[gene])
        for j in (i - 1, i + 1):
            if not 0 <= j < len(vals):
                continue
            y = dict(x); y[gene] = vals[j]
            g = from_genes(y)
            from memo import fits_and_ok
            if not fits_and_ok(g, G):
                rows.append((gene, x[gene], vals[j], None, None, "blocked"))
                continue
            n, t = obj(g), 1 / perf.tok_per_s(g, G)
            dn, dt = (n - n0) / n0 * 100, (t - t0) / t0 * 100
            rows.append((gene, x[gene], vals[j], round(dn, 1), round(dt, 1), ""))
    return rows


if __name__ == "__main__":
    perf.fit_surrogate(G, 40, 15)
    out = {}
    v1 = json.load(open("search_result.json"))["best"]
    out["v1_pregated"] = describe(from_genes(dict(v1, pregate=True)), "v1 winner (pre-gated)")
    out["v1_realistic"] = describe(from_genes(dict(v1, pregate=False)), "v1 winner (no pre-gating)")
    out["qwen30"] = describe(QWEN3_30B_A3B.copy(wbits=4), "Qwen3-30B-A3B int4, megakernel")
    for f, tag in [("search_result_B200_v2.json", "v2 max capacity @>=200 tok/s"),
                   ("search_result_B400_v2.json", "v2 max capacity @>=400 tok/s"),
                   ("search_result_v2.json", "v2 max capacity x speed")]:
        try:
            x = json.load(open(f))["best"]
        except FileNotFoundError:
            continue
        g = from_genes(x)
        out[f] = describe(g, tag)
        obj = n_eq if "x speed" in tag else n_bench
        out[f]["elasticity"] = elasticity(x, obj)
        out[f]["genes"] = x
    json.dump(out, open("analysis_v2.json", "w"), indent=1, default=str)
    for k, v in out.items():
        print("\n==", v["tag"])
        for kk, vv in v.items():
            if kk not in ("tag", "elasticity", "genes"):
                print(f"   {kk}: {vv}")
        for r in v.get("elasticity", []):
            print("   E:", r)
