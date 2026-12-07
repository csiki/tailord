"""Post-search analysis: exact sim of winner, elasticity table, references, sensitivity/regret."""
import json, math
from dataclasses import replace
from hw import RTX3090TI
import perf, quality, arch
from perf import SPACE, from_genes, tok_per_s, token_time_sim, token_time_fast
from quality import n_eq
from memo import fits_and_ok
from arch import memory, counts, state_bytes, state_resident, forward_ops, acceptance
from search import evaluate, local_polish
from models import REFERENCES
from sim import simulate

gpu = RTX3090TI


def describe(g):
    c = counts(g)
    m = memory(g, gpu)
    return dict(
        layers=g.L, d=g.d, units=g.n_units, r=g.r, full_attn=f"{g.hq}q/{g.hkv}kv x {g.hd}",
        gdn=f"{g.hk}k/{g.hv}v x {g.dk}", moe=f"E{g.E} top{g.K} f{g.f} shared{g.fs}" if g.E else f"dense f{g.f_dense}",
        bits=f"w{g.wbits} head{g.head_bits} kv{g.kv_bits}", vocab=g.vocab, mtp=g.mtp, draft_vocab=g.draft_vocab,
        total_B=(c["total_nonemb"] + c["head"]) / 1e9, active_B=(c["active_nonemb"] + c["head"]) / 1e9,
        vram_GB=m["total"] / 2**30, weights_GB=m["weights"] / 2**30, kv32k_GB=m["kv"] / 2**30,
        state_MB=state_bytes(g) / 2**20, state_resident=state_resident(g, gpu),
        N_eq_B=n_eq(g) / 1e9, EL=quality.leverage(g), accept=acceptance(g))


def bytes_breakdown(g, n_tok=1):
    ops = forward_ops(g, gpu, n_tok)
    w = sum(o.w for o in ops)
    kv = sum(o.s for o in ops if o.name == "attn")
    st = sum(o.s for o in ops if o.name == "lin_rec")
    return dict(weights_MB=w / 1e6, kv_MB=kv / 1e6, state_MB=st / 1e6, n_ops=len(ops))


def elasticity(x):
    g0 = from_genes(x)
    n0, t0 = n_eq(g0), 1 / tok_per_s(g0, gpu)
    rows = []
    for gene, vals in SPACE.items():
        i = vals.index(x[gene])
        for j in (i - 1, i + 1):
            if not 0 <= j < len(vals):
                continue
            y = dict(x); y[gene] = vals[j]
            g = from_genes(y)
            if not fits_and_ok(g, gpu):
                rows.append((gene, x[gene], vals[j], None, None, None, "blocked (VRAM / long-ctx / invalid)"))
                continue
            n, t = n_eq(g), 1 / tok_per_s(g, gpu)
            dn, dt = (n - n0) / n0, (t - t0) / t0
            eps = dn / dt if abs(dt) > 1e-9 else math.inf
            rows.append((gene, x[gene], vals[j], dn * 100, dt * 100, eps, ""))
    return rows


def regret(x, variants):
    out = []
    j0 = evaluate(x, gpu, {})[0]
    for name, kw, extra in variants:
        g2 = replace(gpu, **kw)
        saved = (perf.MEGA_ATTN_EFF,)
        if "attn_eff" in extra:
            perf.MEGA_ATTN_EFF = extra["attn_eff"]
        cache = {}
        jw = evaluate(x, g2, cache)[0]
        xb = local_polish(dict(x), g2, cache)
        jb = evaluate(xb, g2, cache)[0]
        changed = {k: (x[k], xb[k]) for k in x if x[k] != xb[k]}
        out.append((name, jw / j0, (jb - jw) / jb * 100 if jb else 0, changed))
        perf.MEGA_ATTN_EFF = saved[0]
    return out


if __name__ == "__main__":
    res = json.load(open("search_result.json"))
    perf.fit_surrogate(gpu, n_train=50, n_test=25)
    x = res["best"]
    g = from_genes(x)
    rep = {}
    rep["winner"] = describe(g)
    t_fast = token_time_fast(g, gpu)
    t_exact = token_time_sim(g, gpu)
    rep["winner_tps_fast"] = 1 / t_fast * arch.CHARS_PER_TOKEN[g.vocab] / 4.2
    rep["winner_tps_exact"] = 1 / t_exact * arch.CHARS_PER_TOKEN[g.vocab] / 4.2
    rep["winner_raw_tok_s_exact"] = 1 / t_exact
    rep["bytes_verify"] = bytes_breakdown(g, g.mtp + 1)
    # timeline of verify step
    tl = simulate(forward_ops(g, gpu, g.mtp + 1), replace(gpu, attn_eff=perf.MEGA_ATTN_EFF), "mega", trace=True)
    rep["timeline_first_unit"] = [(n, l, round(t * 1e6, 1)) for n, l, t in tl["timeline"][: 6 * (g.r + 1) + 2]]
    rep["verify_step_us"] = tl["time"] * 1e6
    # ablations on the winner
    abl = {}
    for name, kw in [("no MTP", dict(mtp=0, draft_vocab=0)), ("8-bit weights", dict(wbits=8)),
                     ("dense FFN same active", None), ("kernel-per-op runtime", "kernel")]:
        if kw is None:
            fa = counts(g)["ffn_active"] // g.L
            gg = g.copy(E=0, f_dense=max(256, int(fa / (3 * g.d))))
        elif kw == "kernel":
            gg = g.copy(mtp=0)
            from validate import kernel_ops
            g3 = replace(gpu, t_launch=2.1e-6, attn_eff=0.85, moe_aux_kernels=6)
            tk = simulate(kernel_ops(gg, g3), g3, "kernel")["time"]
            abl[name] = dict(N_eq_B=n_eq(gg) / 1e9, tps=1 / tk * arch.CHARS_PER_TOKEN[g.vocab] / 4.2,
                             fits=True)
            continue
        else:
            gg = g.copy(**kw)
        abl[name] = dict(N_eq_B=n_eq(gg) / 1e9, tps=1 / token_time_sim(gg, gpu) * arch.CHARS_PER_TOKEN[gg.vocab] / 4.2,
                         fits=memory(gg, gpu)["fits"])
    rep["ablations"] = abl
    # references on the same megakernel runtime, int4
    refs = []
    for r in REFERENCES:
        rr = r.copy(wbits=4, attn_bits=0, head_bits=8)
        m = memory(rr, gpu)
        tps = 1 / token_time_sim(rr, gpu) * arch.CHARS_PER_TOKEN[rr.vocab] / 4.2 if m["fits"] else None
        refs.append(dict(name=r.name, N_eq_B=n_eq(rr) / 1e9, vram_GB=m["total"] / 2**30, fits=m["fits"],
                         tps=tps, J=(n_eq(rr) * tps / 1e12) if tps else None))
    rep["references"] = refs
    rep["elasticity"] = elasticity(x)
    rep["regret"] = regret(x, [
        ("per-SM bw cap 12 GB/s", dict(cap_sm=12e9), {}),
        ("per-SM bw cap 40 GB/s", dict(cap_sm=40e9), {}),
        ("sync 2.5 us, task 1.5 us", dict(t_sync=2.5e-6, t_task=1.5e-6), {}),
        ("stream eff 0.78", dict(eta_stream=0.78), {}),
        ("attention eff 0.5", {}, dict(attn_eff=0.5)),
        ("no resident state (smem 0)", dict(resident_state_bytes=0), {}),
    ])
    rep["J_winner"] = n_eq(g) * rep["winner_tps_exact"] / 1e12
    json.dump(rep, open("analysis.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("elasticity", "timeline_first_unit")},
                     indent=1, default=str))
    print("\nELASTICITY (dN%, dt%, eps = dN%/dt%):")
    for row in sorted(rep["elasticity"], key=lambda r: (r[5] is None, -(r[5] or 0) if (r[4] or 0) > 0 else 0)):
        print(row)
    print("\nTIMELINE:")
    for row in rep["timeline_first_unit"]:
        print(row)
