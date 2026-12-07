import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scen, mix, perf, arch
from dataclasses import replace
from scen import P, G0, designs
for lab, G, kw in [("S0", G0, {}), ("S4", replace(G0, **dict(scen.INSITU, eta_stream=0.88)), dict(page=0, attn_eff=0.87, verify=1.5))]:
    scen.apply_P(kw); scen.install(); G = replace(G, page_bytes=P.page); mix.G = G; mix.TC_EFF = 0.6*G.tc_flops_fp32acc; perf.MEGA_ATTN_EFF=P.attn_eff
    perf.fit_surrogate(G, 30, 10, verbose=False)
    for n in ("main", "Pool"):
        g = designs()[n].copy(ctx=131072, ctx_max=131072)
        pf = mix.RHO * mix.prefill_tok(g)
        for A in mix.W:
            ga = mix.adapt(g, A); dec = perf.token_time_fast(ga, G)
            tc = sum(o.flops for o in mix.forward_ops(ga, G, ga.mtp+1) if o.unit == "tc")/G.tc_flops_fp32acc/(mix.acceptance(ga)*A)
            print(lab, n, A, f"mtp{ga.mtp} dec {dec*1e6:.0f}us  tc+prefill {(tc+pf)*1e6:.0f}us  bound={'prefill' if tc+pf>dec else 'decode'}")
