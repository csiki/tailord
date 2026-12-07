import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import scen, graph3, arch, sim3
from scen import P, G0
from arch import Genome
arch.CHARS_PER_TOKEN[248320] = 4.2
Q35 = Genome(name="Qwen3.5-4B", d=2560, n_units=8, r=3, hq=16, hkv=4, hd=256, attn_gate=True, hk=16, hv=32, dk=128,
             E=0, f_dense=9216, vocab=248320, kv_bits=16, wbits=4, head_bits=8)

def q35(G, ctx, mtp, acc=None):
    scen.install()
    g = Q35.copy(ctx=ctx + 64, ctx_max=ctx + 64, mtp=mtp, draft_vocab=98304 if mtp else 0)
    old = P.a1
    if acc is not None:
        graph3.acceptance = lambda gg: acc
    v = sim3.simulate3(graph3.build(g, G, parallel=False), G)["time"]
    td = sim3.simulate3(graph3.build_draft(g, G), G)["time"] if mtp else 0
    graph3.acceptance = scen.acc
    a = acc if (acc is not None and mtp) else (scen.acc(g) if mtp else 1.0)
    return a / (mtp * td + v), v, td

if __name__ == "__main__":
    REAL = {0: (291.7, 414.5, 1.707), 4096: (278.9, 435.8, 1.880), 32768: (215.3, 355.4, 1.962)}
    for lab, G in [("their constants", G0), ("measured 4", replace(G0, **scen.MEAS4)), ("measured all", replace(G0, **scen.MEASALL)),
                   ("in-situ", replace(G0, **scen.INSITU))]:
        for page in (65536, 0):
            P.page = page
            for ctx, (r0, r1, acc) in REAL.items():
                t0, v0, _ = q35(G, ctx, 0); t1, v1, td = q35(G, ctx, 1, acc)
                print(f"sim3 {lab:15s} page {page:5d} {ctx//1024:2d}k  noMTP {r0:6.1f}->{t0:6.1f} ({(t0-r0)/r0*100:+5.1f}%)  MTP1 {r1:6.1f}->{t1:6.1f} ({(t1-r1)/r1*100:+5.1f}%)  step {v0*1e6:.0f}us verify {v1*1e6:.0f}us (+{(v1-v0)*1e6:.0f}) draft {td*1e6:.0f}us", flush=True)
