import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import scen
from scen import P, G0
from anchor import q35
P.page = 0
best = None
for eta in [0.86, 0.87, 0.875, 0.88, 0.885, 0.89, 0.90]:
    G = replace(G0, **dict(scen.INSITU, eta_stream=eta))
    t0 = q35(G, 4096, 0)[0]; print("eta", eta, round(t0, 1), flush=True)
    if best is None or abs(t0 - 278.9) < abs(best[1] - 278.9): best = (eta, t0)
eta = best[0]; G = replace(G0, **dict(scen.INSITU, eta_stream=eta))
for v in [0, 1, 1.5, 2, 2.5, 3, 4]:
    P.verify = v
    t1 = q35(G, 4096, 1, 1.880)[0]; print("verify", v, round(t1, 1), flush=True)
P.verify = 0
for ctx, r in [(0, 291.7), (32768, 215.3)]:
    print("check noMTP", ctx, round(q35(G, ctx, 0)[0], 1), r)
