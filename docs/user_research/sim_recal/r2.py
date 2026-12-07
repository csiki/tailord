import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
from hw import RTX3090TI as G
import perf, sim_v1, arch
from perf import from_genes
g = from_genes(json.load(open("search_result.json"))["best"])
print("pregate exact:", perf.tok_per_s(g.copy(pregate=True), G, exact=True))
# sim_v1
from arch import forward_ops, mtp_ops, acceptance, CHARS_PER_TOKEN
gm = perf._gpu_mega(G)
tv = sim_v1.simulate(forward_ops(g,G,3), gm, "mega")["time"]; td = sim_v1.simulate(mtp_ops(g,G), gm, "mega")["time"]
print("sim_v1:", CHARS_PER_TOKEN[g.vocab]/4.2/((2*td+tv)/acceptance(g)), tv*1e6, td*1e6, acceptance(g))
