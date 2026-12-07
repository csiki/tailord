import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, sys
from hw import RTX3090TI as G
import perf
from perf import from_genes
g = from_genes(json.load(open("search_result.json"))["best"])
print(g)
t=time.time(); print("exact tok/s (8k):", perf.tok_per_s(g, G, exact=True), time.time()-t)
perf.fit_surrogate(G, 30, 10)
print("fast:", perf.tok_per_s(g, G))
