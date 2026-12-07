"""Megakernel schedule optimization (inner loop) for a fixed architecture.

Knobs searched on the event simulator:
  tile_kb      weight bytes per task (task granularity)
  page_kb      smem bytes of next-task weights prefetched (prefetch depth)
  local        dependency relaxation with SM affinity:
                 lin_in -> lin_rec   (head-aligned in-proj tiles; recurrence waits only for its heads)
                 qkv -> attn          (kv-group aligned)
                 attn -> attn_red
                 exp_up -> exp_down   (expert-affine: down-proj on the SM that did that expert's up-proj)
  fuse_red     fold attention reduction into the O-proj prologue (one fewer sync stage)
Reports time, DRAM utilisation and the gain of each knob.
"""
import json, math, itertools
from dataclasses import replace
from hw import RTX3090TI
import perf
from arch import forward_ops, Op
from perf import from_genes
from sim import simulate

gpu = replace(RTX3090TI, attn_eff=perf.MEGA_ATTN_EFF)
LOCAL_PAIRS = {("lin_in", "lin_rec"), ("qkv", "attn"), ("attn", "attn_red"), ("exp_up", "exp_down")}


def transform(ops, tile_kb=48, page_kb=64, local=False, fuse_red=False):
    out = []
    for op in ops:
        if fuse_red and op.name == "attn_red":
            continue
        o = Op(**op.__dict__)
        if o.w > 0:
            o.ntiles = int(max(1, min(4 * gpu.n_sm, math.ceil(o.w / (tile_kb * 1024)))))
        out.append(o)
    if local:
        for a, b in zip(out, out[1:]):
            if (a.name, b.name) in LOCAL_PAIRS and a.layer == b.layer:
                b.dep = "local"
                if b.name == "exp_down":
                    b.ntiles = a.ntiles          # expert-affine 1:1
    return out, replace(gpu, page_bytes=page_kb * 1024)


def run(g, units=2, n_tok=None, **kw):
    n_tok = n_tok or g.mtp + 1
    ops, gg = transform(forward_ops(g, gpu, n_tok, units=units), **kw)
    r = simulate(ops, gg, "mega")
    return r["time"], r["dram_util"]


if __name__ == "__main__":
    g = from_genes(json.load(open("search_result.json"))["best"])
    base = dict(tile_kb=48, page_kb=64, local=False, fuse_red=False)
    t0, u0 = run(g, **base)
    print(f"baseline schedule (2 units, verify n={g.mtp+1}): {t0*1e6:.1f} us, DRAM util {u0*100:.1f}% of peak")
    res = {"baseline": (t0, u0)}
    print("\n-- one knob at a time --")
    for k, vals in [("tile_kb", [16, 32, 96, 192, 384]), ("page_kb", [0, 16, 32, 96]),
                    ("local", [True]), ("fuse_red", [True])]:
        for v in vals:
            kw = dict(base, **{k: v})
            t, u = run(g, **kw)
            res[f"{k}={v}"] = (t, u)
            print(f"{k:9s}={str(v):5s}  {t*1e6:7.1f} us  ({(t0/t-1)*100:+5.1f}%)  util {u*100:5.1f}%")
    print("\n-- joint grid --")
    best = None
    for tk, pk, lo, fr in itertools.product([32, 48, 96, 192], [32, 64, 96], [False, True], [False, True]):
        t, u = run(g, tile_kb=tk, page_kb=pk, local=lo, fuse_red=fr)
        if best is None or t < best[0]:
            best = (t, u, dict(tile_kb=tk, page_kb=pk, local=lo, fuse_red=fr))
    t, u, kw = best
    print(f"best schedule {kw}: {t*1e6:.1f} us ({(t0/t-1)*100:+.1f}%), util {u*100:.1f}%")
    # full model check, verify step + drafts
    tf0, uf0 = run(g, units=None, **base)
    tf1, uf1 = run(g, units=None, **kw)
    print(f"full verify step: {tf0*1e6:.0f} -> {tf1*1e6:.0f} us; util {uf0*100:.1f}% -> {uf1*100:.1f}%")
    json.dump(dict(base=[tf0, uf0], best=[tf1, uf1], best_kw=kw,
                   knobs={k: list(v) for k, v in res.items()}), open("sched_result.json", "w"), indent=1)
