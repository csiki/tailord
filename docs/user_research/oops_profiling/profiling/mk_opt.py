"""Megakernel implementation optimizer on the calibrated simulator (query the model, not the GPU).

Three jobs:
  sens     measurement priority: d log(step time) / d log(constant) for every hw constant, on a model graph.
           Big |elasticity| = measure that constant first and best; ~0 = an assumption that does not matter.
  search   megakernel knobs for a fixed model: lanes K (warp-specialised tasks per SM), prefetch page bytes,
           tile bytes per task, max tasks per op, parallel blocks. Proxy graph (n_units=2) for the sweep,
           full graph to confirm the top configs. Objective = calibrated step time (calib.corrected_time).
  propose  active learning: emit mk_proto.py commands for the top configs + the most UNCERTAIN ones (where
           sim and residual model disagree most / farthest from measured points). Run them on the 3090 Ti,
           then fit_hw.py -> calib.py --refresh -> mk_opt.py search again. Stop when the predicted winner
           stops changing and its measured time is within 5 % of prediction.

Usage: python mk_opt.py sens   [--model main --ctx 131072 --units 2]
       python mk_opt.py search [--model main --full-top 3]
       python mk_opt.py propose
"""
import argparse, itertools, json, math, os, random, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

CONSTS = ["eta_stream", "cap_sm", "t_sync", "t_task", "clock_hz", "tc_flops_fp32acc", "cuda_flops", "iss_cuda",
          "iss_byte"]
KNOBS = dict(K=[1, 2, 3, 4], page=[0, 32768, 65536, 98304], tile=[16384, 32768, 65536, 131072],
             cap=[168, 336, 672], parallel=[False, True])


def _sim(args):
    model, ctx, units, knobs, over = args
    from dataclasses import replace
    import mk_proto
    from sim3 import simulate3
    ops, G = mk_proto.ops_for(model, ctx, tile=knobs["tile"], cap=knobs["cap"], parallel=knobs["parallel"],
                              n_units=units)
    if over:
        G = replace(G, **over)
    r = simulate3(ops, G, K=knobs["K"], page=knobs["page"], attn_eff=getattr(G, "attn_eff", 0.8) if G.attn_eff != 1.0 else 0.8)
    n_tasks = sum(max(1, int(o["ntiles"])) for o in ops)
    return dict(knobs=knobs, over=over, t=r["time"], util=r["util"], n_tasks=n_tasks,
                bytes=sum(o["w"] + o["s"] for o in ops))


DEFAULT = dict(K=3, page=65536, tile=32768, cap=336, parallel=True)


def sens(a):
    from hw import measured
    G = measured()
    jobs = [(a.model, a.ctx, a.units, DEFAULT, {})]
    for c in CONSTS:
        v = getattr(G, c)
        for f in (0.8, 1.25):
            jobs.append((a.model, a.ctx, a.units, DEFAULT, {c: v * f}))
    with Pool(a.procs) as p:
        res = p.map(_sim, jobs)
    t0 = res[0]["t"]
    rows = []
    for i, c in enumerate(CONSTS):
        lo, hi = res[1 + 2 * i]["t"], res[2 + 2 * i]["t"]
        el = (math.log(hi) - math.log(lo)) / (math.log(1.25) - math.log(0.8))
        rows.append((c, el, getattr(G, c)))
    rows.sort(key=lambda r: -abs(r[1]))
    print(f"base step {t0*1e6:.1f} us  ({a.model}, ctx {a.ctx}, units {a.units or 'full'})")
    print(f"{'constant':18s} {'elasticity':>10s}  value")
    for c, el, v in rows:
        print(f"{c:18s} {el:10.3f}  {v:.4g}")
    json.dump(dict(base=t0, rows=rows), open(os.path.join(OUT, f"sens_{a.model}.json"), "w"), indent=1)


def search(a):
    import calib
    space = [dict(zip(KNOBS, v)) for v in itertools.product(*KNOBS.values())]
    random.Random(0).shuffle(space)
    space = space[: a.budget]
    if DEFAULT not in space:
        space.insert(0, DEFAULT)
    t = time.time()
    with Pool(a.procs) as p:
        res = p.map(_sim, [(a.model, a.ctx, a.units, k, {}) for k in space])
    for r in res:
        s_like = dict(lanes=r["knobs"]["K"], page=r["knobs"]["page"], n_tasks=r["n_tasks"], bytes=r["bytes"])
        r["t_cal"] = calib.corrected_time(r["t"], s_like)
    res.sort(key=lambda r: r["t_cal"])
    base = next(r for r in res if r["knobs"] == DEFAULT)
    print(f"proxy sweep: {len(res)} configs in {time.time()-t:.0f}s; default {base['t_cal']*1e6:.1f} us")
    for r in res[:8]:
        print(f"  {r['t_cal']*1e6:8.1f} us  {r['t_cal']/base['t_cal']:.3f}x  {r['knobs']}  "
              f"dram {r['util']['dram']:.2f} tc {r['util']['tc']:.2f}")
    # main effect of each knob (mean over the sweep), tells which knob matters at all
    eff = {}
    for k, vals in KNOBS.items():
        eff[k] = {str(v): sum(r["t_cal"] for r in res if r["knobs"][k] == v) / max(1, sum(1 for r in res if r["knobs"][k] == v)) * 1e6
                  for v in vals}
    print("knob main effects (mean us):", json.dumps(eff, indent=None))
    top = [r["knobs"] for r in res[: a.full_top]]
    if a.full_top:
        with Pool(a.procs) as p:
            full = p.map(_sim, [(a.model, a.ctx, None, k, {}) for k in top + [DEFAULT]])
        for r in full:
            print(f"  FULL {r['t']*1e6:8.1f} us  {r['knobs']}")
        res_full = full
    else:
        res_full = []
    json.dump(dict(proxy=res, full=res_full, effects=eff), open(os.path.join(OUT, f"mkopt_{a.model}.json"), "w"),
              indent=1, default=float)


def propose(a):
    p = os.path.join(OUT, f"mkopt_{a.model}.json")
    if not os.path.exists(p):
        print("run search first")
        return
    d = json.load(open(p))
    res = d["proxy"]
    measured = set()
    import glob
    for f in glob.glob(os.path.join(OUT, "mk_*.json")):
        measured.add(json.load(open(f))["tag"])
    best = res[:3]
    # uncertainty proxy: knob distance from any measured config (unmeasured corners first)
    def dist(k):
        if not measured:
            return 9
        ds = []
        for tag in measured:
            kv = {q[0]: q[1:] for q in tag.split("_")[1:]}
            ds.append(sum([str(k["K"]) != kv.get("L"), str(k["page"]) != kv.get("P"), str(k["tile"]) != kv.get("T"),
                           str(k["cap"]) != kv.get("C"), (not k["parallel"]) != ("S" in kv)]))
        return min(ds)
    far = sorted(res[3:40], key=lambda r: -dist(r["knobs"]))[:3]
    print("# exploit (predicted best) + explore (least covered). Run on the 3090 Ti, then: fit_hw.py; calib.py --refresh")
    for r in best + far:
        k = r["knobs"]
        print(f"python mk_proto.py --model {a.model} --ctx {a.ctx} --lanes {k['K']} --page {k['page']} --tile {k['tile']} "
              f"--cap {k['cap']}{'' if k['parallel'] else ' --serial-blocks'}{' --n-units %d' % a.units if a.units else ''}"
              f"   # sim {r['t']*1e6:.0f} us")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sens", "search", "propose"])
    ap.add_argument("--model", default="main")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--units", type=int, default=2, help="proxy depth (n_units); 0 = full model")
    ap.add_argument("--budget", type=int, default=96)
    ap.add_argument("--full-top", type=int, default=0)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    a.units = a.units or None
    dict(sens=sens, search=search, propose=propose)[a.cmd](a)
