"""Sequential (mixer -> FFN) vs parallel block (PaLM/GPT-J: mixer and FFN both read the same input,
outputs summed in one reduction). Same weights, same bytes; fewer global sync stages on the critical path."""
import json
from arch import layer_kinds, layer_ops, head_ops, mtp_ops, acceptance, Op, CHARS_PER_TOKEN
from perf import from_genes
from sched import transform, gpu
from sim import simulate

def build(g, n_tok, parallel):
    ops = []
    for li, (kind, local) in enumerate(layer_kinds(g)):
        mix = layer_ops(g, gpu, kind, li, n_tok, local)
        ffn = layer_ops(g, gpu, "ffn", li, n_tok)
        if not parallel:
            ops += mix + ffn
            continue
        start = len(ops)
        prev_end = tuple(i for i in (start - 1, getattr(build, "_other", None)) if i is not None and i >= 0)
        # mixer chain
        for k, o in enumerate(mix):
            o.after = prev_end if k == 0 else (start + k - 1,)
        ops += mix
        m_end = len(ops) - 1
        f0 = len(ops)
        for k, o in enumerate(ffn):
            o.after = prev_end if k == 0 else (f0 + k - 1,)
        ops += ffn
        build._other = m_end            # next layer waits for both chains
    build._other = None
    if parallel:
        h = head_ops(g, gpu, n_tok=n_tok * g.batch)
        h[0].after = (len(ops) - 1, m_end)
        ops += h
    else:
        ops += head_ops(g, gpu, n_tok=n_tok * g.batch)
    return ops

def tok(g, parallel, kw):
    ops = build(g, g.mtp + 1, parallel)
    if kw.get("local"):
        kw = dict(kw); kw["local"] = False   # keep deps explicit here
    ov, gv = transform(ops, **kw)
    for o_new, o_old in zip(ov, ops):
        o_new.after = o_old.after
    tv = simulate(ov, gv, "mega")["time"]
    od, gd = transform(mtp_ops(g, gpu), **kw)
    td = simulate(od, gd, "mega")["time"]
    return CHARS_PER_TOKEN[g.vocab] / 4.2 / ((g.mtp * td + tv) / acceptance(g)), tv

g = from_genes(json.load(open("search_result.json"))["best"])
kw = dict(tile_kb=32, page_kb=64, local=False, fuse_red=True)
for p in (False, True):
    t, tv = tok(g, p, kw)
    print(("parallel   " if p else "sequential ") + f"block: {t:6.0f} tok/s  verify {tv*1e6:6.0f} us")
