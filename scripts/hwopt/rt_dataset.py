"""Per-kernel + per-step runtime dataset from GPU·viz captures (clean decode timings, 3090 Ti, 1860 MHz).

    python scripts/hwopt/rt_dataset.py            # all known int8 bundles (train) + data/gpuviz/rt_* (held-out)
    python scripts/hwopt/rt_dataset.py --only rt_ # just the held-out ones (appends/replaces by tag)

-> data/hwopt/rt/kernels.parquet (one row per launch) and data/hwopt/rt/steps.parquet (one row per tag x scenario).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/hwopt/rt"
GV = ROOT / "data/gpuviz"
# training bundles: real Qwen3.5 checkpoints and pilot variants (int8, captured 11-14 .. 11-17) + the op-best after fixes
TRAIN = ["4b_int8", "4b_int8_d2k", "4b_int8_d8k", "hw_08B_int8", "hw_2B_int8", "hw_4b_drop16-18_20", "hw_4b_drop17-18",
         "hw_4b_drop17", "hw_4b_ffn6144", "hw_4b_ffn7680", "hw_4b_loop16-19", "hw_4b_loop17", "hw_4b_loop8-23", "hw_4b_vocab64k",
         "hw_4b_vocab96k", "hw_r1_d12-13_v96k_f7680", "hw_r1_d8_v96k_f7680", "hw_r1_v96k_f7680", "hw_rand_opbest_fix"]
KEEP = ["i", "kernel", "op", "op_generic", "layer", "kind", "family", "ncta", "ctas_per_sm", "waves", "occupancy", "regs", "smem",
        "threads", "warps_per_cta", "bytes", "op_bytes", "flops", "dur", "limiter"]


def model_dims(model_dir: Path) -> dict:
    """Effective decoder dims of a model dir (HF checkpoint or hwopt variant: layer remap, vocab/FFN selects)."""
    vj = model_dir / "variant.json"
    var = json.loads(vj.read_text()) if vj.exists() else {}
    base = (model_dir / var["base"]).resolve() if var.get("base") and not var.get("random_init") else model_dir
    cfg = json.loads((base / "config.json").read_text())
    t = cfg.get("text_config", cfg)
    types = t.get("layer_types") or ["full_attention" if (i + 1) % t["full_attention_interval"] == 0 else "linear_attention"
                                     for i in range(t["num_hidden_layers"])]
    layers = var.get("layers") or list(range(len(types)))
    if var.get("random_init"):
        layers = list(range(len(types)))
    sel = var.get("select", {})
    vocab = len(sel["vocab"]) if "vocab" in sel else t["vocab_size"]
    dffs = [len(sel[str(i)]["ffn"]) if str(i) in sel and "ffn" in sel[str(i)] else t.get("intermediate_size", 0) for i in layers]
    return dict(d=t["hidden_size"], nq=t["num_attention_heads"], nkv=t["num_key_value_heads"], hd=t["head_dim"],
                nv=t["linear_num_value_heads"], nk=t["linear_num_key_heads"], dff=int(round(sum(dffs) / len(dffs))),
                vocab=vocab, tied=bool(cfg.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
                E=t.get("num_experts", 0), topk=t.get("num_experts_per_tok", 0), de=t.get("moe_intermediate_size", 0),
                ds=t.get("shared_expert_intermediate_size", 0),
                layer_types=["attn" if types[i] == "full_attention" else "gdn" for i in layers])


def clean_step_only(b, sc):
    """Median clean step of the steady-state graph (same rule as Builder.decode) when the trace alignment fails."""
    from collections import defaultdict
    from oops.gpuviz import nsys_io as N
    from oops.gpuviz.build import pick_median
    ckern, capi, cnv = b.cl
    cs = N.split_graph_steps(N.window(ckern, cnv, f"run:{sc}"))
    cnt = defaultdict(int)
    for x in cs:
        cnt[len(x)] += 1
    L = max(cnt, key=cnt.get)
    return pick_median([x for x in cs if len(x) == L])[1] / 1e6


def aligned_clean(b, sc):
    """Per-kernel records from the clean graph when Builder.decode's strict program/graph length check fails: align the
    program's kernel names to the graph's (difflib), take durations and grids from the clean kernels."""
    import difflib
    from collections import defaultdict
    from oops.gpuviz import nsys_io as N
    from oops.gpuviz.build import pick_median
    ckern, capi, cnv = b.cl
    cs = N.split_graph_steps(N.window(ckern, cnv, f"run:{sc}"))
    cnt = defaultdict(int)
    for x in cs:
        cnt[len(x)] += 1
    Lm = max(cnt, key=cnt.get)
    csel, cmed = pick_median([x for x in cs if len(x) == Lm])
    names = [k["name"] for k in csel]
    progs = {k: v for k, v in b._program_ops().items() if k.startswith(sc + "|")}
    best = max(progs, key=lambda k: difflib.SequenceMatcher(None, [x[2] for x in progs[k]], names, autojunk=False).ratio())
    seq = progs[best]
    sm = difflib.SequenceMatcher(None, [x[2] for x in seq], names, autojunk=False)
    out = []
    for blk in sm.get_matching_blocks():
        for j in range(blk.size):
            i_p, i_c = blk.a + j, blk.b + j
            k = csel[i_c]
            g = k.get("grid") or (1, 1, 1)
            g = g if isinstance(g, (list, tuple)) else (g, 1, 1)
            ncta = int(np.prod(g))
            dur = k["end"] - k["start"]
            out.append(dict(i=i_c, kernel=k["name"], op=seq[i_p][1], op_generic=None, layer=None, kind=None,
                            family="attn" if "attn" in k["name"] else ("gdn" if "gdn" in k["name"] else
                                                                        ("lm_head" if seq[i_p][1] == "lm_head" else "dense_proj")),
                            ncta=ncta, ctas_per_sm=None, waves=None, occupancy=None, regs=k.get("regs"), smem=k.get("smem"),
                            threads=None, warps_per_cta=None, bytes=None, op_bytes=None, flops=None, dur=dur, limiter=None,
                            dur_us=dur / 1e3, dur_us_clean=dur / 1e3, grid=str(g)))
    return cmed / 1e6, out


def extract(tag: str):
    from oops.gpuviz.build import Builder
    meta = json.loads((GV / tag / "meta.json").read_text())
    dims = model_dims(Path(meta["model"]))
    b = Builder(GV / tag)
    krows, srows = [], []
    for sc in [ph[4:] for ph in meta["phases"] if ph.startswith("run:")]:
        try:
            S = b.decode(sc, "x")
        except Exception as e:  # noqa: BLE001
            print(f"  {tag} {sc}: {e!r} -> aligned fallback"[:200])
            al = aligned_clean(b, sc)
            if al:
                st, L = al
                for x in L:
                    x.update(tag=tag, sc=sc)
                krows += L
                srows.append(dict(tag=tag, sc=sc, depth=meta["depth"], step_ms=st, tpc=None, n_launch=len(L), sum_dur_ms=None,
                                  model=meta["model"], **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in dims.items()}))
                continue
            st = clean_step_only(b, sc)
            if st:
                srows.append(dict(tag=tag, sc=sc, depth=meta["depth"], step_ms=st, tpc=None, n_launch=0, sum_dur_ms=None,
                                  model=meta["model"], **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in dims.items()}))
            continue
        L = S["launches"]
        tot = sum(x["dur"] for x in L)
        scale = S["step_ms_clean"] * 1e6 / tot      # launch durations -> clean step length (gaps included)
        for x in L:
            r = {k: x.get(k) for k in KEEP}
            r.update(tag=tag, sc=sc, dur_us=x["dur"] / 1e3, dur_us_clean=x["dur"] * scale / 1e3, grid=str(x.get("grid")))
            krows.append(r)
        srows.append(dict(tag=tag, sc=sc, depth=meta["depth"], step_ms=S["step_ms_clean"], tpc=S.get("tokens_per_cycle"),
                          n_launch=len(L), sum_dur_ms=tot / 1e6, model=meta["model"], **{k: (json.dumps(v) if isinstance(v, list) else v)
                                                                                      for k, v in dims.items()}))
    return krows, srows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    tags = TRAIN + sorted(p.name for p in GV.glob("rt_*") if (p / "clean/meta.json").exists()) + \
        sorted(p.name for p in GV.glob("rtcal_*") if (p / "clean/meta.json").exists())
    if a.only:
        tags = [t for t in tags if t.startswith(a.only)]
    kf, sf = OUT / "kernels.parquet", OUT / "steps.parquet"
    K = pd.read_parquet(kf) if kf.exists() else pd.DataFrame()
    S = pd.read_parquet(sf) if sf.exists() else pd.DataFrame()
    for t in tags:
        print(t, flush=True)
        kr, sr = extract(t)
        if not K.empty:
            K = K[K.tag != t]
            S = S[S.tag != t]
        K = pd.concat([K, pd.DataFrame(kr)], ignore_index=True)
        S = pd.concat([S, pd.DataFrame(sr)], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    K.to_parquet(kf)
    S.to_parquet(sf)
    print(S[["tag", "sc", "depth", "step_ms", "tpc", "n_launch"]].to_string())


if __name__ == "__main__":
    main()
