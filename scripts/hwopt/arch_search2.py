"""Architecture search v2: shapes × rows. Every weight pass carries R = (k+1) · P · K activation rows
(k MTP drafts, P parallel streams [ParScale], K loops run cross-loop-parallel [PLT/Ouro]) so the 3090 Ti's tensor cores
work while the weights stream. Quality gains of P and K come from literature priors (no data in archdb); see
plan/ARCH_SEARCH.md §v2. No training, no GPU.

    python scripts/hwopt/arch_search2.py search --minutes 240
    -> data/hwopt/arch2/{front.json, archive.parquet, log.jsonl}
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
import arch_search as AS  # noqa: E402

OUT = ROOT / "data/hwopt/arch2"
PEAK_TC = 141e12        # fp16-acc32 mma peak, measured after gpu-unlock (STATE 11-04: 141-144 TFLOPS)
EFF_TC = 0.74           # achieved share on the 35B prefill GEMMs (70-78% of mma peak, STATE 11-06)
DRAM_PEAK = 1008e9
P_ACC = 0.71            # per-draft acceptance that reproduces the measured MTP-3 tokens/cycle (2.58)

# ------------------------------------------------------------------ literature priors (equivalent-parameter multipliers)
KNOW = {"pool_mmlu", "pool_mmlu_pro", "oll2_mmlu_pro"}
REASON = {"oll2_bbh", "oll2_math_l5", "oll2_musr", "oll2_gpqa"}


def m_parscale(P, target):
    """ParScale (2505.10475, Eq. 5): N_eff = N (k ln P + 1); k = 0.39 on code (Stack-V2), 0.33 on general text (Pile);
    reasoning-heavy targets get the code value."""
    k = 0.39 if target in REASON else 0.33
    return 1 + k * math.log(P)


def m_loop(K, target):
    """Ouro (2510.25741): 4 shared loops ≈ 2.9-3.1x params on nearly all benchmarks, gains from knowledge manipulation,
    not storage (2 bits/param either way) -> reasoning targets c = 1.08 (K=4 -> 2.5x), knowledge targets c = 0.36
    (K=4 -> 1.5x). Trained depth was 4: beyond it only +10% per e-fold. PLT cross-loop parallelism keeps ~90% of the
    naive loop's gain (2510.24824) -> 0.9 on the log gain."""
    c = 1.08 if target in REASON else 0.36
    k_eff = min(K, 4)
    m = 1 + 0.9 * c * math.log(k_eff)
    if K > 4:
        m *= 1 + 0.1 * math.log(K / 4)
    return m


def tpc(k):
    return sum(P_ACC ** i for i in range(k + 1))


ROWS = dict(P=[1, 2, 4, 8, 16], K=[1, 2, 3, 4, 6, 8], k=[0, 1, 3, 7])


# ------------------------------------------------------------------ speed with rows
_SP = None


def _w_init():
    global _SP
    import warnings
    warnings.filterwarnings("ignore")
    _SP = AS.Speed()


def shape_launches(S, a: AS.Arch):
    """Per-launch durations (µs, calibrated) of the shape's plain step and MTP-3 cycle at T=1/4 rows."""
    D = dict(d=a.d, dff=a.dff, nq=a.nq, nkv=a.nkv, hd=a.hd, nk=a.nk, nv=a.nv, vocab=a.vocab)
    kinds = ["attn" if t == "full_attention" else "gdn" for t in a.layer_types()]
    out = {}
    for sid in ("decode_plain", "decode_k3"):
        ls = S.launches_dims(D, kinds, sid)
        pr = S.SIM.simulate_cal(ls, S.P, S.f, False, S.cal)
        c = S.tpl[sid]["meas"] / S.parent_pred[sid]
        out[sid] = [(L.get("family"), (L.get("bytes") or 0.0), (p["t1"] - p["t0"]) * c / 1e3, L.get("op_generic") or "") for L, p in zip(ls, pr)]
    return out


def cycle(SL, a: AS.Arch, P, K, k):
    """Cycle time (µs) and utilisation for rows (k, P, K). Weight GEMVs become GEMMs over R rows: max(memory time,
    2 R params / (EFF_TC PEAK_TC)); GDN state per stream; attention KV per stream
    (PLT shares KV / state across loops), +5% of the kernel per extra query row; LM head on (k+1) aggregated rows;
    MTP drafts sequential, one draft-head pass each."""
    R = (k + 1) * P * K
    t = 0.0
    flops = 0.0
    byt = 0.0
    tc_rate = EFF_TC * PEAK_TC
    for fam, b, us, og in SL["decode_plain"]:
        if fam == "dense_proj":
            tc = 2 * R * b / tc_rate * 1e6
            t += max(us, tc) + (0.0 if R == 1 else 1.0)          # +1 µs: row-batched kernel setup
            flops += 2 * R * b
            byt += b
        elif fam in ("gdn", "attn"):
            # recurrent state (GDN) / KV (attention) per parallel stream; loops reuse the first loop's state/KV as in PLT
            # (KV sharing + gated sliding window), drafts and loops add only query-side rows: +5% of the kernel per row
            t += max(us, b * P / (0.85 * DRAM_PEAK) * 1e6) + us * 0.05 * (R / P - 1)
            byt += b * P
        elif fam == "lm_head":
            tc = 2 * (k + 1) * b / tc_rate * 1e6
            t += max(us, tc)
            flops += 2 * (k + 1) * b
            byt += b
        else:
            t += us
            byt += b
    if k:
        draft = sum(us for fam, _, us, _ in SL["decode_k3"] if fam == "draft") / 3.0
        t += k * draft
        byt += k * sum(b for fam, b, _, _ in SL["decode_k3"] if fam == "draft") / 3.0
    if k and not SL.get("_calib"):
        SL["_calib"] = 1.0
        SL["_calib"] = sum(us for _, _, us, _ in SL["decode_k3"]) / cycle(SL, a, 1, 1, 3)["cycle_us"]
    if k:
        t *= SL.get("_calib", 1.0)      # row-model MTP-3 cycle == the simulated MTP-3 cycle of this shape
    tok = tpc(k)
    return dict(R=R, cycle_us=t, tok_s=1e6 * tok / t, tensor=flops / (t * 1e-6) / PEAK_TC, dram=byt / (t * 1e-6) / DRAM_PEAK)


def vram(a: AS.Arch, P, K):
    p = a.params()
    kv = (p["n_att"] + 1) * 2 * a.nkv * a.hd * AS.CTX_MEM * 2 * P
    st = p["n_gdn"] * a.nv * 128 * 128 * 4 * P            # loops share the first loop's state (PLT)
    base = a.vram_gb() - ((p["n_att"] + 1) * 2 * a.nkv * a.hd * AS.CTX_MEM * 2 + p["n_gdn"] * a.nv * 128 * 128 * 4) / 1e9
    return base + (kv + st) / 1e9


def _w_eval(a):
    try:
        SL = shape_launches(_SP, a)
    except Exception:
        return a, []
    recs = []
    for P in ROWS["P"]:
        for K in ROWS["K"]:
            v = vram(a, P, K)
            if v > AS.VRAM_GB:
                continue
            for k in ROWS["k"]:
                c = cycle(SL, a, P, K, k)
                recs.append(dict(P=P, K=K, k=k, vram=v, **c))
    return a, recs


def prior_quality(q_base, T, P, K):
    """Equivalent-parameter multipliers converted to score points with the predictor's own size slope per target."""
    out = []
    for t, q in zip(T, q_base):
        m = m_parscale(P, t) * m_loop(K, t)
        out.append(q + SLOPE[t] * math.log10(m))
    return np.array(out)


SLOPE = {}


def fit_slopes(Q):
    """Points per decade of non-embedding params of the predictor on the Qwen3.5 family (0.8B -> 9B), per target."""
    names = ["Qwen3.5-0.8B-Base", "Qwen3.5-9B-Base"]
    archs = [AS.anchor_arch(n) for n in names]
    q, _, _ = Q.predict(archs)
    dec = math.log10(archs[1].params()["nonemb"] / archs[0].params()["nonemb"])
    for j, t in enumerate(Q.T):
        SLOPE[t] = float((q[1, j] - q[0, j]) / dec)
    return SLOPE


# ------------------------------------------------------------------ search
def search(minutes=240, workers=8, pop=1000, batch=1500, seed=0):
    import pandas as pd
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    Q = AS.Quality()
    fit_slopes(Q)
    (OUT / "priors.json").write_text(json.dumps(dict(slope_per_decade=SLOPE, peak_tc=PEAK_TC, eff_tc=EFF_TC, p_acc=P_ACC,
                                                     parscale={t: [round(m_parscale(P, t), 3) for P in ROWS["P"]] for t in Q.T},
                                                     loop={t: [round(m_loop(K, t), 3) for K in ROWS["K"]] for t in Q.T}), indent=1))
    seen, recs_all = set(), []
    t0 = time.time()
    logf = open(OUT / "log.jsonl", "a")
    ctx = get_context("fork")
    with ctx.Pool(workers, initializer=_w_init) as pool:
        def evaluate(archs):
            archs = [a for a in dict.fromkeys(archs) if a.key() not in seen and a.vram_gb() <= AS.VRAM_GB]
            if not archs:
                return []
            res = pool.map(_w_eval, archs, chunksize=8)
            qb, _, _ = Q.predict([a for a, _ in res])
            new = []
            for (a, recs), q in zip(res, qb):
                seen.add(a.key())
                if not recs:
                    continue
                best = []
                for r in recs:
                    qq = prior_quality(q, Q.T, r["P"], r["K"])
                    best.append(dict(**dataclasses.asdict(a), **r, q=float(qq.mean()), q_base=float(q.mean()),
                                     mmlu_pro=float(qq[Q.T.index("pool_mmlu_pro")]), N=a.params()["nonemb"]))
                d = pd.DataFrame(best)
                d = d[AS.nondominated_rank(d[["tok_s", "q"]].values) == 0]   # keep the shape's own front of row settings
                new.append(d)
            if new:
                nd = pd.concat(new, ignore_index=True)
                recs_all.append(nd)
                return nd
            return pd.DataFrame()

        def front2d(df):
            d = df.sort_values(["tok_s", "q"], ascending=False)
            best, keep = -1e9, []
            for i, q in zip(d.index, d.q.values):
                if q > best:
                    keep.append(i)
                    best = q
            return d.loc[keep].sort_values("tok_s")

        popdf = evaluate([AS.Arch()] + [AS.random_arch(rng) for _ in range(batch)])
        gen = 0
        while time.time() - t0 < minutes * 60:
            popdf = popdf.assign(rank=AS.nondominated_rank(popdf[["tok_s", "q"]].values)).sort_values("rank").head(pop)
            popdf = popdf.assign(cd=AS.crowding(popdf[["tok_s", "q"]].values))
            fields = list(dataclasses.asdict(AS.Arch()))
            parents = [AS.Arch(**{f: (bool(r[f]) if f == "tied" else int(r[f])) for f in fields}) for _, r in popdf.iterrows()]
            w = 1.0 / (1 + popdf["rank"].values) * (1 + np.minimum(popdf["cd"].values, 3))
            kids = [AS.mutate(rng.choices(parents, weights=w)[0], rng) for _ in range(batch)] + [AS.random_arch(rng) for _ in range(batch // 10)]
            nd = evaluate(kids)
            popdf = pd.concat([popdf.drop(columns=["rank", "cd"]), nd], ignore_index=True) if len(nd) else popdf.drop(columns=["rank", "cd"])
            gen += 1
            alldf = pd.concat(recs_all, ignore_index=True)
            fr = front2d(alldf)
            rec = dict(gen=gen, t=round(time.time() - t0), shapes=len(seen), rows_settings=len(alldf), front=len(fr),
                       rate_shapes=round(len(seen) / (time.time() - t0), 1),
                       best_q_at_parent_k3=round(float(alldf[alldf.tok_s >= 393].q.max()), 2),
                       best_q_at_2x=round(float(alldf[alldf.tok_s >= 787].q.max()), 2))
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            fr.to_json(OUT / "front.json", orient="records", indent=1)
            if gen % 10 == 0:
                alldf.to_parquet(OUT / "archive.parquet")
            print(json.dumps(rec), flush=True)
    alldf = pd.concat(recs_all, ignore_index=True)
    alldf.to_parquet(OUT / "archive.parquet")
    return alldf


def check():
    """Parent under the rows model: reproduce plain and MTP-3, then show what rows add."""
    _w_init()
    Q = AS.Quality()
    fit_slopes(Q)
    a = AS.Arch()
    SL = shape_launches(_SP, a)
    q, _, _ = Q.predict([a])
    print("slopes", {t: round(v, 1) for t, v in SLOPE.items()})
    for P, K, k in [(1, 1, 0), (1, 1, 3), (4, 1, 3), (1, 4, 3), (4, 4, 3), (8, 4, 3), (4, 4, 7)]:
        c = cycle(SL, a, P, K, k)
        qq = prior_quality(q[0], Q.T, P, K)
        print(f"P{P} K{K} k{k}: R {c['R']:3d} cycle {c['cycle_us']:7.0f} us  tok/s {c['tok_s']:6.0f}  tensor {c['tensor']*100:5.1f}%  "
              f"dram {c['dram']*100:5.1f}%  q {qq.mean():.1f} (base {q[0].mean():.1f})  vram {vram(a, P, K):.1f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "search"])
    ap.add_argument("--minutes", type=float, default=240)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    check() if a.cmd == "check" else search(a.minutes, a.workers)


if __name__ == "__main__":
    main()
