"""Side analyses for the runtime-model figure -> data/hwopt/rt/extras.json
(kernel-family errors on held-out steps, rows KPI, MTP acceptance, fused what-if, search picks re-scored)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
sys.path.insert(0, str(ROOT))
import opmodel as om  # noqa: E402
import rt_fit as F  # noqa: E402
import rt_rows as RR  # noqa: E402
import rtmodel as rt  # noqa: E402

D_ = ROOT / "data/hwopt/rt"


def main():
    out = {}
    S = pd.read_parquet(D_ / "steps.parquet")
    Kd = pd.read_parquet(D_ / "kernels.parquet")
    E = pd.read_parquet(D_ / "eval.parquet")
    P = rt.load_params()
    LV = [k for k, _ in json.loads((D_ / "ladder.json").read_text())]
    H = E[E.split == "holdout"]
    best = min(LV[1:], key=lambda c: (H[c] / H.meas - 1).abs().mean())
    feats_best = dict((k, f) for k, _, f in F.LADDER)[best]
    feats_best = set(feats_best) - {"resid"}
    # kernel families, held-out, predicted configs
    acc = {}
    for row in S[S.tag.str.startswith("rt_")].itertuples():
        g = F.grouped(Kd, row.tag, row.sc)
        for x in rt.kernels(F.dims_of(row), row.sc, int(row.depth)):
            if x.op not in g.index:
                continue
            m = float(g.loc[x.op].us)
            fam = {"gemv_ccB": "gemv_cc"}.get(x.fam, x.fam)
            a = acc.setdefault(fam, [0.0, 0.0, 0.0])
            a[0] += m
            a[1] += abs(rt.k_time(x, {"kernels"}, P) - m)
            a[2] += abs(rt.k_time(x, feats_best, P) - m)
    tot = sum(a[0] for a in acc.values())
    nice = dict(gemv_cc="GEMV 1 row (CUDA cores)", gemv_tc="GEMV 3+ rows (tensor)", gdn="GDN recurrence", attn="attention",
                attn_reduce="attention reduce", lm_head="LM head", draft_head="draft head", small="small (sample, embed, ...)")
    out["fam_err"] = {nice.get(k, k): dict(M1=100 * a[1] / a[0], best=100 * a[2] / a[0], share=a[0] / tot, best_name=f"{best} (no residual)")
                      for k, a in sorted(acc.items(), key=lambda kv: -kv[1][0])}
    # rows
    if (D_ / "rows_eval.json").exists():
        r = pd.DataFrame(json.loads((D_ / "rows_eval.json").read_text()))
        h = r[(r["size"] != "train") & (r.R >= 16)]
        if len(h):
            e0 = ((h.R0 / h.meas - 1).abs().mean()) * 100
            e2 = ((h.R3 / h.meas - 1).abs().mean()) * 100
            out["rows_kpi"] = f"{e0:.0f}% → {e2:.0f}%"
            out["rows_kpi_sub"] = f"MAPE today → shape-aware η(R), {h.name.nunique()} stacks, LOO"
    # acceptance
    k = S[(S.sc == "k3") & ~S.tag.str.startswith("rt") & (S.tag != "hw_rand_opbest_fix")]
    e = (2.572 / k.tpc - 1).abs() * 100
    out["acc_kpi"] = f"±{e.mean():.0f}%"
    out["acc_kpi_sub"] = f"p=0.71 prior vs {len(k)} real runs; T=1 → −30 %"
    # fused what-if
    D = om.Design(**RR.OPBEST)
    sh = RR.shapes(D)
    fp = json.loads((ROOT / "data/hwopt/fused_pass.json").read_text())
    bestf, nowait = {}, {}
    for kk, v in fp.items():
        R = int(kk.split("|")[0])
        if kk.endswith("n"):
            nowait[R] = v["us"]
        else:
            bestf[R] = min(bestf.get(R, 1e18), v["us"])

    def old(R):
        t = 0.0
        for st in [sh[i:i + 2] for i in range(0, len(sh) - 1, 2)] + [[sh[-1]]]:
            tb = sum(N * K_ for N, K_ in st) / (0.905 * 930e9)
            tt = sum(2 * R * N * K_ for N, K_ in st) / (0.45 * 141e12)
            t += max(tb, tt, 7.25e-6) + 0.5 * min(tb, tt)
        return t * 1e6
    h = (bestf[1] - nowait[1]) / len(sh)
    out["fused"] = [dict(R=R, old=100 * (old(R) / bestf[R] - 1), new=100 * ((nowait[R] + h * len(sh)) / bestf[R] - 1)) for R in sorted(bestf)]
    out["fused_hop_us"] = h
    # search picks re-scored
    picks = json.loads((ROOT / "data/hwopt/opmodel/picks_current.json").read_text())
    si = [dict(label="Qwen3.5-4B\nMTP-3", cur=om.cycle(om.Design(k=3), "current")["tok_s"], v2=om.cycle(om.Design(k=3), "v2")["tok_s"])]
    for s, r in picks.items():
        Dd = om.Design(**{f: (bool(r[f]) if f == "tied" else int(r[f])) for f in om.Design.__dataclass_fields__})
        si.append(dict(label=f"pick ≥{s}\nR={Dd.rows_spec * Dd.P * Dd.K}", cur=om.cycle(Dd, "current")["tok_s"], v2=om.cycle(Dd, "v2")["tok_s"]))
    out["search"] = si
    pv2 = json.loads((ROOT / "data/hwopt/opmodel/picks_v2.json").read_text()) if (ROOT / "data/hwopt/opmodel/picks_v2.json").exists() else {}
    out["search_q"] = [dict(speed=s_, q_cur=float(r["q"]), q_v2=float(pv2[s_]["q"]) if s_ in pv2 else None,
                            real=float(om.cycle(om.Design(**{f: (bool(r[f]) if f == "tied" else int(r[f])) for f in om.Design.__dataclass_fields__}), "v2")["tok_s"]))
                       for s_, r in picks.items()]
    out["search_note"] = "R > 8: measured η(R) table · GDN at > 8 rows extrapolated"
    out["best"] = best
    (D_ / "extras.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
