"""Prior vs healing-model-v2 picks (qmodel3 Q3_TAG=_prior vs _v2): for every (budget T, speed) at z = 1, both picks, and
the prior pick re-scored under v2 (how much the prior pick would actually deliver)."""
import json
from pathlib import Path

import pandas as pd

Q3 = Path(__file__).resolve().parents[2] / "data/hwopt/q3"
OPC = ["parent", "op_depth", "op_ffn", "op_dmodel", "op_gdn", "op_vocab", "op_loop", "op_moe", "op_k"]


def desc(r):
    s = [r["parent"]]
    for k, d, f in (("op_depth", 0.0, "drop{:g}"), ("op_ffn", 1.0, "ffn{:g}"), ("op_dmodel", 1.0, "dm{:g}"), ("op_gdn", 1.0, "gdn{:g}"),
                    ("op_vocab", 248320, "V{:g}")):
        if float(r[k]) != d:
            s.append(f.format(float(r[k])))
    for k, d in (("op_loop", "(1, 0.0)"), ("op_moe", "(0, 0)")):
        if str(r[k]) != d:
            s.append(k[3:] + str(r[k]).replace(" ", ""))
    s.append(f"k{int(r['op_k'])}")
    return " ".join(s)


def main():
    P = json.loads((Q3 / "picks_prior.json").read_text())
    N = json.loads((Q3 / "picks_v2.json").read_text())
    A = pd.read_parquet(Q3 / "archive_v2.parquet")
    key = A[OPC].astype(str).agg("|".join, axis=1)
    idx = dict(zip(key, A.index))
    print("| budget | speed ≥ | prior pick (prior q → **v2 q**) | v2 pick (q ± sd, tok/s p10) |\n|---|---|---|---|")
    for T in ("2e+08", "1e+09", "1e+10"):
        for s in (194, 393, 600, 800):
            p, n = P.get(f"T{T}|z1|{s}"), N.get(f"T{T}|z1|{s}")
            if not p or not n:
                continue
            k = "|".join(str(p[c]) for c in OPC)
            pv = A.loc[idx[k]] if k in idx else None
            qv = f"{pv[f'q_{T}']:.1f}" if pv is not None else "n/a"
            print(f"| {float(T):.0e} | {s} | {desc(p)} ({p[f'q_{T}']:.1f} → **{qv}**) | {desc(n)} ({n[f'q_{T}']:.1f} ± {n[f'qsd_{T}']:.1f}, "
                  f"{n['tok_s_p10']:.0f}) |")


if __name__ == "__main__":
    main()
