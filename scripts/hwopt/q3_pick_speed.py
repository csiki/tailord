"""Real 3090 Ti speed of the qmodel3 v2 picks (speed-gap retrofits + intact references), as the v3 picks were measured:
random-weight model dirs of the exact architecture (make_random_arch.py; speed does not depend on weight values) timed
by the tuned grouped-cycle harness (group_bench.py, P = K = 1, k drafts), compared with the harness-comparable runtime
model prediction (rt_group_eval.predict) and the search's own tok/s.

    .venv/bin/python scripts/hwopt/q3_pick_speed.py build     # model dirs + data/hwopt/rt/q3_picks_sets.json
    bash scripts/queues/q3_pick_speed.sh                      # measure (3090 Ti)
    .venv/bin/python scripts/hwopt/q3_pick_speed.py eval      # -> data/hwopt/rt/q3_picks_measured.json
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts/hwopt"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
D_ = ROOT / "data/hwopt/rt"
B = dict(depth=0.0, ffn=1.0, dmodel=1.0, gdn=1.0, moe=(0, 0), vocab=248320, loop=(1, 0.0), k=1)
PICKS = [  # name, parent, ops, k, speed target (search v2, 12-07)
    ("q3p_4B_d10_V96_k2", "4B", dict(depth=0.1, vocab=98304), 2, 450),
    ("q3p_4B_d10_g75_V96_k3", "4B", dict(depth=0.1, gdn=0.75, vocab=98304), 3, 500),
    ("q3p_4B_d10_f75_g50_V64_k2", "4B", dict(depth=0.1, ffn=0.75, gdn=0.5, vocab=65536), 2, 600),
    ("q3p_2B_d10_V96_k2", "2B", dict(depth=0.1, vocab=98304), 2, 1000),
    ("q3p_2B_d10_V64_k3", "2B", dict(depth=0.1, vocab=65536), 3, 1100),
    ("q3p_4B_g75_V96_k3", "4B", dict(gdn=0.75, vocab=98304), 3, 450),       # search v2 after the depth-magnitude fix
    ("q3p_4B_f75_V64_k3", "4B", dict(ffn=0.75, vocab=65536), 3, 500),
    ("q3p_2B_g75_V64_k3", "2B", dict(gdn=0.75, vocab=65536), 3, 1000),
    ("q3p_4B_k2", "4B", dict(), 2, 393),
    ("q3p_2B_k1", "2B", dict(), 1, 600),
    ("q3p_2B_k2", "2B", dict(), 2, 800),
]
KEYS = ("d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied")


def build():
    import qmodel3 as Q
    out = []
    for name, par, o, k, s in PICKS:
        Dr, _ = Q.design_of(par, dict(B, **o, k=k))
        des = {kk: (bool(getattr(Dr, kk)) if kk == "tied" else int(getattr(Dr, kk))) for kk in KEYS}
        d = ROOT / "models/hwopt/rtq3" / name
        if not (d / "config.json").exists():
            subprocess.run([sys.executable, str(HERE / "make_random_arch.py"), "--design", json.dumps(des), "--out", str(d)],
                           check=True, stdout=subprocess.DEVNULL)
        out.append(dict(name=name, parent=par, ops=o, set="q3picks", dir="rtq3", ctx=4096, design=des,
                        run=dict(P=1, K=1, k=k), target=s))
        print(name, des, f"k{k}")
    (D_ / "q3_picks_sets.json").write_text(json.dumps(out, indent=1))


def evaluate():
    import dataclasses
    import qmodel3 as Q
    import rt_group_eval as GE
    import rtmodel as rt
    import pandas as pd
    sets = json.loads((D_ / "q3_picks_sets.json").read_text())
    A = pd.read_parquet(ROOT / "data/hwopt/q3/archive_v2.parquet")
    res = {}
    print("| pick | target | search tok/s (p10) | harness pred ms | measured ms | err | measured tok/s | meets target? |")
    print("|---|---|---|---|---|---|---|---|")
    for s in sets:
        f = D_ / "group" / f"rt_q3_{s['name']}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f)]
        k = s["run"]["k"]
        r = min((x for x in rows if x["k"] == k), key=lambda x: x["step_ms"], default=None)
        if r is None:
            continue
        pred = GE.predict(s["design"], s["ctx"], 1, 1, k, r["mode"])
        pm = pred if isinstance(pred, (int, float)) else pred.get("step_ms", pred.get("ms"))
        rt.ACC_MODEL = s["parent"]
        tpc = rt.tokens_per_cycle(k, 1, 0.0)
        mt = tpc / r["step_ms"] * 1e3
        ops = dict(B, **s["ops"], k=k)
        sel = A[(A.parent == s["parent"]) & (A.op_k == k)]
        for kk, col in (("depth", "op_depth"), ("ffn", "op_ffn"), ("dmodel", "op_dmodel"), ("gdn", "op_gdn"), ("vocab", "op_vocab")):
            sel = sel[sel[col] == ops[kk]]
        sel = sel[(sel.op_moe.astype(str) == "(0, 0)") & (sel.op_loop.astype(str) == "(1, 0.0)")]
        st, sp = (float(sel.tok_s.iloc[0]), float(sel.tok_s_p10.iloc[0])) if len(sel) else (float("nan"), float("nan"))
        err = (pm / r["step_ms"] - 1) * 100
        res[s["name"]] = dict(parent=s["parent"], ops=s["ops"], k=k, target=s["target"], meas_ms=r["step_ms"], pred_ms=pm,
                              err_pct=err, tpc=tpc, meas_tok_s=mt, search_tok_s=st, search_p10=sp, gemm=r["gemm"])
        print(f"| {s['name'][4:]} | ≥{s['target']} | {st:.0f} ({sp:.0f}) | {pm:.3f} | {r['step_ms']:.3f} | {err:+.1f}% | {mt:.0f} | "
              f"{'yes' if mt >= s['target'] else 'NO'} |")
    (D_ / "q3_picks_measured.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
