"""Design of experiments for the retrofit healing runs (plan/QUALITY_V3.md §5) + compute / cost model.

Every run: parent + retrofit ops, healed 200M tokens with checkpoints at 12.5/25/50/100/200M (one run = one healing
curve; its 50M point is free). Waves are ordered so each one can change the next:
  W1 (0.8B, 20 runs): every op family x levels, dense control, 3 data-order replicas (pipeline noise floor), vocab
  W2 (2B, 20 runs):   same ops -> size dependence; 4 combos -> additivity of damage / healing
  W3 (4B, 9 runs):    third size point on 5 ops + control, 3 frontier picks of the qmodel3 search (validation)
What each run feeds (qmodel3 parameters): D0 (zero-shot damage, also from step-0 eval), tau / alpha (healing curve),
size scaling (0.8B / 2B / 4B), loop / MoE gain vs the dense control (paired, same data), interaction coefficients,
eval + pipeline noise (replicas), rank stability Kendall tau(50M -> 200M) -> cheaper later rounds if >= 0.9.

Compute model: FLOPs/token = 8 N_student_active (fwd + bwd + activation-recompute) + 2 N_teacher (fwd);
throughput = measured on the 3090 Ti / A6000 (q3/throughput.json) or peak x MFU for cloud GPUs.
Eval: quick suite at 0 / 12.5 / 50 / 200M (measured minutes per parent on the A6000, scaled by GPU speed).
MTP head (acceptance): +20M tokens with the body frozen (~0.4 x the per-token cost of the run).

    .venv/bin/python scripts/hwopt/q3_doe.py      -> data/hwopt/q3/doe.json, cost table on stdout
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q3 = ROOT / "data/hwopt/q3"
PAR = {"0.8B": "models/hf/Qwen3.5-0.8B-Base", "2B": "models/hf/Qwen3.5-2B-Base", "4B": "models/hf/Qwen3.5-4B-Base"}
NPAR = {"0.8B": 0.752e9, "2B": 1.88e9, "4B": 4.21e9}            # parameters incl. embeddings (HF count)
NEMB = {"0.8B": 0.254e9, "2B": 0.509e9, "4B": 0.636e9}           # tied embedding: no matmul FLOPs on input side
EVAL_MIN_A6000 = {"0.8B": 9.0, "2B": 14.0, "4B": 24.0}             # quick suite (4B measured 22-24 min; others scaled)
TOKENS = 200e6

SINGLE = [
    ("drop10", [dict(op="depth_drop", frac=0.10)]),
    ("drop25", [dict(op="depth_drop", frac=0.25)]),
    ("drop40", [dict(op="depth_drop", frac=0.40)]),
    ("ffn75", [dict(op="ffn_prune", keep=0.75)]),
    ("ffn50", [dict(op="ffn_prune", keep=0.50)]),
    ("dm875", [dict(op="dmodel_prune", keep=0.875)]),
    ("dm75", [dict(op="dmodel_prune", keep=0.75)]),
    ("gdn50", [dict(op="gdn_heads", keep=0.5)]),
    ("gdn75", [dict(op="gdn_heads", keep=0.75)]),
    ("moe8k2", [dict(op="moe_fy", E=8, k=2)]),
    ("moe8k4", [dict(op="moe_fy", E=8, k=4)]),          # different active fraction than moe8k2 (magnitude slope)
    ("loopK2s33", [dict(op="loop", K=2, frac=1 / 3)]),
    ("loopK3s33", [dict(op="loop", K=3, frac=1 / 3)]),
    ("loopK2s50", [dict(op="loop", K=2, frac=1 / 2)]),
    ("loopK2s33ungated", [dict(op="loop", K=2, frac=1 / 3, gated=False)]),
]
COMBOS = [
    ("drop10+ffn75", [dict(op="depth_drop", frac=0.10), dict(op="ffn_prune", keep=0.75)]),
    ("dm875+gdn50", [dict(op="dmodel_prune", keep=0.875), dict(op="gdn_heads", keep=0.5)]),
    ("drop10+moe8k2", [dict(op="depth_drop", frac=0.10), dict(op="moe_fy", E=8, k=2)]),
    ("drop25+loopK2s33", [dict(op="depth_drop", frac=0.25), dict(op="loop", K=2, frac=1 / 3)]),
]
COMBOS_08 = [                                              # wave 4 (local, 0.8B): additivity in the v2 pick region
    ("drop10+gdn50", [dict(op="depth_drop", frac=0.10), dict(op="gdn_heads", keep=0.5)]),
    ("drop10+gdn75", [dict(op="depth_drop", frac=0.10), dict(op="gdn_heads", keep=0.75)]),
    ("drop10+ffn75", [dict(op="depth_drop", frac=0.10), dict(op="ffn_prune", keep=0.75)]),
    ("gdn75+ffn75", [dict(op="gdn_heads", keep=0.75), dict(op="ffn_prune", keep=0.75)]),
    ("drop10+ffn75+dm875+gdn50", [dict(op="depth_drop", frac=0.10), dict(op="ffn_prune", keep=0.75),
                                  dict(op="dmodel_prune", keep=0.875), dict(op="gdn_heads", keep=0.5)]),
]
W3_OPS = ["drop25", "ffn75", "dm875", "moe8k2", "loopK2s33"]


def flops_mult(ops):
    """Per-token compute of the student relative to its parent (loops add layers; prunes remove; MoE trains dense)."""
    m = 1.0
    for o in ops:
        if o["op"] == "loop":
            m *= 1 + (o["K"] - 1) * o["frac"]
        elif o["op"] == "depth_drop":
            m *= 1 - o["frac"]
        elif o["op"] == "ffn_prune":
            m *= 1 - 0.6 * (1 - o["keep"])                  # FFN ~ 60 % of non-embedding FLOPs
        elif o["op"] == "dmodel_prune":
            m *= o["keep"]
        elif o["op"] == "gdn_heads":
            m *= 1 - 0.15 * (1 - o["keep"])
    return m


def picks_runs():
    """W3 validation: the qmodel3 robust picks at T = 200M (z = 1) whose parent is <= 4B."""
    out = []
    f = Q3 / "picks.json"
    if not f.exists():
        return out
    P = json.loads(f.read_text())
    seen = set()
    for key, s in (("T2e+08", 600), ("T1e+09", 800), ("T1e+09", 600), ("T1e+10", 800)):
        r = P.get(f"{key}|z1|{s}")
        if not r or r["parent"] not in ("2B", "4B"):
            continue
        sig = (r["parent"], r["op_depth"], r["op_ffn"], r["op_dmodel"], r["op_gdn"], r["op_moe"], r["op_loop"])
        if sig in seen or sig[1:] == (0.0, 1.0, 1.0, 1.0, "(0, 0)", "(1, 0.0)"):
            continue
        seen.add(sig)
        ops = []
        if r["op_depth"]:
            ops.append(dict(op="depth_drop", frac=r["op_depth"]))
        if r["op_ffn"] < 1:
            ops.append(dict(op="ffn_prune", keep=r["op_ffn"]))
        if r["op_dmodel"] < 1:
            ops.append(dict(op="dmodel_prune", keep=r["op_dmodel"]))
        if r["op_gdn"] < 1:
            ops.append(dict(op="gdn_heads", keep=r["op_gdn"]))
        if r["op_vocab"] < 248320:
            ops.append(dict(op="vocab_trim", V=int(r["op_vocab"])))
        E, k = eval(r["op_moe"])
        if E:
            ops.append(dict(op="moe_fy", E=E, k=k))
        K, fr = eval(r["op_loop"])
        if K > 1:
            ops.append(dict(op="loop", K=K, frac=fr))
        out.append((f"pick{s}_{key}", r["parent"], ops))
    return out


def runs():
    R = []

    def add(wave, parent, name, ops, purpose, **kw):
        R.append(dict(wave=wave, run=f"{parent.replace('.', '')}_{name}", parent=PAR[parent], size=parent, ops=ops,
                      tokens=TOKENS, purpose=purpose, **kw))
    add(1, "0.8B", "ctrl", [], "dense control (continued KD on the same data)")
    for n, ops in SINGLE:
        add(1, "0.8B", n, ops, "single op: damage + healing curve")
    add(1, "0.8B", "vocab98k", [dict(op="vocab_trim", V=98304)], "single op: vocab")
    SD = dict(SINGLE)
    for n, ops, seed in (("ctrl", [], 7), ("drop25", SD["drop25"], 7), ("moe8k2", SD["moe8k2"], 7)):
        add(1, "0.8B", f"{n}_seed{seed}", ops, "replica: data-order noise floor", data_seed=seed)
    for n, ops in COMBOS_08:
        add(4, "0.8B", n, ops, "combo at 0.8B: additivity in the pick region (local)")
    add(5, "0.8B", "drop17", [dict(op="depth_drop", frac=1 / 6)],
        "depth 4/24 = the 2B 20-layer pick's ratio; fills 0.083..0.25 (local, 12-07)")
    add(5, "0.8B", "vocab64k", [dict(op="vocab_trim", V=65536)], "V64k used by 3 v2 picks; replaces the pilot prior (local)")
    # wave 6 (cloud, one H200, 12-08): size transfer of the search-v2 picks; listed in run priority order
    W6 = [("4B", "ctrl", []), ("4B", "gdn75", [dict(op="gdn_heads", keep=0.75)]),
          ("2B", "ctrl", []), ("2B", "dm875", [dict(op="dmodel_prune", keep=0.875)]),
          ("4B", "gdn50", [dict(op="gdn_heads", keep=0.5)]), ("2B", "gdn75", [dict(op="gdn_heads", keep=0.75)]),
          ("4B", "ffn75", [dict(op="ffn_prune", keep=0.75)])]
    for par, n, ops in W6:
        add(6, par, f"w6_{n}" if n != "ctrl" else "ctrl", ops, "size transfer of a v2 pick (H200)")
    add(2, "2B", "ctrl", [], "dense control")
    for n, ops in SINGLE:
        add(2, "2B", n, ops, "single op at 2B: size dependence")
    for n, ops in COMBOS:
        add(2, "2B", n, ops, "combo: additivity of damage / healing")
    add(3, "4B", "ctrl", [], "dense control")
    for n, ops in SINGLE:
        if n in W3_OPS:
            add(3, "4B", n, ops, "single op at 4B: third size point")
    for n, parent, ops in picks_runs():
        add(3, parent, n, ops, "qmodel3 robust pick (T = 200M): validation")
    return R


def main():
    tp = json.loads((Q3 / "throughput.json").read_text()) if (Q3 / "throughput.json").exists() else {}
    R = runs()
    for r in R:
        n = NPAR[r["size"]] - NEMB[r["size"]] * 0.5
        r["flop_per_tok"] = 8 * n * flops_mult(r["ops"]) + 2 * n
        r["pflop"] = r["flop_per_tok"] * r["tokens"] / 1e15
    Q3.mkdir(parents=True, exist_ok=True)
    (Q3 / "doe.json").write_text(json.dumps(R, indent=1))
    by = {}
    for r in R:
        k = (r["wave"], r["size"])
        by.setdefault(k, [0, 0.0])
        by[k][0] += 1
        by[k][1] += r["pflop"]
    print(f"{len(R)} runs, {sum(r['pflop'] for r in R):.0f} PFLOP total (train only)")
    for k, (n, pf) in sorted(by.items()):
        print(f"  wave {k[0]} {k[1]:>4s}: {n:2d} runs, {pf:7.0f} PFLOP")
    if tp:
        print("throughput inputs:", tp)


if __name__ == "__main__":
    sys.exit(main())
