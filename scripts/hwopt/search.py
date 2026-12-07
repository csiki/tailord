"""HWOPT E6: surrogate-guided search over the lego space of Qwen3.5-4B variants.

Candidate = (dropped GDN layers, looped span, vocab K, FFN width). Scoring:
  * decode step: sim_variant (launch-list edit of the 4B capture + fitted simulator; +-0.5% on the pilot variants),
    fitted parameters cached in data/hwopt/sim_fit.pkl
  * quality: a calibrated linear model fitted on the measured (healed) pilot variants:
        gate-like score ratio  ~  1 + a_drop * n_drop + a_loop * n_loop_layers + a_vocab * log(K/V) + a_ffn * (1 - W/F)
                                  + beta * predictor_delta
    (refitted whenever new quick-suite results exist; before any heal results it falls back to the zero-shot ratios)
Outputs the Pareto front (quality vs tok/s) and the next candidates to build: data/hwopt/search/round_<n>.json.

    python scripts/hwopt/search.py --round 1 [--top 8] [--min-speed 1.05]
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/gpuviz"))
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
H = ROOT / "data/hwopt"
GDN = [i for i in range(32) if (i + 1) % 4 != 0]
QCATS = ("knowledge", "lm", "code_ll", "math", "code")


def sim_fit(base_tag="4b_int8", train_tags="4b_int8,4b_int8_d2k,4b_int8_d8k"):
    p = H / "sim_fit.pkl"
    from oops.gpuviz.build import Builder
    import build as GB
    b = Builder(ROOT / "data/gpuviz" / base_tag)
    if p.exists():
        P, cal = pickle.load(open(p, "rb"))
    else:
        t0 = time.time()
        tscs = []
        for tt in train_tags.split(","):
            tscs += GB.build_scenarios(Builder(ROOT / "data/gpuviz" / tt), prefill=False)
        P, cal, _ = GB.train_sim(tscs, b.clock_mhz * 1e-3)
        pickle.dump((P, cal), open(p, "wb"))
        print(f"sim fitted in {time.time() - t0:.0f}s (cached)", flush=True)
    scs = {sc["id"]: sc for sc in GB.build_scenarios(b, prefill=False)}
    return b, P, cal, scs


class Scorer:
    def __init__(self):
        from oops.gpuviz import sim as SIM
        import sim_variant as SV
        self.SIM, self.SV = SIM, SV
        self.b, self.P, self.cal, self.scs = sim_fit()
        self.f = self.b.clock_mhz * 1e-3
        tc = self.b.cfg.get("text_config") or self.b.cfg
        self.V, self.F, self.n = int(tc["vocab_size"]), int(tc["intermediate_size"]), len(self.b.meta["layers"])
        self.base = {sid: self.step(sc["launches"]) for sid, sc in self.scs.items()}
        self.meas = {sid: sc["step_ms_clean"] for sid, sc in self.scs.items()}
        self.tpc = {sid: sc.get("tokens_per_cycle", 1) for sid, sc in self.scs.items()}

    def step(self, launches):
        pr = self.SIM.simulate_cal(launches, self.P, self.f, False, self.cal)
        return (pr[-1]["t1"] - pr[0]["t0"]) / 1e6

    def layers_of(self, drop, loop):
        layers = [i for i in range(self.n) if i not in drop]
        if loop:
            sp = [i for i in range(loop[0], loop[1] + 1) if i not in drop]
            pos = layers.index(sp[-1]) + 1
            layers = layers[:pos] + sp + layers[pos:]
        return layers

    def speed(self, drop, loop, K, W):
        layers = self.layers_of(drop, loop)
        out = {}
        for sid, sc in self.scs.items():
            ls = self.SV.variant_launches(sc["launches"], layers, self.n)
            if K and K < self.V:
                ls = self.SV.scale_vocab(ls, K, self.V)
            if W and W < self.F:
                ls = self.SV.scale_ffn(ls, {i: W / self.F for i in range(len(layers))})
            r = self.step(ls) / self.base[sid]
            out[sid] = dict(ratio=r, est_ms=r * self.meas[sid], est_tok_s=1000 * self.tpc[sid] / (r * self.meas[sid]))
        return out, layers


def pilot_rows():
    """Measured pilot variants: features + quality ratios (healed if available, else zero-shot)."""
    import re
    base = json.loads((H / "evals/4b_base_quick.json").read_text()) if (H / "evals/4b_base_quick.json").exists() else None
    if base is None:
        return []
    bc = {c: base["categories"][c]["score"] for c in QCATS}
    pred = {}
    for ln in (H / "e1_predictor.txt").read_text().splitlines():
        f = ln.split()
        if len(f) >= 7 and f[0] != "variant":
            try:
                pred[f[0]] = float(f[2])
            except ValueError:
                pass
    p0 = pred.get("Qwen/Qwen3.5-4B-Base")
    rows = []
    for d in sorted((ROOT / "models/hwopt").glob("4b_*")):
        v = json.loads((d / "variant.json").read_text())
        act = v.get("actions", {})
        n_drop = len(act.get("drop", []))
        m = re.match(r"(\d+)-(\d+)", act.get("loop") or "")
        n_loop = (int(m.group(2)) - int(m.group(1)) + 1) if m else (1 if act.get("loop") else 0)
        K = act.get("vocab") or 0
        W = act.get("ffn") or 0
        healed = (H / f"evals/{d.name}_h8m.json").exists()
        rp = H / f"evals/{d.name}_{'h8m' if healed else 'zs'}.json"
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        q = {c: (bc[c] / r["categories"][c]["score"]) if c in ("lm", "code_ll") else (r["categories"][c]["score"] / bc[c]) for c in QCATS}
        rows.append(dict(name=d.name, n_drop=n_drop, n_loop=n_loop, logK=np.log((K or 248320) / 248320), ffn=1 - (W or 9216) / 9216,
                         pred_delta=(pred.get(d.name, p0) - p0) if p0 else 0.0, healed=healed, q=q, pooled=float(np.mean(list(q.values())))))
    return rows


def fit_quality(rows):
    """Ridge fit of pooled ratio - 1 on the action features; healed rows only once >= 4 exist (zero-shot rows overstate
    drop/prune damage). Vocab rows need no heal and always count. Returns coef dict and in-sample MAE."""
    healed = [r for r in rows if r["healed"] or r["logK"] != 0]
    use = healed if sum(r["healed"] for r in rows) >= 4 else rows
    if len(use) < 3:
        return None
    X = np.array([[r["n_drop"], r["n_loop"], r["logK"], r["ffn"]] for r in use], float)
    y = np.array([r["pooled"] - 1 for r in use])
    lam = 0.05
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    mae = float(np.abs(X @ w - y).mean())
    return dict(a_drop=w[0], a_loop=w[1], a_vocab=w[2], a_ffn=w[3], beta=0.0, mae=mae, n=len(use),
                healed=sum(r["healed"] for r in use), healed_only=use is healed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--min-speed", type=float, default=1.10, help="min plain tok/s ratio vs parent")
    ap.add_argument("--max-drop", type=int, default=3)
    a = ap.parse_args()
    rows = pilot_rows()
    Q = fit_quality(rows)
    print("pilot rows:", [(r["name"], round(r["pooled"], 3), "healed" if r["healed"] else "zs") for r in rows])
    print("quality model:", Q)
    S = Scorer()
    # candidate space: drop up to max-drop GDN layers from the middle/late half, loop one span of 1-4 layers, vocab, ffn
    drops = [()] + [(i,) for i in GDN if 8 <= i <= 29] + [tuple(c) for c in itertools.combinations([i for i in GDN if 12 <= i <= 29], 2)]
    drops = [d for d in drops if len(d) <= a.max_drop]
    loops = [None] + [(i, i) for i in range(8, 28)] + [(i, i + 3) for i in range(8, 25, 2)]
    vocabs = [0, 98304]
    ffns = [0, 7680]
    cands = []
    t0 = time.time()
    for drop, loop, K, W in itertools.product(drops, loops, vocabs, ffns):
        if loop and any(i in drop for i in range(loop[0], loop[1] + 1)):
            continue
        n_loop = (loop[1] - loop[0] + 1) if loop else 0
        sp, layers = S.speed(set(drop), loop, K, W)
        if sp["decode_plain"]["ratio"] > 1 / a.min_speed:
            continue
        feat = [len(drop), n_loop, np.log((K or 248320) / 248320), 1 - (W or 9216) / 9216]
        q = 1 + (np.dot(feat, [Q["a_drop"], Q["a_loop"], Q["a_vocab"], Q["a_ffn"]]) if Q else 0.0)
        cands.append(dict(drop=list(drop), loop=loop, vocab=K, ffn=W, layers=layers, speed_plain=1 / sp["decode_plain"]["ratio"],
                          speed_k3=1 / sp["decode_k3"]["ratio"] if "decode_k3" in sp else None, est_tok_s=sp["decode_plain"]["est_tok_s"],
                          q_pred=float(q)))
    print(f"{len(cands)} candidates scored in {time.time() - t0:.0f}s")
    # Pareto front on (speed_plain up, q_pred up)
    cands.sort(key=lambda c: (-c["speed_plain"], -c["q_pred"]))
    front, best_q = [], -1
    for c in cands:
        if c["q_pred"] > best_q:
            front.append(c)
            best_q = c["q_pred"]
    out = H / "search"
    out.mkdir(exist_ok=True)
    pick = sorted(front, key=lambda c: -(c["q_pred"] + 0.5 * (c["speed_plain"] - 1)))[:a.top]
    (out / f"round_{a.round}.json").write_text(json.dumps(dict(quality_model=Q, pilot=rows, front=front, pick=pick), indent=1, default=float))
    print(f"\nPareto front ({len(front)}):  speed x parent | q_pred | actions")
    for c in front[:40]:
        print(f"  {c['speed_plain']:.3f} | {c['q_pred']:.3f} | drop {c['drop']} loop {c['loop']} vocab {c['vocab'] or 'full'} ffn {c['ffn'] or 'full'}")
    print(f"\npick (top {a.top} by q + 0.5*speed gain):")
    for c in pick:
        print(f"  {c['speed_plain']:.3f} | {c['q_pred']:.3f} | drop {c['drop']} loop {c['loop']} vocab {c['vocab'] or 'full'} ffn {c['ffn'] or 'full'}")


if __name__ == "__main__":
    main()
