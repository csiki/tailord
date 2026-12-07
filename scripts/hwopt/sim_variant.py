"""Predict the 3090 Ti decode time of an architecture variant BEFORE it is captured (HWOPT pilot).

The 4B capture's decode launch lists carry a `layer` per kernel launch; a variant's list is the parent's with the
launches of dropped layers removed and those of repeated (looped) layers duplicated, in the variant's layer order.
The simulator parameters and kernel classes are fitted on the parent captures (all context lengths), so the
prediction is also made for the parent itself: the ratio variant/parent × the parent's measured step cancels the
simulator's own bias (reported both ways).

    python scripts/hwopt/sim_variant.py models/hwopt/4b_drop17 models/hwopt/4b_loop17 ... [--base-tag 4b_int8]
    -> data/hwopt/sim_pred/<variant>.json and a summary table on stdout
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/gpuviz"))


def variant_launches(launches, layers, n_parent):
    """launches with layer in [0, n_parent) belong to decoder layers; layer < 0 (embed) and >= n_parent (lm_head,
    sampling) are kept as they are."""
    pre, per, post = [], {}, []
    seen_layer = False
    last_layer_i = max(i for i, L in enumerate(launches) if 0 <= L.get("layer", -1) < n_parent)
    for i, L in enumerate(launches):
        ly = L.get("layer", -1)
        if 0 <= ly < n_parent:
            per.setdefault(ly, []).append(L)
            seen_layer = True
        elif not seen_layer:
            pre.append(L)
        elif i > last_layer_i:
            post.append(L)
        else:  # a layer-less launch between layers (norm glue): attach to the previous layer
            per[max(per)].append(L)
    out = list(pre)
    for new_i, j in enumerate(layers):
        for L in per[j]:
            c = dict(L)
            c["layer"] = new_i
            c["op"] = L["op"].replace(f"L{j}.", f"L{new_i}.", 1) if isinstance(L.get("op"), str) else L.get("op")
            out.append(c)
    out += post
    for k, L in enumerate(out):
        L["i"] = k
    return out


def scale_vocab(launches, K, V, draft_V=98304):
    """Vocab trim to K rows: the lm_head GEMV and the sampling kernels shrink by K/V (grid, CTAs, bytes); the MTP
    draft heads already use the draft_V prefix and shrink only if K < draft_V."""
    out = []
    for L in launches:
        og = L.get("op_generic", "")
        r = None
        if og in ("lm_head", "sample"):
            r = K / V
        elif og.startswith("mtp") and og.endswith((".lm_head", ".sample")):
            r = min(1.0, K / draft_V)
        if r is None or r == 1.0:
            out.append(L)
            continue
        c = dict(L)
        c["bytes"] = (L.get("bytes") or 0.0) * r
        c["ncta"] = max(1, int(round(L["ncta"] * r)))
        g = list(L["grid"])
        gi = max(range(len(g)), key=lambda i: g[i])
        g[gi] = max(1, int(round(g[gi] * r)))
        c["grid"] = g
        c["waves"] = L["waves"] * r
        out.append(c)
    return out


def scale_ffn(launches, ratio_by_layer: dict):
    """FFN width prune: gate_up / down GEMVs of layer i shrink by ratio (bytes, CTAs, grid, waves)."""
    out = []
    for L in launches:
        r = ratio_by_layer.get(L.get("layer", -1))
        if r is None or r == 1.0 or L.get("op_generic") not in ("L*.gate_up", "L*.down"):
            out.append(L)
            continue
        c = dict(L)
        c["bytes"] = (L.get("bytes") or 0.0) * r
        c["ncta"] = max(1, int(round(L["ncta"] * r)))
        g = list(L["grid"])
        gi = max(range(len(g)), key=lambda i: g[i])
        g[gi] = max(1, int(round(g[gi] * r)))
        c["grid"], c["waves"] = g, L["waves"] * r
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--base-tag", default="4b_int8")
    ap.add_argument("--train-tags", default="4b_int8,4b_int8_d2k,4b_int8_d8k")
    ap.add_argument("--out", default="data/hwopt/sim_pred")
    a = ap.parse_args()
    from oops.gpuviz import sim as SIM
    from oops.gpuviz.build import Builder
    import build as GB  # scripts/gpuviz/build.py: build_scenarios, train_sim

    t0 = time.time()
    b = Builder(ROOT / "data/gpuviz" / a.base_tag)
    f = b.clock_mhz * 1e-3
    tscs = []
    for tt in a.train_tags.split(","):
        tscs += GB.build_scenarios(Builder(ROOT / "data/gpuviz" / tt), prefill=False)
    P, cal, _ = GB.train_sim(tscs, f)
    print(f"sim fitted on {a.train_tags} in {time.time() - t0:.0f}s; clock {b.clock_mhz} MHz", flush=True)
    scs = {sc["id"]: sc for sc in GB.build_scenarios(b, prefill=False)}
    n_parent = len(b.meta["layers"])
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)

    def step_ms(launches):
        pr = SIM.simulate_cal(launches, P, f, False, cal)
        return (pr[-1]["t1"] - pr[0]["t0"]) / 1e6

    base = {}
    for sid, sc in scs.items():
        base[sid] = dict(pred_ms=step_ms(sc["launches"]), meas_ms=sc["step_ms_clean"], tpc=sc.get("tokens_per_cycle", 1))
    rows = []
    for v in [None] + a.variants:
        if v is None:
            layers, name = list(range(n_parent)), "parent"
        else:
            vj = json.loads((Path(v) / "variant.json").read_text())
            layers, name = vj["layers"], Path(v).name
            keep = vj.get("select", {}).get("vocab")
        rec = dict(variant=name, n_layers=len(layers), layers=layers, base_tag=a.base_tag, train_tags=a.train_tags,
                   vocab=len(keep) if v is not None and keep else None)
        for sid, sc in scs.items():
            ls = variant_launches(sc["launches"], layers, n_parent)
            if v is not None and keep:
                V = int((b.cfg.get("text_config") or b.cfg)["vocab_size"])
                ls = scale_vocab(ls, len(keep), V)
            if v is not None:
                F = int((b.cfg.get("text_config") or b.cfg)["intermediate_size"])
                rat = {int(k): len(d["ffn"]) / F for k, d in vj.get("select", {}).items() if isinstance(d, dict) and "ffn" in d}
                if rat:
                    ls = scale_ffn(ls, rat)
            pm = step_ms(ls)
            bb = base[sid]
            rel = pm / bb["pred_ms"]
            est = rel * bb["meas_ms"]
            tpc = bb["tpc"]
            rec[sid] = dict(pred_ms=pm, ratio_vs_parent=rel, est_ms=est, parent_meas_ms=bb["meas_ms"],
                            parent_pred_ms=bb["pred_ms"], tokens_per_cycle=tpc, est_tok_s=1000 * tpc / est)
        rows.append(rec)
        if v is not None:
            (out_dir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"\n{'variant':18s} {'layers':>6s} | {'plain est ms':>12s} {'tok/s':>7s} {'x parent':>8s} | "
          f"{'k3 est ms':>9s} {'tok/s':>7s} {'x parent':>8s}")
    for r in rows:
        p, k = r["decode_plain"], r.get("decode_k3")
        print(f"{r['variant']:18s} {r['n_layers']:6d} | {p['est_ms']:12.3f} {p['est_tok_s']:7.1f} {p['ratio_vs_parent']:8.3f} | "
              + (f"{k['est_ms']:9.3f} {k['est_tok_s']:7.1f} {k['ratio_vs_parent']:8.3f}" if k else ""))
    print(f"(parent measured: plain {base['decode_plain']['meas_ms']:.3f} ms, sim {base['decode_plain']['pred_ms']:.3f} ms"
          + (f"; k3 {base['decode_k3']['meas_ms']:.3f} / {base['decode_k3']['pred_ms']:.3f} ms" if "decode_k3" in base else "") + ")")


if __name__ == "__main__":
    main()
