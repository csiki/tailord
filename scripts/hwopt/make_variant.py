"""Create a weight-free architecture variant directory of a base HF checkpoint (see oops/model/variant.py).

    python scripts/hwopt/make_variant.py --base models/hf/Qwen3.5-4B-Base --out models/hwopt/4b_drop17 --drop 17
    python scripts/hwopt/make_variant.py --base ... --out models/hwopt/4b_loop16-19 --loop 16-19          # K=2
    python scripts/hwopt/make_variant.py --base ... --out ... --loop 17 --k 3 --drop 20,21

Layer actions are applied on the parent's indices: first --drop removes layers, then every --loop span is repeated
(K−1 extra copies right after the span). The resulting parent-index list is written to variant.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def spans(s: str) -> list[list[int]]:
    out = []
    for part in filter(None, s.split(",")):
        a, _, b = part.partition("-")
        out.append(list(range(int(a), int(b or a) + 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", default="", help="parent layer indices / spans to remove, e.g. 17,20-21")
    ap.add_argument("--loop", default="", help="parent spans to repeat, e.g. 16-19 (each span is run --k times)")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=0, help="keep only the K most frequent token ids (data/hwopt/vocab_counts.npy)")
    ap.add_argument("--ffn", type=int, default=0, help="keep the W most important FFN channels per block (data/hwopt/ffn_importance.npy)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    base, out = Path(a.base).resolve(), Path(a.out)
    cfg = json.loads((base / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n = tc["num_hidden_layers"]
    types = tc.get("layer_types") or ["full_attention" if (i + 1) % tc.get("full_attention_interval", 4) == 0 else
                                       "linear_attention" for i in range(n)]
    drop = {i for sp in spans(a.drop) for i in sp}
    layers = [i for i in range(n) if i not in drop]
    for sp in spans(a.loop):
        sp = [i for i in sp if i not in drop]
        if not sp:
            continue
        pos = layers.index(sp[-1]) + 1
        layers = layers[:pos] + sp * (a.k - 1) + layers[pos:]
    new_types = [types[j] for j in layers]
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    tc2 = dict(tc, num_hidden_layers=len(layers), layer_types=new_types)
    select = {}
    if a.vocab:
        import numpy as np
        cnt = np.load(Path(__file__).resolve().parents[2] / "data/hwopt/vocab_counts.npy")
        keep = np.sort(np.argsort(-cnt, kind="stable")[:a.vocab])
        tc2["vocab_size"] = a.vocab
        select["vocab"] = [int(x) for x in keep]
    if a.ffn:
        import numpy as np
        imp = np.load(Path(__file__).resolve().parents[2] / "data/hwopt/ffn_importance.npy")
        assert imp.shape[0] == n, imp.shape
        tc2["intermediate_size"] = a.ffn
        for i, j in enumerate(layers):  # variant layer i takes parent layer j's channels
            keep = np.sort(np.argsort(-imp[j], kind="stable")[:a.ffn])
            select[str(i)] = dict(ffn=[int(x) for x in keep])
    cfg2 = dict(cfg, text_config=tc2) if "text_config" in cfg else tc2
    (out / "config.json").write_text(json.dumps(cfg2, indent=1))
    (out / "variant.json").write_text(json.dumps(dict(base=os.path.relpath(base, out), layers=layers, select=select,
                                                     actions=dict(drop=sorted(drop), loop=a.loop, k=a.k, vocab=a.vocab, ffn=a.ffn)), indent=1))
    for f in base.iterdir():
        if f.name.endswith((".json", ".txt")) and f.name not in ("config.json", "model.safetensors.index.json") \
                and not f.name.startswith("model.safetensors"):
            dst = out / f.name
            if not dst.exists():
                dst.symlink_to(f)
    print(f"{out}: {len(layers)} layers (parent {n}); drop {sorted(drop)}; loop {a.loop} k={a.k}; vocab {a.vocab or 'full'}; ffn {a.ffn or 'full'}")
    print("layers:", layers)


if __name__ == "__main__":
    main()
