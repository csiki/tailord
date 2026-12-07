"""Timing-only model directory for an op-model design (random weights, Qwen3.5-style config), runnable by the fast runner,
bench_fast and GPU·viz capture. Streams (P), loops (K) and memory layers are not implemented in the runner: the directory
holds the base shape (dense hybrid stack + MTP-1 head).

    python scripts/hwopt/make_random_arch.py --from-archive 393 --out models/hwopt/rand_opbest
    python scripts/hwopt/make_random_arch.py --design '{"d":2944,...}' --out ...
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "models/hf/Qwen3.5-4B-Base"


MOE_BASE = ROOT / "models/hf/Qwen3.6-35B-A3B"


def moe(D, out: Path):
    """Random-weight Qwen3.5-MoE-style dir (FastMoE + oops.model.fast_moe.RandomCheckpoint): E experts of width de, top-k,
    a shared expert of width de; vocab fixed at 248320 (prompt ids are not folded in the MoE runner)."""
    cfg = json.loads((MOE_BASE / "config.json").read_text())
    cfg.pop("vision_config", None)
    t = cfg["text_config"]
    L, k, nv = int(D["L"]), int(D["k_attn"]), int(D["nv"])
    t.update(hidden_size=int(D["d"]), num_hidden_layers=L, full_attention_interval=k,
             layer_types=["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(L)],
             num_attention_heads=int(D["nq"]), num_key_value_heads=int(D["nkv"]), head_dim=int(D["hd"]),
             linear_num_value_heads=nv, linear_num_key_heads=max(1, nv // 2), num_experts=int(D["E"]),
             num_experts_per_tok=int(D["topk"]), moe_intermediate_size=int(D["de"]),
             shared_expert_intermediate_size=int(D["de"]), vocab_size=248320, mtp_num_hidden_layers=1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "variant.json").write_text(json.dumps(dict(random_init=True, moe=True, design=D), indent=1, default=float))
    for f in MOE_BASE.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("vocab.json", "merges.txt", "generation_config.json"):
            dst = out / f.name
            if not dst.exists():
                dst.symlink_to(f)
    print(out, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-archive", type=float, help="best design at >= this tok/s in data/hwopt/opmodel/archive_mega.parquet")
    ap.add_argument("--design")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.from_archive:
        df = pd.read_parquet(ROOT / "data/hwopt/opmodel/archive_mega.parquet")
        D = df[df.tok_s >= a.from_archive].sort_values("q", ascending=False).iloc[0].to_dict()
    else:
        D = json.loads(a.design)
    if int(D.get("E", 0) or 0):
        return moe(D, Path(a.out))
    cfg = json.loads((BASE / "config.json").read_text())
    cfg.pop("vision_config", None)
    t = cfg["text_config"]
    L, k = int(D["L"]), int(D["k_attn"])
    nv = int(D["nv"])
    t.update(hidden_size=int(D["d"]), num_hidden_layers=L, full_attention_interval=k,
             layer_types=["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(L)],
             num_attention_heads=int(D["nq"]), num_key_value_heads=int(D["nkv"]), head_dim=int(D["hd"]),
             linear_num_value_heads=nv, linear_num_key_heads=max(1, nv // 2), intermediate_size=int(D["dff"]),
             vocab_size=int(D["vocab"]), tie_word_embeddings=bool(D["tied"]), mtp_num_hidden_layers=1)
    cfg["tie_word_embeddings"] = bool(D["tied"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "variant.json").write_text(json.dumps(dict(base=os.path.relpath(BASE, out), layers=list(range(L)), select={}, random_init=True,
                                                     design={k_: (v if not hasattr(v, "item") else v.item()) for k_, v in D.items()}), indent=1, default=float))
    for f in BASE.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("vocab.json", "merges.txt"):
            dst = out / f.name
            if not dst.exists():
                dst.symlink_to(f)
    print(out, {k_: D.get(k_) for k_ in ("d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied", "P", "K", "k", "mem", "memM", "q", "tok_s")})


if __name__ == "__main__":
    main()
