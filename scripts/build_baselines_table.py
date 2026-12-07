"""Aggregate data/baselines/raw/*.json -> data/baselines/baselines.parquet (+ prints a markdown table).

Effective bandwidth for decode = (weight bytes read per token + KV bytes read at that depth
+ recurrent-state bytes read+written per token) * tok/s, as a fraction of measured DRAM read BW
(hw/3090ti/constants.yaml dram.read_gbps).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pandas as pd
import yaml
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/baselines/raw"
# shallow clone -> llama-bench reports build_number 1; map commit to the release tag
LLAMA_TAG = {"5220213": "b11970"}
GGUF_BYTES = ROOT / "data/baselines/gguf_bytes.json"
DRAM_GBPS = yaml.safe_load((ROOT / "hw/3090ti/constants.yaml").read_text())["dram"]["read_gbps"]["value"]

# Per-model decode memory model (f16 KV cache in llama.cpp, bf16 in HF: both 2 B/elem).
ARCH = {
    "Qwen3.5-4B-Base": dict(
        hf_dir="Qwen3.5-4B-Base", tied=True, mtp_block=32,
        # 8 full-attn layers x (K+V) x 4 kv heads x 256 x 2 B
        kv_bytes_per_tok=8 * 2 * 4 * 256 * 2,
        # 24 GDN layers x 32 v-heads x 128 x 128 fp32 state, read + written every token
        state_bytes_per_tok=2 * 24 * 32 * 128 * 128 * 4,
    ),
    "MiniCPM4.1-8B": dict(
        hf_dir="MiniCPM4.1-8B", tied=False, mtp_block=None,
        kv_bytes_per_tok=32 * 2 * 2 * 128 * 2,  # 32 layers, 2 kv heads x 128
        state_bytes_per_tok=0,
    ),
}


def gguf_weight_bytes(path: Path, tied: bool, mtp_block):
    r = GGUFReader(path)
    total = read = 0
    for t in r.tensors:
        n = int(t.n_bytes)
        total += n
        if mtp_block is not None and t.name.startswith(f"blk.{mtp_block}."):
            continue  # MTP head: not executed in plain decode
        if t.name == "token_embd.weight" and not tied:
            continue  # untied input embedding: one row per token
        read += n
    return total, read


def hf_weight_bytes(d: Path, tied: bool):
    total = read = 0
    for f in sorted(d.glob("*.safetensors")):
        with open(f, "rb") as fh:
            hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            n = v["data_offsets"][1] - v["data_offsets"][0]
            if "visual" in k or k.startswith("mtp") or ".mtp." in k:
                continue
            total += n
            if "embed_tokens" in k and not tied:
                continue
            read += n
    return total, read


def model_key(name: str) -> str:
    return next(k for k in ARCH if name.startswith(k))


def main():
    rows = []
    for f in sorted(RAW.glob("*.json")):
        rec = json.loads(f.read_text())
        if f.name.startswith("hf."):
            key = model_key(rec["model"])
            a = ARCH[key]
            _, w_read = hf_weight_bytes(ROOT / "models/hf" / a["hf_dir"], a["tied"])
            for x in rec["rows"]:
                base = dict(model=key, runtime=f"hf-transformers {rec['transformers']} ({rec['mode']})",
                            quant="BF16", weight_bytes_read=w_read, contaminated=rec["contaminated"],
                            guard_pre_ok=rec["guard_pre_ok"], guard_post_ok=rec["guard_post_ok"],
                            sm_mhz_med=rec["telemetry"].get("sm_mhz_med"), reps=len(x["tn_s"]))
                rows.append(dict(base, test="tg128", depth=x["depth"], tok_s=x["decode_tps"], tok_s_std=None))
                if x["prefill_tps"]:
                    rows.append(dict(base, test=f"pp{x['depth']}(ttft)", depth=0, tok_s=x["prefill_tps"],
                                     tok_s_std=None))
            continue
        stem = Path(rec["model_file"]).stem
        key = model_key(stem)
        quant = stem[len(key) + 1:]
        a = ARCH[key]
        gpath = ROOT / "models/gguf" / rec["model_file"]
        if gpath.exists():
            _, w_read = gguf_weight_bytes(gpath, a["tied"], a["mtp_block"])
        else:  # intermediate F16 GGUFs are deleted after benchmarking; bytes cached beforehand
            w_read = json.loads(GGUF_BYTES.read_text())[rec["model_file"]]["read_bytes_per_tok"]
        for x in rec["results"]:
            test = f"pp{x['n_prompt']}" if x["n_prompt"] else f"tg{x['n_gen']}"
            rows.append(dict(
                model=key, runtime=f"llama.cpp {LLAMA_TAG.get(x['build_commit'], '?')} ({x['build_commit']})", quant=quant,
                weight_bytes_read=w_read, test=test, depth=x["n_depth"],
                tok_s=float(pd.Series(x["samples_ts"]).median()), tok_s_mean=x["avg_ts"],
                tok_s_std=x["stddev_ts"], reps=len(x["samples_ts"]), contaminated=rec["contaminated"],
                guard_pre_ok=rec["guard_pre_ok"], guard_post_ok=rec["guard_post_ok"],
                sm_mhz_med=rec["telemetry"].get("sm_mhz_med"), flash_attn=x.get("flash_attn"),
                n_ubatch=x.get("n_ubatch"), type_k=x.get("type_k"), n_params=x.get("model_n_params"),
            ))
    df = pd.DataFrame(rows)
    dec = df.test.str.startswith("tg")
    kv = df.model.map(lambda m: ARCH[m]["kv_bytes_per_tok"])
    st = df.model.map(lambda m: ARCH[m]["state_bytes_per_tok"])
    # tg128 at depth d: mean KV length over the 128 generated tokens is d + 64
    df["kv_bytes_read"] = (kv * (df.depth + 64)).where(dec)
    df["state_bytes_rw"] = st.where(dec)
    df["bytes_per_tok"] = df.weight_bytes_read + df.kv_bytes_read.fillna(0) + df.state_bytes_rw.fillna(0)
    df["eff_bw_gbps"] = (df.bytes_per_tok * df.tok_s / 1e9).where(dec)
    df["frac_dram_read"] = df.eff_bw_gbps / DRAM_GBPS
    df["dram_read_gbps_ref"] = DRAM_GBPS
    out = ROOT / "data/baselines/baselines.parquet"
    df.to_parquet(out, index=False)
    print(out, len(df), "rows")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(df[["model", "runtime", "quant", "test", "depth", "tok_s", "tok_s_std", "bytes_per_tok",
                  "eff_bw_gbps", "frac_dram_read", "contaminated"]])


if __name__ == "__main__":
    main()
