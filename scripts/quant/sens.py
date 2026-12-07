"""Per-group int4 sensitivity: KL(fp16 || model with ONLY that weight group at int4 (GPTQ), rest fp16) on held-out
val sequences, and per-group decode latency saving int8 -> int4 from the measured per-op timings
(data/measurements/fast_ops, d=4k, no MTP). Output feeds scripts/quant/alloc.py (knapsack).

    .venv/bin/python scripts/quant/sens.py --qckpt models/oops/qwen35_4b_gptq/qweights.pt --out data/quant/sens.json

Groups per layer: in (GDN [qkv|z|b|a] / attn [q|k|v]), out, ffn (gate+up: one fused GEMV), down.
Inputs of every layer for the fp16 model are cached, so each group only re-runs layers >= its own.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
OPS = {"in": "in_proj", "out": "out_proj", "ffn": "gate_up", "down": "down"}


def latency_savings():
    """{(layer, group): us saved going int8 -> int4} from the per-op isolation timings."""
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/measurements/fast_ops/*.parquet"))])
    df = df[(df.depth == 4096) & (~df.mtp)]
    t = df.groupby(["precision", "op"]).t_us.median()
    out = {}
    for op in t["int8"].index:
        if not op.startswith("L"):
            continue
        li, cls = op[1:].split(".", 1)
        for g, c in OPS.items():
            if c == cls and op in t["int4"].index:
                out[f"layers.{li}.{g}"] = float(t["int8"][op] - t["int4"][op])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qckpt", type=Path, required=True)
    ap.add_argument("--nseq", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch

    from oops.kernels.quant import dequantize
    from oops.model.layers import GatedDeltaNet
    from oops.model.model import ModelConfig, OopsModel
    from oops.model.qckpt import load_qckpt
    from oops.model.state import ModelState
    from scripts.quant.ptq_eval import REF, VAL, kl_stats

    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    cfg = ModelConfig.from_hf(json.loads((MODEL / "config.json").read_text()), None, dtype=torch.float16)
    model = OopsModel.from_pretrained(MODEL, device="cuda", cfg=cfg, load_mtp=False)
    dev = model.device
    d = torch.load(VAL)
    ids = d["ids"][:a.nseq].long()
    is_code = d["is_code"][:a.nseq].long()
    R = torch.load(REF)
    href = R["h"][:a.nseq]
    qck = load_qckpt(a.qckpt, dev)
    NS, T = ids.shape
    mb = 4

    def run_from(li, X):
        hs = []
        for i in range(0, NS, mb):
            x = X[i:i + mb].to(dev)
            for blk in model.layers[li:]:
                st = blk.new_state(x.shape[0], T, torch.float16, dev)
                ms = ModelState([st], torch.zeros(x.shape[0], dtype=torch.long, device=dev), T)
                x = blk(x, st, model._ctx(ms, None, T))
                del st
            hs.append(model.norm(x).cpu())
        return torch.cat(hs)

    # cache fp16 inputs of every layer (CPU)
    Xs = []
    with torch.inference_mode():
        x_all = model.embed[ids.to(dev)].cpu()
        for li, blk in enumerate(model.layers):
            Xs.append(x_all)
            nxt = []
            for i in range(0, NS, mb):
                x = x_all[i:i + mb].to(dev)
                st = blk.new_state(x.shape[0], T, torch.float16, dev)
                ms = ModelState([st], torch.zeros(x.shape[0], dtype=torch.long, device=dev), T)
                nxt.append(blk(x, st, model._ctx(ms, None, T)).cpu())
            x_all = torch.cat(nxt)
    w_head = model.lm_head.data.half()
    res = {}
    with torch.inference_mode():
        base = kl_stats(href, w_head, run_from(0, Xs[0]), w_head, ids, is_code)
        print("fp16 self-check KL", base["all"]["kl"], flush=True)
        for li, blk in enumerate(model.layers):
            m, f = blk.mixer, blk.ffn
            if isinstance(m, GatedDeltaNet):
                g_in, g_out = [m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a], [m.out_proj]
            else:
                g_in, g_out = [m.q_proj, m.k_proj, m.v_proj], [m.o_proj]
            for g, params, keys in (("in", g_in, ["in"]), ("out", g_out, ["out"]), ("ffn", [f.gate, f.up], ["gate", "up"]),
                                    ("down", [f.down], ["down"])):
                saved = [p.data.clone() for p in params]
                if g == "ffn":
                    f.gate.data.copy_(dequantize(qck[f"layers.{li}.gate"]).half())
                    f.up.data.copy_(dequantize(qck[f"layers.{li}.up"]).half())
                else:
                    W = dequantize(qck[f"layers.{li}.{g}"]).half()
                    o = 0
                    for p in params:
                        p.data.copy_(W[o:o + p.shape[0]])
                        o += p.shape[0]
                    del W
                r = kl_stats(href, w_head, run_from(li, Xs[li]), w_head, ids, is_code)
                for p, s in zip(params, saved):
                    p.data.copy_(s)
                key = f"layers.{li}.{g}"
                res[key] = dict(kl=r["all"]["kl"], kl_fineweb=r["fineweb"]["kl"], kl_code=r["code"]["kl"],
                                dnll=r["all"]["nll_q"] - r["all"]["nll_ref"])
                print(f"{key:16s} KL {r['all']['kl']:.5f} (fw {r['fineweb']['kl']:.5f} code {r['code']['kl']:.5f}) "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    sav = latency_savings()
    for k in res:
        res[k]["save_us"] = sav.get(k, float("nan"))
    a.out.write_text(json.dumps(dict(nseq=a.nseq, qckpt=str(a.qckpt), groups=res), indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
