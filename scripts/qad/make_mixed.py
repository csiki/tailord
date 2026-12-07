"""Mixed int4/int8 qckpt from the GPTQ head8 checkpoint (CPU only): the most KL-sensitive weight groups per us of
decode-time cost (data/quant/sens.json: KL of that group alone at int4, and its int8->int4 step-time saving) go to
int8 RTN (per-channel symmetric, = gptq.py --int8), the rest stay GPTQ int4.

    .venv/bin/python scripts/qad/make_mixed.py --budget-us 137 --out models/tailord/qwen35_4b_3090ti_sa_maxtps/mixed_b137/qweights.pt
Greedy by (0.5 kl + 0.5 kl_code) / save_us until the summed int8 cost reaches --budget-us (int4 step @4k ~ 3425 us).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SRC = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8/qweights.pt"
HF = ROOT / "models/hf/Qwen3.5-4B-Base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-us", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from safetensors import safe_open

    from oops.kernels.quant import quantize
    from oops.model.qckpt import from_dict, save_qckpt
    from oops.qad.student import ATT_IN, GDN_IN

    G = json.loads((ROOT / "data/quant/sens.json").read_text())["groups"]
    order = sorted(G, key=lambda k: -(0.5 * G[k]["kl"] + 0.5 * G[k]["kl_code"]) / G[k]["save_us"])
    chosen, cost = [], 0.0
    for k in order:
        if cost + G[k]["save_us"] > a.budget_us:
            continue
        chosen.append(k)
        cost += G[k]["save_us"]
    keys = []
    for k in chosen:
        keys += [k.replace(".ffn", ".gate"), k.replace(".ffn", ".up")] if k.endswith(".ffn") else [k]
    cfg = json.loads((HF / "config.json").read_text())["text_config"]
    files = sorted(HF.glob("*.safetensors"))
    idx = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for n in h.keys():
                idx[n] = f

    def get(n):
        with safe_open(idx[n], "pt") as h:
            return h.get_tensor(n)

    pre = next(p for p in ("model.language_model.layers.", "model.layers.") if any(n.startswith(p) for n in idx))
    src = torch.load(SRC, map_location="cpu", weights_only=False)
    W = {k: from_dict(d, "cpu") for k, d in src["weights"].items()}
    for key in keys:
        i, suf = int(key.split(".")[1]), key.split(".")[2]
        gdn = cfg["layer_types"][i] == "linear_attention"
        names = {"in": [f"linear_attn.{n}" for n in GDN_IN] if gdn else [f"self_attn.{n}" for n in ATT_IN],
                 "out": ["linear_attn.out_proj" if gdn else "self_attn.o_proj"], "gate": ["mlp.gate_proj"],
                 "up": ["mlp.up_proj"], "down": ["mlp.down_proj"]}[suf]
        w = torch.cat([get(f"{pre}{i}.{n}.weight").float() for n in names])
        assert tuple(w.shape) == (W[key].N, W[key].K), (key, w.shape)
        W[key] = quantize(w, "int8")
    meta = dict(src["meta"], mixed=dict(int8=keys, groups=chosen, budget_us=a.budget_us, cost_us=cost,
                                         kl_int4_removed=sum(G[k]["kl"] for k in chosen)))
    meta.pop("log", None)
    save_qckpt(a.out, W, meta=meta)
    print(f"{len(chosen)} groups int8 ({len(keys)} keys), cost {cost:.0f} us (~{cost / 3425:.1%} of the int4 @4k step), "
          f"removed int4 KL {meta['mixed']['kl_int4_removed']:.4f} of {sum(v['kl'] for v in G.values()):.4f}: {chosen}")


if __name__ == "__main__":
    main()
