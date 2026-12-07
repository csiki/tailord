"""Gap 4 (2026-11-21): per-token routed experts of a real MoE checkpoint (Qwen3.6-35B-A3B) during plain greedy decode,
then the expert union of w-row windows by row source:
  drafts / verify rows  w consecutive tokens of one context
  streams               w tokens taken from w different contexts at the same step
rho = (union - k) / (E(1 - (1 - k/E)^w) - k): 1 = independent routing, 0 = identical experts. Per layer and pooled.
Acceptance-only GPU use (A6000 shared is fine).  -> data/hwopt/rt/moe_routing.npz, moe_rho.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
D35 = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"


def log(a):
    import torch
    from transformers import AutoTokenizer
    from bench_spec import stream_ids
    from oops.model.fast_moe import load_fast
    tok = AutoTokenizer.from_pretrained(a.model)
    srcs = a.sources.split(",")
    per = -(-a.contexts // len(srcs))
    streams = {s: stream_ids(tok, a.depth * per + 16, s) for s in srcs}
    fm = load_fast(Path(a.model), precision="int4", moe_fmt="int4", qckpt=a.qckpt, max_len=a.depth + a.n_new + 64,
                   prefill_chunk=2048, moe_path="graph")
    fm.build(graphs=False)
    prog = fm.program_spec(0, 0)
    E, k = fm.layers[0].E, fm.layers[0].k
    ids = np.zeros((a.contexts, a.n_new, len(fm.layers), k), np.int16)
    with torch.no_grad():
        for c in range(a.contexts):
            s = srcs[c % len(srcs)]
            j = c // len(srcs)
            fm.prefill(streams[s][j * a.depth:(j + 1) * a.depth], mtp=True)
            for t in range(a.n_new):
                for op in prog:
                    op.fn()
                    if op.name.endswith(".router"):
                        li = int(op.name[1:].split(".")[0])
                        ids[c, t, li] = torch.topk(fm.r_logits[0, :E].float(), k).indices.cpu().numpy()
            print(f"ctx {c} ({s}) done", flush=True)
    np.savez_compressed(ROOT / "data/hwopt/rt/moe_routing.npz", ids=ids, E=E, k=k, sources=np.array([srcs[c % len(srcs)] for c in range(a.contexts)]))


def analyse():
    z = np.load(ROOT / "data/hwopt/rt/moe_routing.npz")
    ids, E, k = z["ids"], int(z["E"]), int(z["k"])
    C, Tn, L, _ = ids.shape
    out = {}
    for w in (2, 3, 4, 6, 8):
        ind = E * (1 - (1 - k / E) ** w)
        dr, st = [], []
        for li in range(L):
            u_d = [len(np.unique(ids[c, t:t + w, li])) for c in range(C) for t in range(0, Tn - w, w)]
            rng = np.random.default_rng(li)
            u_s = []
            for t in range(0, Tn, 4):
                for _ in range(4):
                    cs = rng.choice(C, size=min(w, C), replace=False)
                    u_s.append(len(np.unique(ids[cs, t, li])))
            dr.append((np.mean(u_d) - k) / (ind - k))
            st.append((np.mean(u_s) - k) / (ind - k))
        out[w] = dict(rho_draft=float(np.mean(dr)), rho_stream=float(np.mean(st)), rho_draft_layers=[round(float(x), 3) for x in dr],
                      rho_stream_layers=[round(float(x), 3) for x in st], indep_union=float(ind))
        print(f"w={w}: rho drafts {np.mean(dr):.3f} (layers {np.min(dr):.2f}-{np.max(dr):.2f}), streams {np.mean(st):.3f}")
    (ROOT / "data/hwopt/rt/moe_rho.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/hf/Qwen3.6-35B-A3B"))
    ap.add_argument("--qckpt", default=str(D35 / "runs/gptq_int4/qweights_head8_mtpq.pt"))
    ap.add_argument("--depth", type=int, default=2048)
    ap.add_argument("--contexts", type=int, default=16)
    ap.add_argument("--n-new", type=int, default=128)
    ap.add_argument("--sources", default="prose,code,math,chat")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    if not a.analyse_only:
        log(a)
    analyse()
