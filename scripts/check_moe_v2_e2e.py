#!/usr/bin/env python
"""Real Qwen3.6-35B-A3B int4 build: the exact v2 MoE paths (oops.kernels.moe_v2) vs the default moe_gemv graph path on
ONE loaded model (FastMoE.set_moe_path): greedy tokens of plain / MTP-1 / MTP-3 must be identical (the kernels are
bit-identical per layer), plus a tok/s A/B with bench_spec's timing (CUDA events per chunk; warm-up run first).

    .venv/bin/python scripts/check_moe_v2_e2e.py --paths graph,v2,v2l1 --contexts 4 --n-new 256
Writes data/measurements/moe_v2/e2e_<tag>.json. Holds the GPU lock; waits for 22 GiB free.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
D = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qckpt", default=str(D / "runs/gptq_int4/qweights_head8_mtpq.pt"))
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--paths", default="graph,v2,v2l1")
    ap.add_argument("--configs", default="0,1,3")
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--contexts", type=int, default=4)
    ap.add_argument("--n-new", type=int, default=256)
    ap.add_argument("--tag", default="int4_4k")
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    import torch
    from transformers import AutoTokenizer

    from bench_spec import stream_ids
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    model = ROOT / "models/hf/Qwen3.6-35B-A3B"
    tok = AutoTokenizer.from_pretrained(model)
    stream = stream_ids(tok, a.depth * a.contexts + 16)
    paths = a.paths.split(",")
    ks = [int(k) for k in a.configs.split(",")]
    out = dict(args=vars(a), rows=[], tokens={}, started=time.strftime("%F %T"))
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock(), torch.no_grad():
        wait_gpu_free(22.0)
        from replay_bench import guarded

        from oops.model.fast_moe import FastMoE
        fm = FastMoE.from_pretrained(model, precision=a.precision, moe_fmt="int4", qckpt=a.qckpt,
                                     max_len=a.depth + a.n_new + 64, prefill_chunk=2048,
                                     draft_rank=ROOT / "data/tuning/draft_vocab_qwen35.txt", draft_vocab=98304)
        for path in paths:
            fm.set_moe_path(path)
            for c in range(a.contexts):
                ids = stream[c * a.depth:(c + 1) * a.depth]
                fm.prefill(ids, mtp=True, temperature=0.0, seed=c)
                st = fm.save_state(light=True)
                for k in ks:
                    def go():
                        fm.load_state(st)
                        return fm.generate_spec(ids, a.n_new, k=k, temperature=0.0, seed=c, chunk=8, k_max=5,
                                                prefilled=True)
                    go()  # warm (graph capture)
                    toks, gv = guarded(go)
                    r = fm.last_stats
                    row = dict(path=path, context=c, k=k, tok_s=r["tok_s_gpu"], gen=r["gen"],
                               cycles=r.get("cycles"), contaminated=gv.get("contaminated"),
                               sm_mhz_med=gv.get("sm_mhz_med"))
                    out["rows"].append(row)
                    out["tokens"][f"{path}|{c}|{k}"] = list(map(int, toks))
                    print(json.dumps(row), flush=True)
                del st
        # token equality vs the first path
        eq = {}
        for key, tk in out["tokens"].items():
            p, c, k = key.split("|")
            ref = out["tokens"][f"{paths[0]}|{c}|{k}"]
            first = next((i for i, (x, y) in enumerate(zip(ref, tk)) if x != y), None)
            eq[key] = dict(equal=ref == tk, first_diff=first, n=len(tk))
        out["equality"] = eq
        out["all_equal"] = all(v["equal"] for v in eq.values())
        summ = {}
        for p in paths:
            for k in ks:
                v = [r["tok_s"] for r in out["rows"] if r["path"] == p and r["k"] == k]
                summ[f"{p}|k{k}"] = sum(v) / len(v)
        out["mean_tok_s"] = summ
        print(json.dumps(dict(all_equal=out["all_equal"], mean_tok_s=summ), indent=1), flush=True)
    od = ROOT / "data/measurements/moe_v2"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"e2e_{a.tag}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
