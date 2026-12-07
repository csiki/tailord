"""Per-cycle drafter-confidence traces from the real runtime (oops.model.fast, OOPS_DPROB=1 graphs) for the per-round
verify-width study (spec_conf_study.py was offline and under-estimated deep acceptance), plus the exactness check of
k="adaptw" (greedy output == plain decode). A6000 shared (acceptance is hardware independent; tok/s NOT used).
Contexts / precision as the acceptance fit (scripts/queues/hwopt_acc_a6000.sh): int8 RTN, ranked draft head, 4k.

    CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 OOPS_DPROB=1 .venv/bin/python scripts/hwopt/spec_trace.py --models 2B
-> data/hwopt/acc/trace/<model>.json: per (source, context, temperature) list of (q[0..w-1], w, accepted)
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OOPS_DPROB", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/hwopt/acc/trace"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["0.8B", "2B", "4B"])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--contexts", type=int, default=3, help="per source")
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--n-new", type=int, default=384)
    ap.add_argument("--temps", default="0,0.7")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from bench_spec import RANK, stream_ids
    from oops.model.fast_moe import load_fast
    OUT.mkdir(parents=True, exist_ok=True)
    srcs = ["prose", "code", "math", "chat"]
    for m in a.models:
        mp = ROOT / f"models/hf/Qwen3.5-{m}-Base"
        tok = AutoTokenizer.from_pretrained(mp)
        streams = {s: stream_ids(tok, a.depth * a.contexts + 16, s) for s in srcs}
        fm = load_fast(mp, precision="int8", max_len=a.depth + a.n_new + 64, qckpt=None, draft_rank=RANK, draft_vocab=98304)
        fm.build()
        res, exact = [], []
        for s in srcs:
            for c in range(a.contexts):
                ids = streams[s][c * a.depth:(c + 1) * a.depth]
                if len(ids) < a.depth:
                    continue
                for T in (float(x) for x in a.temps.split(",")):
                    fm.prefill(ids, mtp=True, temperature=T, seed=c)
                    st = fm.save_state(light=True)
                    tr = []
                    fm.generate_spec(ids, a.n_new, k=a.k, temperature=T, seed=c, prefilled=True, trace=tr, k_max=a.k)
                    res.append(dict(source=s, context=c, T=T, trace=tr))
                    if T == 0 and c == 0:            # exactness: plain decode vs adaptw (threshold policy)
                        fm.load_state(st)
                        ref = fm.generate_spec(ids, 128, k=0, temperature=0.0, prefilled=True)
                        fm.load_state(st)

                        def pol(q):
                            p, w = 1.0, 0
                            for x in q:
                                p *= x
                                if p < 0.3:
                                    break
                                w += 1
                            return w
                        out = fm.generate_spec(ids, 128, k="adaptw", temperature=0.0, prefilled=True, k_max=a.k, wpolicy=pol)
                        exact.append(dict(source=s, same=out == ref, n=len(ref)))
                    fm.load_state(st)
                    print(m, s, c, T, len(tr), "cycles", flush=True)
        (OUT / f"{m}.json").write_text(json.dumps(dict(model=m, k=a.k, runs=res, exact=exact)))
        print(m, "exactness:", exact, flush=True)
        del fm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
