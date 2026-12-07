"""End-to-end A/B of the streamed 27B bf16 parent (oops.model.parent_dense): raw bf16 streaming vs lossless
(OOPS_PARENT_LOSSLESS=1). Per mode: one warm-up pass, --passes timed empty passes (pure streaming: GB moved, s/pass,
effective GB/s), the full-vocab fp32 logits of a short prompt (prefill through all blocks + head), and a short
likelihood scoring run (ParentDenseModel._score, fresh partial cache). Asserts bit-identical logits / scores across
modes. Holds the GPU lock. Output: data/measurements/lossless/bench_pass.json
    python scripts/lossless/bench_pass.py [--layers 64] [--passes 2] [--score-seqs 48] [--modes raw,ll]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models/hf/Qwen3.8-27B"
OUTD = ROOT / "data/measurements/lossless"
import torch  # noqa: E402

PROMPT = ("Q: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
          "How many clips did Natalia sell altogether in April and May?\nA:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=0, help="truncate to the first N blocks (0 = all)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--score-seqs", type=int, default=48)
    ap.add_argument("--score-len", type=int, default=2048)
    ap.add_argument("--pass-tokens", type=int, default=50_000)
    ap.add_argument("--modes", default="raw,ll")
    ap.add_argument("--min-free", type=float, default=14.0)
    ap.add_argument("--out", default=str(OUTD / "bench_pass.json"))
    a = ap.parse_args()
    import oops.eval.model as em
    import oops.ir.hf as hf
    if a.layers:
        _f = hf.from_hf_config

        def trunc(cfg, name=None):
            s = _f(cfg, name=name)
            s.layers = s.layers[:a.layers]
            return s
        hf.from_hf_config = trunc
        em.hash_weights = lambda p, *x, **k: f"trunc{a.layers}"
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    from oops.model import registry as R
    from oops.model.parent_dense import ParentDenseModel, _head_logits
    res = dict(layers=a.layers or 64, date=time.ctime(), modes={})
    logits_ref = scores_ref = None
    with gpu_lock(), torch.no_grad():
        wait_gpu_free(a.min_free)
        torch.backends.cuda.matmul.allow_tf32 = False
        for mode in a.modes.split(","):
            if mode == "ll":  # RAM: drop the raw 27B pages before the lossless passes (only one copy hot at a time)
                from oops.model.parent_backend import _drop_page_cache
                _drop_page_cache(MODEL.glob("*.safetensors"))
            os.environ["OOPS_PARENT_LOSSLESS"] = "1" if mode == "ll" else ""
            pc = OUTD / f"tmp_cache_{mode}"
            shutil.rmtree(pc, ignore_errors=True)
            t0 = time.time()
            pm = ParentDenseModel(str(MODEL), partial_cache=str(pc))
            S = pm.S
            r = dict(init_s=time.time() - t0)
            nop = lambda *x: None  # noqa: E731
            # warm-up (page cache) pass, then timed empty passes
            for k in range(1 + a.passes):
                s0 = dict(S.stats)
                t1 = time.time()
                S.run_pass(nop, nop)
                dt = time.time() - t1
                gb = (S.stats["h2d_bytes"] - s0["h2d_bytes"]) / 1e9
                r.setdefault("passes", []).append(dict(s=dt, gb=gb, gbs=gb / dt,
                                                       wait_s=S.stats["wait_s"] - s0["wait_s"]))
                print(mode, "pass", k, f"{dt:.2f}s {gb:.2f} GB {gb / dt:.2f} GB/s", flush=True)
            # short prompt: full-vocab fp32 logits
            ids = pm.enc(PROMPT)
            xs = [S.embed_rows(torch.tensor([ids]))]
            c = S.ctx(torch.zeros(1, dtype=torch.long, device=S.dev), None, len(ids))
            V = S.head.shape[0]
            lg = torch.empty(len(ids), V, dtype=torch.float32, device=S.dev)

            def layer_fn(i, blk):
                st = blk.new_state(1, len(ids), torch.bfloat16, S.dev)
                with R.use(attn_prefill="memeff"):
                    xs[0] = blk(xs[0], st, c)

            hh = []

            def head_fn(r0, W):
                if not hh:
                    hh.append(S.final_norm(xs[0])[0])
                lg[:, r0:r0 + W.shape[0]] = _head_logits(hh[0], W)
            t1 = time.time()
            S.run_pass(layer_fn, head_fn)
            r["logits_pass_s"] = time.time() - t1
            lgc = lg.cpu()
            r["logits_sha"] = hashlib.sha256(lgc.numpy().tobytes()).hexdigest()[:16]
            r["top1"] = lgc.argmax(-1)[-8:].tolist()
            if logits_ref is None:
                logits_ref = lgc
            else:
                r["logits_equal"] = bool(torch.equal(lgc, logits_ref))
            del lg
            # short likelihood scoring run
            text = "\n\n".join(p.read_text() for p in sorted((ROOT / "docs").rglob("*.md")))
            toks = pm.enc(text)
            L = a.score_len
            seqs = [(toks[i * L:(i + 1) * L], L - 1) for i in range(min(a.score_seqs, len(toks) // L))]
            pm.pass_tokens = a.pass_tokens
            s0 = dict(S.stats)
            t1 = time.time()
            sc = pm._score(seqs)
            dt = time.time() - t1
            r["score"] = dict(seqs=len(seqs), tokens=sum(k for _, k in seqs), s=dt,
                              passes=S.stats["passes"] - s0["passes"],
                              gb=(S.stats["h2d_bytes"] - s0["h2d_bytes"]) / 1e9,
                              mean_lp=sum(sum(x[0]) for x in sc) / max(1, sum(k for _, k in seqs)))
            if scores_ref is None:
                scores_ref = sc
            else:
                r["scores_equal"] = sc == scores_ref
            r["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            res["modes"][mode] = r
            print(mode, json.dumps(r), flush=True)
            pm.db.close()
            del pm, S
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            shutil.rmtree(pc, ignore_errors=True)
    m = res["modes"]
    if "raw" in m and "ll" in m:
        sr = min(p["s"] for p in m["raw"]["passes"][1:]) if len(m["raw"]["passes"]) > 1 else m["raw"]["passes"][0]["s"]
        sl = min(p["s"] for p in m["ll"]["passes"][1:]) if len(m["ll"]["passes"]) > 1 else m["ll"]["passes"][0]["s"]
        res["pass_speedup"] = sr / sl
        res["pass_time_saving"] = 1 - sl / sr
        res["score_time_saving"] = 1 - m["ll"]["score"]["s"] / m["raw"]["score"]["s"]
        print(f"pass raw {sr:.2f}s  ll {sl:.2f}s  -> saving {100 * (1 - sl / sr):.1f}%; scoring saving "
              f"{100 * res['score_time_saving']:.1f}%; logits equal {m['ll'].get('logits_equal')}, "
              f"scores equal {m['ll'].get('scores_equal')}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
