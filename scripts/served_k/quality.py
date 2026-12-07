#!/usr/bin/env python
"""Serving-time top-k (OOPS_MOE_K = k1, OOPS_MOE_KDEN = k2; docs/moe_blogpost_notes.md) quality screen on the
35B int4 build: teacher-forced NLL / KL / argmax agreement vs the native top-8 on FineWeb tokens, fast prefill
(oops.model.prefill_fast, which reads the env per call), one model load. Holds the GPU lock.

    .venv/bin/python scripts/served_k/quality.py --tokens 65536 --configs 8/0,6/8,6/16,4/16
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
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/prefill"))
D35 = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/hf/Qwen3.6-35B-A3B"))
    ap.add_argument("--qckpt", default=str(D35 / "runs/gptq_int4/qweights_head8_mtpq.pt"))
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--seq", type=int, default=32768, help="tokens per independent forward (fresh state)")
    ap.add_argument("--kl-every", type=int, default=32)
    ap.add_argument("--configs", default="8/0,7/8,7/16,6/8,6/16,6/6,5/16,4/16,4/8,4/4",
                    help="k1/k2[/tau[/tau_u[/tau_b]]] (tau_b: X3 low-bit emulation, union experts with all group gates < tau_b read at the high 2-bit plane; tau_u: union-level drop over groups of OOPS_MOE_TAU_G=4 tokens; tau: per-token drop of gates < tau, trained denominator)")
    ap.add_argument("--out", default=str(ROOT / "data/measurements/served_k/quality.json"))
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer

    from bench_prefill import forward_hidden, nll_from_hidden
    from bench_spec import stream_ids
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    from oops.model.fast_moe import FastMoE
    tok = AutoTokenizer.from_pretrained(a.model)
    stream = stream_ids(tok, a.tokens + 16)
    res = dict(args=vars(a), started=time.strftime("%F %T"), rows=[])
    with gpu_lock(), torch.no_grad():
        wait_gpu_free(22.0)
        for k_ in ("OOPS_MOE_K", "OOPS_MOE_KDEN", "OOPS_MOE_TAU", "OOPS_MOE_TAU_U", "OOPS_MOE_LOWBIT_TAU"):
            os.environ.pop(k_, None)
        fm = FastMoE.from_pretrained(a.model, precision="int4", moe_fmt="int4", qckpt=a.qckpt,
                                     max_len=a.seq + 1024, prefill_chunk=2048)
        ch = fm._fast_chunk() or 2048
        base = None
        for c in a.configs.split(","):
            parts = c.split("/")
            k1, k2 = int(parts[0]), int(parts[1])
            tau = parts[2] if len(parts) > 2 else "0"
            tau_u = parts[3] if len(parts) > 3 else "0"
            tau_b = parts[4] if len(parts) > 4 else "0"
            os.environ["OOPS_MOE_TAU_U"] = tau_u
            os.environ["OOPS_MOE_LOWBIT_TAU"] = tau_b
            os.environ["OOPS_MOE_K"], os.environ["OOPS_MOE_KDEN"], os.environ["OOPS_MOE_TAU"] = str(k1), str(k2), tau
            from oops.model import prefill_fast as PF
            PF.ROUTE_STATS.update(kept=0, rows=0, union0=0, low=0, lgroups=0)
            t0 = time.perf_counter()
            nll, am, kept = [], [], {}
            for s0 in range(0, a.tokens, a.seq):
                ids = stream[s0:s0 + a.seq]
                hid = forward_hidden(fm, ids, "fast", ch)
                n_, a_, k_ = nll_from_hidden(fm, hid, ids, keep_logits_every=a.kl_every)
                nll.append(n_); am.append(a_); kept.update({s0 + j: v for j, v in k_.items()})
                del hid
            nll, am = torch.cat(nll), torch.cat(am)
            rs = PF.ROUTE_STATS
            row = dict(k=k1, kden=k2, tau=float(tau), tau_u=float(tau_u), tau_b=float(tau_b),
                       lowbit=dict(union=rs["union0"] / max(rs["lgroups"], 1), low=rs["low"] / max(rs["lgroups"], 1),
                                   expert_bytes_frac=1 - 0.5 * rs["low"] / max(rs["union0"], 1))
                       if float(tau_b) else None,
                       union=(PF.ROUTE_STATS["kept"] / max(PF.ROUTE_STATS["rows"], 1),
                              PF.ROUTE_STATS["union0"] / max(PF.ROUTE_STATS["rows"], 1)) if float(tau_u) else None,
                       mean_k=PF.ROUTE_STATS["kept"] / max(PF.ROUTE_STATS["rows"], 1) if float(tau) and not float(tau_u) else k1, ppl=float(nll.mean().exp()), nll=float(nll.mean()),
                       time_s=time.perf_counter() - t0)
            if base is None:
                base = (nll, am, kept)
            else:
                nb, ab, kb = base
                d = nll - nb
                blocks = d[: d.numel() // 512 * 512].view(-1, 512).mean(1).cpu()
                g = torch.Generator().manual_seed(0)
                bs = blocks[torch.randint(0, blocks.numel(), (2000, blocks.numel()), generator=g)].mean(1)
                kl = torch.stack([(kb[j].exp() * (kb[j] - kept[j])).sum() for j in kb])
                row.update(dnll=float(d.mean()), dnll_ci95=[float(bs.quantile(0.025)), float(bs.quantile(0.975))],
                           argmax_agree=float((am == ab).float().mean()), kl_mean=float(kl.mean()),
                           kl_p99=float(kl.quantile(0.99)), kl_positions=len(kb))
            res["rows"].append(row)
            log(json.dumps(row))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    log("wrote", a.out)


if __name__ == "__main__":
    main()
