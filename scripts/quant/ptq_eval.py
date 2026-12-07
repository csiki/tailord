"""Cheap PTQ proxy: KL(fp16 parent || quantized) and bits/token on the held-out calibration-style val set
(data/calib/calib_val_64x2048.pt, FineWeb-Edu + code, disjoint from the calibration set and the eval data).

    .venv/bin/python scripts/quant/ptq_eval.py --precision int4 [--qckpt models/oops/.../qweights.pt]

Uses FastModel's reference runner (the exact dequantized weights the kernels use). The fp16 parent's final hidden
states are cached in data/calib/ref_hidden_val.pt. Holds the GPU lock.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
VAL = ROOT / "data/calib/calib_val_64x2048.pt"
REF = ROOT / "data/calib/ref_hidden_val.pt"


def hidden(ref, ids, mb=4):
    import torch
    out = []
    for i in range(0, ids.shape[0], mb):
        x = ids[i:i + mb].to(ref.device)
        st = ref.new_state(x.shape[0], x.shape[1], mtp=False)
        with torch.inference_mode():
            out.append(ref(x, st, logits="none").hidden.cpu())
        del st
    return torch.cat(out)


def kl_stats(h_ref, w_ref, h_q, w_q, ids, n_code_mask, chunk=1024):
    """Mean KL(ref||q) and NLL (nats/token) of both, split fineweb/code by the per-sequence mask."""
    import torch
    dev = w_q.device
    acc = {k: torch.zeros(2, device=dev) for k in ("kl", "nll_ref", "nll_q", "n", "top1")}
    B, T, d = h_ref.shape
    for b in range(B):
        c = int(n_code_mask[b])
        tgt = ids[b, 1:].to(dev)
        for t0 in range(0, T - 1, chunk):
            t1 = min(T - 1, t0 + chunk)
            lr = torch.nn.functional.linear(h_ref[b, t0:t1].to(dev), w_ref).float().log_softmax(-1)
            lq = torch.nn.functional.linear(h_q[b, t0:t1].to(dev), w_q).float().log_softmax(-1)
            tt = tgt[t0:t1]
            acc["kl"][c] += (lr.exp() * (lr - lq)).sum()
            acc["nll_ref"][c] += -lr.gather(-1, tt[:, None]).sum()
            acc["nll_q"][c] += -lq.gather(-1, tt[:, None]).sum()
            acc["top1"][c] += (lr.argmax(-1) == lq.argmax(-1)).sum()
            acc["n"][c] += t1 - t0
            del lr, lq
    n = acc["n"]
    r = {}
    for i, name in enumerate(("fineweb", "code")):
        r[name] = {k: float(acc[k][i] / n[i]) for k in ("kl", "nll_ref", "nll_q", "top1")}
    r["all"] = {k: float(acc[k].sum() / n.sum()) for k in ("kl", "nll_ref", "nll_q", "top1")}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--qckpt", type=Path)
    ap.add_argument("--nseq", type=int, default=64)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        d = torch.load(VAL)
        ids = d["ids"][:a.nseq].long()
        is_code = d["is_code"][:a.nseq].long()
        from oops.model.fast import FastModel
        if not REF.exists():
            fm = FastModel.from_pretrained(MODEL, precision="fp16", max_len=4096, mtp=False)
            torch.save(dict(h=hidden(fm.ref, d["ids"].long()), ids=d["ids"]), REF)
            del fm
            torch.cuda.empty_cache()
        R = torch.load(REF)
        assert torch.equal(R["ids"][:a.nseq], d["ids"][:a.nseq])
        fm = FastModel.from_pretrained(MODEL, precision=a.precision, max_len=4096, mtp=False, qckpt=a.qckpt)
        hq = hidden(fm.ref, ids)
        w_ref = fm.ref.embed.data.half()  # original (tied) fp16 head
        res = kl_stats(R["h"][:a.nseq], w_ref, hq, fm.ref.lm_head.data.half(), ids, is_code)
    res["config"] = dict(precision=a.precision, qckpt=str(a.qckpt) if a.qckpt else None, nseq=a.nseq,
                         n_code_seqs=int(is_code.sum()))
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
