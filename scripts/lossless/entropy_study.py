"""Entropy study of bf16 weights (CPU, mmap, sampled): exponent-byte / sign+mantissa-byte entropy per tensor class and
the achievable size for (a) Huffman (length-limited), (b) ideal entropy coder (tANS/rANS ~= H + small), (c) fixed-width
k-bit dictionary + escapes. Output: data/measurements/lossless/entropy_<model>.json + a table on stdout.

    python scripts/lossless/entropy_study.py --model 27b --sample 4194304
"""
from __future__ import annotations

import argparse
import heapq
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def huff_lengths(h, maxlen=32):
    """Huffman code lengths of histogram h (0 for absent symbols); length-limited by simple rebalancing."""
    sy = [i for i in range(len(h)) if h[i] > 0]
    if len(sy) == 1:
        L = np.zeros(len(h), int); L[sy[0]] = 1; return L
    pq = [(int(h[s]), k, [s]) for k, s in enumerate(sy)]
    heapq.heapify(pq)
    L = np.zeros(len(h), int)
    k = len(sy)
    while len(pq) > 1:
        a, _, sa = heapq.heappop(pq); b, _, sb = heapq.heappop(pq)
        for s in sa + sb:
            L[s] += 1
        heapq.heappush(pq, (a + b, k, sa + sb)); k += 1
    assert L.max() <= maxlen, L.max()
    return L


def costs(h):
    """bits per element of the exponent stream for each scheme, given exponent histogram h (256)."""
    n = h.sum()
    p = h[h > 0] / n
    H = float(-(p * np.log2(p)).sum())
    L = huff_lengths(h)
    huf = float((L * h).sum() / n)
    order = np.argsort(-h)
    fixed = {}
    for k in (2, 3, 4, 5):
        m = (1 << k) - 1                       # m dictionary symbols + 1 escape code
        cov = h[order[:m]].sum() / n
        esc = 1 - cov
        # escapes: separate list of (u32 position) + u8 exponent  -> 40 bits each
        fixed[k] = dict(cov=float(cov), bits=k + esc * 40, esc=float(esc))
    return dict(H=H, huff=huf, huff_maxlen=int(L.max()), nsym=int((h > 0).sum()), fixed=fixed)


def cls_of(name):
    s = re.sub(r"\.\d+\.", ".#.", name)
    s = s.replace("model.language_model.", "").replace("model.", "")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="27b", choices=["27b", "35b"])
    ap.add_argument("--sample", type=int, default=1 << 22, help="elements sampled per tensor (contiguous chunks)")
    ap.add_argument("--full", action="store_true", help="whole tensors (no sampling)")
    a = ap.parse_args()
    from oops.model.st_mmap import MMapCheckpoint
    rng = np.random.default_rng(0)
    tensors = []  # (name, cls, flat uint16 view, total numel)
    if a.model == "27b":
        ck = MMapCheckpoint(ROOT / "models/hf/Qwen3.8-27B")
        for k in ck.keys():
            if "visual" in k:
                continue
            dt, sh = ck.info(k)
            if dt != torch.bfloat16 or int(np.prod(sh)) < (1 << 20):
                continue
            tensors.append((k, cls_of(k), lambda k=k: ck.get(k)))
    else:
        d = ROOT / "data/cache/parent_experts/Qwen3.6-35B-A3B"
        for fn in sorted(d.glob("L*_*.bin")):
            n = fn.stat().st_size // 2
            tensors.append((fn.name, "experts." + fn.stem.split("_")[1],
                            lambda fn=fn, n=n: torch.from_file(str(fn), shared=False, size=n, dtype=torch.bfloat16)))
    agg = defaultdict(lambda: dict(he=np.zeros(256, np.int64), hs=np.zeros(256, np.int64), n=0, total=0, nt=0))
    per = []
    t0 = time.time()
    CH = 1 << 16
    for name, c, get in tensors:
        t = get().reshape(-1).view(torch.int16).numpy().view(np.uint16)
        N = t.size
        if a.full or N <= a.sample:
            x = np.asarray(t)
        else:
            nch = a.sample // CH
            starts = np.sort(rng.choice(N // CH, nch, replace=False)) * CH
            x = np.concatenate([t[s:s + CH] for s in starts])
        e = ((x >> 7) & 0xFF).astype(np.int64)
        sm = (((x >> 8) & 0x80) | (x & 0x7F)).astype(np.int64)
        he = np.bincount(e, minlength=256); hs = np.bincount(sm, minlength=256)
        g = agg[c]; g["he"] += he; g["hs"] += hs; g["n"] += x.size; g["total"] += N; g["nt"] += 1
        cc = costs(he)
        per.append(dict(name=name, cls=c, numel=N, H=cc["H"], huff=cc["huff"], f4=cc["fixed"][4]["bits"],
                        f3=cc["fixed"][3]["bits"], nsym=cc["nsym"], emin=int(np.nonzero(he)[0].min()),
                        emax=int(np.nonzero(he)[0].max())))
        del t, x
    tot = dict(total=0, H=0.0, huff=0.0, f3=0.0, f4=0.0, best_fixed=0.0)
    rows = {}
    for c, g in sorted(agg.items()):
        cc = costs(g["he"])
        ps = g["hs"][g["hs"] > 0] / g["n"]
        Hs = float(-(ps * np.log2(ps)).sum())
        rows[c] = dict(ntensors=g["nt"], numel=int(g["total"]), H_exp=cc["H"], huff=cc["huff"],
                       huff_maxlen=cc["huff_maxlen"], nsym=cc["nsym"], fixed=cc["fixed"], H_signmant=Hs)
    # totals from per-tensor costs (per-tensor codebooks)
    for p in per:
        w = p["numel"]
        tot["total"] += w
        for k in ("H", "huff", "f3", "f4"):
            tot[k] += w * p[k]
        tot["best_fixed"] += w * min(p["f3"], p["f4"])
    T = tot["total"]
    summary = {k: tot[k] / T for k in ("H", "huff", "f3", "f4", "best_fixed")}
    summary["ratio"] = {k: (8 + summary[k]) / 16 for k in ("H", "huff", "f3", "f4", "best_fixed")}
    summary["numel"] = T
    summary["gb_bf16"] = T * 2 / 1e9
    out = dict(model=a.model, sample=a.sample, classes=rows, per_tensor=per, summary=summary,
               secs=time.time() - t0)
    od = ROOT / "data/measurements/lossless"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"entropy_{a.model}.json").write_text(json.dumps(out, indent=1))
    print(f"{'class':34s} {'nT':>4s} {'Gelem':>7s} {'H_exp':>6s} {'huff':>6s} {'f3':>6s} {'f4':>6s} {'cov3':>6s} "
          f"{'cov4':>6s} {'nsym':>4s} {'H_sm':>5s}")
    for c, r in rows.items():
        print(f"{c:34s} {r['ntensors']:4d} {r['numel']/1e9:7.3f} {r['H_exp']:6.3f} {r['huff']:6.3f} "
              f"{r['fixed'][3]['bits']:6.3f} {r['fixed'][4]['bits']:6.3f} {r['fixed'][3]['cov']:6.4f} "
              f"{r['fixed'][4]['cov']:6.4f} {r['nsym']:4d} {r['H_signmant']:5.3f}")
    print("summary (bits/exp, per-tensor codebooks):", json.dumps(summary, indent=1))
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
