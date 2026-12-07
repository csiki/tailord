"""Offline study for the exact bound-pruned lm_head (docs/head_pruned.md): candidate-set sizes per proxy format x
bound type on real final-norm hidden states. CPU only (no GPU), ~6 GB RAM.

    .venv/bin/python scripts/head_pruned_study.py --n 1024 --out data/measurements/head_pruned/study_4b.json

W = the int8 head as the kernel sees it (RTN per channel, q * scale). Proxy P = RTN g128 of W in format f, with
the kernel's fp16 dequant rounding (fma.rn.f16x2: fp16(q*s + b)). Residual R = W - P (fp64-exact).
x = final-norm hidden states (fp16 parent, data/calib/ref_hidden_val.pt); test rows from sequences disjoint from
the ones used to fit the subspace U.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.kernels.quant import rtn_group, rtn_int8  # noqa: E402

FP_GAMMA = 5e-3   # kernel fp error slack (relative to ||w|| ||x||, both kernels), see docs section 3
FP_ABS = 1e-3


def load_head(model: Path) -> torch.Tensor:
    from safetensors import safe_open
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(k for k in ("lm_head.weight", "model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
               if k in idx)
    with safe_open(model / idx[key], "pt") as f:
        return f.get_tensor(key)


BITS = {"int4": 4, "int3": 3, "int2": 2}


def proxy(w: torch.Tensor, fmt: str, group: int = 128) -> torch.Tensor:
    """fmt "a" or stacked "a+b" (b quantizes the residual of a; the kernel sums both GEMVs)."""
    if "+" in fmt:
        f1, f2 = fmt.split("+")
        p1 = proxy(w, f1, group)
        return p1 + proxy(w - p1, f2, group)
    if "g" in fmt:  # e.g. int2g256
        fmt, group = fmt.split("g")[0], int(fmt.split("g")[1])
    bits = BITS[fmt]
    q, s, z = rtn_group(w, bits, group, sym=False)
    b = (-(z.float() * s.float())).half()
    N, K = w.shape
    p = q.double().reshape(N, K // group, group) * s.double()[..., None] + b.double()[..., None]
    return p.half().float().reshape(N, K)  # fp16 RN of q*s+b (single rounding, as fma.rn.f16x2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/hf/Qwen3.5-4B-Base")
    ap.add_argument("--hidden", type=Path, default=ROOT / "data/calib/ref_hidden_val.pt")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--fit", type=int, default=4096)
    ap.add_argument("--fmts", default="int4,int4+int2,int3+int2,int2+int2,int3+int3")
    ap.add_argument("--ks", default="0,64,256")
    ap.add_argument("--fp-gamma", type=float, default=FP_GAMMA)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", type=Path, default=ROOT / "data/measurements/head_pruned/study_4b.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    t0 = time.time()
    d = torch.load(a.hidden, mmap=True)
    H = d["h"]
    B, S, D = H.shape
    val = torch.load(ROOT / "data/calib/calib_val_64x2048.pt")
    is_code = val["is_code"].bool()
    # test: even sequences, fit: odd sequences; positions >= 32 (skip the BOS region)
    te_seq = torch.arange(0, B, 2)
    fi_seq = torch.arange(1, B, 2)
    pick = lambda seqs, n: (seqs[torch.randint(len(seqs), (n,))], torch.randint(32, S, (n,)))  # noqa: E731
    si, pi = pick(te_seq, a.n)
    X = torch.stack([H[s, p] for s, p in zip(si.tolist(), pi.tolist())]).float()
    code = is_code[si]
    sf, pf = pick(fi_seq, a.fit)
    XF = torch.stack([H[s, p] for s, p in zip(sf.tolist(), pf.tolist())]).float()
    ks = [int(k) for k in a.ks.split(",")]
    kmax = max(ks)
    # uncentered second moment (the bound needs x itself, not x - mean)
    evals, evecs = torch.linalg.eigh(XF.double().T @ XF.double())
    U = evecs[:, torch.argsort(evals, descending=True)[:kmax]].float()  # [D, kmax] orthonormal
    xn = X.norm(dim=1)
    G = D // 128
    xg = X.view(a.n, G, 128)
    xgn, xg1 = xg.norm(dim=2), xg.abs().sum(2)
    UX = X @ U  # [n, kmax]
    xperp = {k: (xn.pow(2) - UX[:, :k].pow(2).sum(1)).clamp_min(0).sqrt() for k in ks}
    print(f"x: ||x|| median {xn.median():.1f}; energy share outside top-k subspace: " +
          ", ".join(f"k={k}: {float((xperp[k] / xn).median()):.3f}" for k in ks), flush=True)

    w16 = load_head(a.model)
    V = w16.shape[0]
    fmts = a.fmts.split(",")
    CH = 16384
    top_v = torch.full((a.n,), -float("inf"))
    top = torch.zeros(a.n, dtype=torch.long)
    pl = {f: torch.empty(a.n, V) for f in fmts}
    cor = {(f, k): torch.empty(a.n, V) for f in fmts for k in ks if k}
    stats = {f: {} for f in fmts}
    wn_all = torch.empty(V)
    keep = {}
    for f in fmts:
        keep[f] = dict(r=torch.empty(V), rg=torch.empty(V, G), mg=torch.empty(V, G), pn=torch.empty(V),
                       rperp={k: torch.empty(V) for k in ks if k})
    for r0 in range(0, V, CH):
        w = w16[r0:r0 + CH].float()
        q, s = rtn_int8(w)
        W = q.float() * s.float()[:, None]
        ex = X @ W.T
        mv, mi = ex.max(1)
        upd = mv > top_v
        top_v, top = torch.where(upd, mv, top_v), torch.where(upd, mi + r0, top)
        del ex
        wn_all[r0:r0 + CH] = W.norm(dim=1)
        for f in fmts:
            P = proxy(W, f)
            R = (W.double() - P.double())
            kp = keep[f]
            kp["r"][r0:r0 + CH] = R.norm(dim=1).float()
            Rg = R.view(-1, G, 128)
            kp["rg"][r0:r0 + CH] = Rg.norm(dim=2).float()
            kp["mg"][r0:r0 + CH] = Rg.abs().amax(2).float()
            kp["pn"][r0:r0 + CH] = P.norm(dim=1)
            pl[f][:, r0:r0 + CH] = X @ P.T
            RU = (R.float() @ U)  # [CH, kmax]
            for k in ks:
                if k:
                    kp["rperp"][k][r0:r0 + CH] = (R.pow(2).sum(1) - RU[:, :k].double().pow(2).sum(1)).clamp_min(
                        0).sqrt().float()
                    cor[(f, k)][:, r0:r0 + CH] = UX[:, :k] @ RU[:, :k].T
            del P, R, Rg, RU
        if r0 % (4 * CH) == 0:
            print(f"rows {r0}/{V} {time.time() - t0:.0f}s", flush=True)
    del w16
    print(f"exact top-1 logit median {top_v.median():.2f}", flush=True)
    res = dict(n=a.n, V=V, D=D, fp_gamma=a.fp_gamma, fp_abs=FP_ABS, xnorm_median=float(xn.median()),
               xperp_share={k: float((xperp[k] / xn).median()) for k in ks}, variants={})
    row_bytes = D + 2  # int8 row + fp16 scale
    for f in fmts:
        kp = keep[f]
        proxy_bytes = sum(V * (D * BITS[p.split("g")[0]] // 8 + 4 * D // (int(p.split("g")[1]) if "g" in p else 128))
                          for p in f.split("+"))
        efp = a.fp_gamma * (wn_all + kp["pn"])[None, :] * xn[:, None] + FP_ABS  # [n, V]
        bounds = {
            "cs": (pl[f], kp["r"][None, :] * xn[:, None], 4),
            "gcs": (pl[f], xgn @ kp["rg"].T, 4 * G),
        }
        for k in ks:
            if k:
                bounds[f"sub{k}"] = (pl[f] + cor[(f, k)], kp["rperp"][k][None, :] * xperp[k][:, None], 4 + 2 * k)
        for name, (lt, e, meta_b) in bounds.items():
            e = e + efp
            lo, hi = lt - e, lt + e
            lmax = lo.max(1, keepdim=True).values
            cand = hi >= lmax
            n_c = cand.sum(1).float()
            ok = bool(cand.gather(1, top[:, None]).all())
            qs = torch.quantile(n_c, torch.tensor([0.5, 0.9, 0.99, 1.0]))
            mean_c = float(n_c.mean())
            bpt = proxy_bytes + V * meta_b + mean_c * row_bytes
            v = dict(fmt=f, bound=name, ok=ok, mean=mean_c, p50=float(qs[0]), p90=float(qs[1]), p99=float(qs[2]),
                     max=float(qs[3]), mean_fineweb=float(n_c[~code].mean()), mean_code=float(n_c[code].mean()),
                     frac_over_4096=float((n_c > 4096).float().mean()), frac_over_16384=float((n_c > 16384).float().mean()),
                     proxy_MB=proxy_bytes / 1e6, meta_MB=V * meta_b / 1e6, bytes_per_token_MB=bpt / 1e6,
                     vs_full=bpt / (V * row_bytes))
            res["variants"][f"{f}/{name}"] = v
            print(f"{f:10s} {name:7s} ok={ok} |C| mean {mean_c:9.1f} p50 {v['p50']:8.0f} p90 {v['p90']:8.0f} "
                  f"p99 {v['p99']:8.0f} max {v['max']:8.0f}  >4k {v['frac_over_4096']:.3f} "
                  f"bytes/tok {bpt / 1e6:6.1f} MB ({v['vs_full']:.3f} of full)", flush=True)
            del e, lo, hi, cand
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"done {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
