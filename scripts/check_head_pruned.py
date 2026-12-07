"""Real-head check of the exact pruned lm_head (oops.kernels.head_pruned): pruned vs full argmax / Gumbel sample on real
final hidden states for verify widths T = 1..8, candidate-set sizes, bound tightness, optional head timing.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/check_head_pruned.py --n 1024 [--time]

4B: hidden states = data/calib/ref_hidden_val.pt (fp16 parent, after the final norm; fed as h = x / g so the fused
RMSNorm reproduces them). ~1.5 GB VRAM. --time takes the GPU lock and times full vs pruned head per T (CUDA graph).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/hf/Qwen3.5-4B-Base")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--spec", default=os.environ.get("OOPS_HEAD_PROXY", "int4g256+int2g256"))
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--tune", action="store_true", help="tune the proxy GEMV configs -> data/tuning/head_pruned_gemv.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/measurements/head_pruned/check_4b.json")
    a = ap.parse_args()
    import contextlib
    from oops.bench.gpu_lock import gpu_lock
    with (gpu_lock() if a.time or a.tune else contextlib.nullcontext()):
        if a.time or a.tune:
            from oops.bench.gpu_wait import wait_gpu_free
            wait_gpu_free(4.0)
        run(a)


def run(a):
    import torch
    from oops.kernels import step as K
    from oops.kernels.gemv import gemv
    from oops.kernels.head_pruned import ABS_SLACK, PrunedHead
    from oops.kernels.quant import quantize
    from oops.model.model import HFCheckpoint, ModelConfig
    from oops.model.fast import FastModel
    dev = "cuda"
    hf = json.loads((a.model / "config.json").read_text())
    cfg = ModelConfig.from_hf(hf, None, dtype=torch.float16)
    ck = HFCheckpoint(a.model)
    lm = ck.lm_prefix
    try:
        w = ck.get("lm_head.weight")
    except Exception:
        w = ck.get(lm + "embed_tokens.weight")
    V, D = w.shape
    qw = None
    parts = []
    for r0 in range(0, V, 16384):
        parts.append(quantize(w[r0:r0 + 16384].to(dev).float(), "int8"))
    from oops.kernels.head_pruned import _cat
    qw = _cat(parts)
    del parts, w
    g = (cfg.norm_offset + ck.get(lm + "norm.weight").to(dev).float()).half().contiguous()
    tun = FastModel._load_tuning(FastModel)
    ph = PrunedHead(qw, g, cfg.eps, spec=a.spec, gemv_cfg=tun)
    print(f"V {V} d {D} head {qw.nbytes() / 1e6:.0f} MB proxy {ph.proxy_bytes() / 1e6:.0f} MB ({a.spec})", flush=True)
    if a.tune:
        tune(ph, g, cfg.eps, D)
    d = torch.load(ROOT / "data/calib/ref_hidden_val.pt", mmap=True)
    H = d["h"]
    gen = torch.Generator().manual_seed(0)
    seqs = torch.arange(0, H.shape[0], 2)
    X = []
    per = max(1, a.n // len(seqs))
    for s in seqs.tolist():  # consecutive positions (verify rows are consecutive tokens)
        p0 = int(torch.randint(64, H.shape[1] - per, (1,), generator=gen))
        X.append(H[s, p0:p0 + per])
    X = torch.cat(X)[:a.n].to(dev).float()
    hin = (X / g.float()).half()
    seed = torch.tensor([7], dtype=torch.int32, device=dev)
    invt = torch.tensor([1.0], dtype=torch.float32, device=dev)
    pos = torch.zeros(1, dtype=torch.int32, device=dev)

    def am(lg, sample):
        T = lg.shape[0]
        ws = K.ArgmaxWorkspace(T, V, dev)
        K.sample_partial(lg, ws, pos, 1, seed, invt, None, sample)
        m = ws.pv.max(1, keepdim=True).values
        return torch.where(ws.pv == m, ws.pi, 2 ** 31 - 1).min(1).values

    res = {"spec": a.spec, "V": V, "d": D, "proxy_MB": ph.proxy_bytes() / 1e6, "head_MB": qw.nbytes() / 1e6, "T": {}}
    for T in range(1, 9):
        key = ph.head_key(T)
        hc = tun.get(key)
        cnts, bad, ratio = [], 0, 0.0
        c = ph.c_for(T)
        for i in range(0, a.n - T + 1, T):
            h = hin[i:i + T].contiguous()
            full = gemv(h, qw, norm_w=g, eps=cfg.eps, config=hc)
            for sample in (False, True):
                pos.fill_(i)
                lg = torch.empty_like(full)
                ph.run(h, lg, pos=pos, pos_off=1, seed=seed, invt=invt, sample=sample)
                if not sample:
                    cnts.append(int(ph.cnt))
                bad += int(not torch.equal(am(lg, sample), am(full, sample)))
            # bound tightness: |full - proxy| / e  (full is fp16-rounded: compare with e + half an ulp)
            hf32 = h.float()
            xs = hf32 * torch.rsqrt(hf32.pow(2).mean(1, keepdim=True) + cfg.eps) * g.float()
            xn = xs.norm(dim=1, keepdim=True) * 1.0001
            pl = ph.pl[:T].float()
            e = c[None, :] * xn + pl.abs() * 2 ** -10 + ABS_SLACK
            r = ((full.float() - pl).abs() / (e + full.float().abs() * 2 ** -11)).max()
            ratio = max(ratio, float(r))
        cn = torch.tensor(cnts, dtype=torch.float)
        q = torch.quantile(cn, torch.tensor([0.5, 0.9, 0.99, 1.0])).tolist()
        res["T"][T] = dict(steps=len(cnts), mismatches=bad, mean=float(cn.mean()), p50=q[0], p90=q[1], p99=q[2],
                           max=q[3], max_err_over_bound=ratio, head_cfg=hc)
        print(f"T={T} steps {len(cnts)} mismatches {bad}  |C| mean {cn.mean():.0f} p50 {q[0]:.0f} p90 {q[1]:.0f} "
              f"p99 {q[2]:.0f} max {q[3]:.0f}  max |err|/bound {ratio:.3f}", flush=True)
    if a.time:
        from oops.bench.harness import measure
        res["time_us"] = {}
        for T in range(1, 9):
            h = hin[:T].contiguous()
            lg = torch.empty(T, V, dtype=torch.float16, device=dev)
            hc = tun.get(ph.head_key(T))
            tf = measure(lambda: gemv(h, qw, out=lg, norm_w=g, eps=cfg.eps, config=hc), reps=50, warmup=5,
                         flush_l2=True, use_cuda_graph=True, inner=1, guard=False).stats["median_ms"] * 1e3
            tp = measure(lambda: ph.run(h, lg), reps=50, warmup=5, flush_l2=True, use_cuda_graph=True, inner=1,
                         guard=False).stats["median_ms"] * 1e3
            ts = []
            for k, q_ in enumerate(ph.proxies):
                ts.append(measure(lambda: gemv(h, q_, out=ph.pl[:T], norm_w=g, eps=cfg.eps,
                                               residual=ph.pl[:T] if k else None, config=ph.proxy_cfg(k, T)),
                                  reps=50, warmup=5, flush_l2=True, use_cuda_graph=True, inner=1,
                                  guard=False).stats["median_ms"] * 1e3)
            res["time_us"][T] = dict(full=tf, pruned=tp, proxy_stages=ts, cnt=int(ph.cnt))
            print(f"T={T} full head {tf:.1f} us  pruned {tp:.1f} us (proxy stages {', '.join(f'{t:.1f}' for t in ts)};"
                  f" |C| {int(ph.cnt)})", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("->", a.out)


def tune(ph, g, eps, D):
    """Fastest config per proxy stage and width B (fp32-accumulate candidates only; ACC16 is stripped anyway)."""
    import torch
    from oops.bench.harness import measure
    from oops.kernels.gemv import EPW, default_config, gemv
    path = ROOT / "data/tuning/head_pruned_gemv.json"
    try:
        tab = json.loads(path.read_text())
    except (OSError, ValueError):
        tab = {}
    h8 = (torch.randn(8, D, device="cuda") * 3).half()
    for k, q in enumerate(ph.proxies):
        words = q.K // EPW[q.fmt]
        for B in range(1, 9):
            base = default_config(q.fmt, q.N, q.K, B, q.group, rmsnorm=True)
            cands = [dict(base)]
            for R_ in (1, 2, 4):
                for TC in (8, 16, 32):
                    for nw in (2, 4, 8):
                        if words % (4 * TC) == 0:
                            cands.append(dict(MMA=False, R=R_, V=4, TC=TC, TR=32 // TC, num_warps=nw, SPLIT_K=1))
            if B >= 2:
                for R_ in (1, 2):
                    for V_ in (4, 8):
                        cands.append(dict(MMA=True, WA=1, R=R_, V=V_, num_warps=4, WK=1, XR=2, SPLIT_K=1))
                        cands.append(dict(MMA=True, R=R_, V=V_, TR=8, TC=4, num_warps=2, SPLIT_K=1))
            h = h8[:B]
            out = ph.pl[:B]
            best, tb = None, float("inf")
            for c in cands:
                try:
                    f = (lambda c=c: gemv(h, q, out=out, norm_w=g, eps=eps, residual=out if k else None, config=c))
                    f()
                    torch.cuda.synchronize()
                    t = measure(f, reps=20, warmup=3, flush_l2=True, use_cuda_graph=True, inner=1,
                                guard=False).stats["median_ms"] * 1e3
                except Exception:
                    continue
                if t < tb:
                    best, tb = c, t
            key = ph.proxy_key(q, B, k > 0)
            tab[key] = best
            ph.gemv_cfg[key] = best
            print(f"tune {key}: {tb:.1f} us {best}", flush=True)
    ph.coef.clear()
    path.write_text(json.dumps(tab, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
