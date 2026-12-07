#!/usr/bin/env python
"""X2b-0 (plan/THROUGHPUT_NEXT.md): cost of the non-MoE part of one batched decode step for B independent streams,
35B-A3B shapes, existing kernels, before building the batched engine (X2b, ~1 week).

X2a measured the MoE side (scripts/bench_moe_rows.py, x2a_v8.jsonl). The X2 projection assumed ~3.4 ms of non-MoE
work per step at B = 32; this measures it per component, each as one CUDA graph over all its layers:
  dense   in_proj + out_proj of the 30 GDN and 10 attention layers (int4 g128), gemv for B <= 8, qgemm for B >= 16
          (also qgemm at B = 8 to see the crossover)
  shared  shared expert gate/up/down (int8), 40 layers
  router  fp16 [257, 2048] GEMV, 40 layers
  attn    attn_decode, 10 layers, B streams each with `ctx` cached tokens (fp16 KV)
  gdn     gdn_decode, 30 layers, B streams
  head    full lm_head (int8 [248320, 2048])
Not modelled: top-k, combine, add+RMSNorm, embed, sampling (latency-bound, ~0.45 ms per step at B = 1 in the
profiles; they grow slowly with B). Random weights / states (bandwidth and compute do not depend on values).

    .venv/bin/python scripts/bench_batch_cost.py --B 1,2,4,8,16,32,64 --ctx 4096 --tag x2b0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from bench_moe_v2 import capture, guard_info, time_graphs  # noqa: E402
from oops.bench.gpu_lock import gpu_lock  # noqa: E402
from oops.kernels.attn_decode import attn_decode  # noqa: E402
from oops.kernels.gdn_decode import gdn_decode  # noqa: E402
from oops.kernels.gemv import gemv  # noqa: E402
from oops.kernels.moe_gemv import random_qweight  # noqa: E402
from oops.kernels.qgemm import qgemm  # noqa: E402
from oops.kernels.quant import QWeight  # noqa: E402

D = 2048
HK, HV, DK, DV, KC = 16, 32, 128, 128, 4
QKV = 2 * HK * DK + HV * DV               # 8192
GDN_IN = QKV + HV * DV + 2 * HV           # qkv | z | b | a = 12352
QH, KVH, DH, ROT = 16, 2, 256, 64
ATT_IN = QH * DH * 2 + 2 * KVH * DH       # q+gate | k | v = 9216
E, F, VOCAB = 256, 512, 248320
N_GDN, N_ATT = 30, 10
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "measurements", "batch_cost")


MODE = "chunk"  # B > 8: "chunk" = gemv per 8-row chunk (weights re-read B/8 times), "qgemm" = prefill GEMM


def lin(x, qw, out, force_gemm=False):
    B = x.shape[0]
    if B <= 8 and not force_gemm:
        return gemv(x, qw, out=out)
    if MODE == "chunk" and not force_gemm:
        for r in range(0, B, 8):
            gemv(x[r:r + 8], qw, out=out[r:r + 8])
        return out
    return qgemm(x, qw, out=out)


class Weights:
    def __init__(self):
        s = 0
        self.gdn = [(random_qweight("int4", GDN_IN, D, seed=(s := s + 1)), random_qweight("int4", D, HV * DV, seed=(s := s + 1)))
                    for _ in range(N_GDN)]
        self.att = [(random_qweight("int4", ATT_IN, D, seed=(s := s + 1)), random_qweight("int4", D, QH * DH, seed=(s := s + 1)))
                    for _ in range(N_ATT)]
        self.sh = [(random_qweight("int8", F, D, seed=(s := s + 1)), random_qweight("int8", F, D, seed=(s := s + 1)),
                    random_qweight("int8", D, F, seed=(s := s + 1))) for _ in range(N_GDN + N_ATT)]
        g = torch.Generator(device="cuda").manual_seed(99)
        self.router = [QWeight("fp16", E + 1, D, (torch.randn(E + 1, D, device="cuda", generator=g) * 0.03).half())
                       for _ in range(N_GDN + N_ATT)]
        self.head = random_qweight("int8", VOCAB, D, seed=1000)


def build(B, ctx, W: Weights, gemm8: bool):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(B)
    x = (torch.randn(B, D, device=dev, generator=g) * 0.5).half()
    ygi = torch.empty(B, GDN_IN, device=dev, dtype=torch.float16)
    yai = torch.empty(B, ATT_IN, device=dev, dtype=torch.float16)
    xo = (torch.randn(B, HV * DV, device=dev, generator=g) * 0.5).half()
    yo = torch.empty(B, D, device=dev, dtype=torch.float16)
    hs = torch.empty(B, F, device=dev, dtype=torch.float16)
    yr = torch.empty(B, E + 1, device=dev, dtype=torch.float16)
    yh = torch.empty(B, VOCAB, device=dev, dtype=torch.float16)
    force = gemm8 and B == 8

    def dense():
        for wi, wo in W.gdn:
            lin(x, wi, ygi, force)
            lin(xo, wo, yo, force)
        for wi, wo in W.att:
            lin(x, wi, yai, force)
            lin(xo, wo, yo, force)

    def shared():
        for wg, wu, wd in W.sh:
            if (B <= 8 or MODE == "chunk") and not force:
                for r in range(0, B, 8):
                    gemv(x[r:r + 8], wu, gate=wg, out=hs[r:r + 8])
            else:
                torch.mul(torch.nn.functional.silu(qgemm(x, wg)), qgemm(x, wu), out=hs)
            lin(hs, wd, yo, force)

    def router():
        for wr in W.router:
            lin(x, wr, yr, force)

    def head():
        lin(x, W.head, yh, force)

    parts = dict(dense=dense, shared=shared, router=router, head=head)

    # attention: B streams, `ctx` cached tokens each
    kc = torch.randn(B, KVH, ctx + 8, DH, device=dev, generator=g).half() * 0.3
    vc = torch.randn(B, KVH, ctx + 8, DH, device=dev, generator=g).half() * 0.3
    qg = torch.randn(B, QH * 2 * DH, device=dev, generator=g).half()
    kk = torch.randn(B, KVH * DH, device=dev, generator=g).half()
    vv = torch.randn(B, KVH * DH, device=dev, generator=g).half()
    pos = torch.full((B,), ctx, device=dev, dtype=torch.int32)
    qn = torch.ones(DH, device=dev, dtype=torch.float16)
    inv = (1e7 ** (-torch.arange(0, ROT, 2, device=dev).float() / ROT)).contiguous()
    ao = torch.empty(B, QH * DH, device=dev, dtype=torch.float16)

    def attn():
        for _ in range(N_ATT):  # same cache per layer (10 x B x ctx would not fit at B = 64); bytes are re-read
            attn_decode(qg, kk, vv, pos, kc, vc, qn, qn, inv, out=ao, max_ctx=ctx + 1)

    # GDN: separate state per layer (weights-sized: B * 2 MB each)
    st = [torch.randn(B, HV, DK, DV, device=dev, generator=g) * 0.01 for _ in range(N_GDN)]
    ring = torch.randn(B, KC, QKV, device=dev, generator=g).half()
    cw = (torch.randn(QKV, KC, device=dev, generator=g) * 0.3).half().contiguous()
    alog = torch.zeros(HV, device=dev, dtype=torch.float16)
    dtb = torch.zeros(HV, device=dev, dtype=torch.float16)
    nw = torch.ones(DV, device=dev, dtype=torch.float16)
    steps = torch.full((B,), ctx, device=dev, dtype=torch.int32)
    z = ygi[:, QKV:QKV + HV * DV]
    bb = ygi[:, QKV + HV * DV:QKV + HV * DV + HV]
    aa = ygi[:, QKV + HV * DV + HV:]
    gq = ygi[:, :QKV]
    go = torch.empty(B, HV * DV, device=dev, dtype=torch.float16)
    ygi.normal_(0, 0.3)

    def gdn():
        for s in st:
            gdn_decode(gq, z, aa, bb, steps, ring, s, cw, alog, dtb, nw, out=go)

    parts.update(attn=attn, gdn=gdn)
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", default="1,2,4,8,16,32,64")
    ap.add_argument("--ctx", default="4096")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--max-kv-gb", type=float, default=6.0, help="skip (B, ctx) whose test KV cache exceeds this")
    ap.add_argument("--mode", default="chunk", choices=["chunk", "qgemm"])
    a = ap.parse_args()
    global MODE
    MODE = a.mode
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f"{a.tag}.jsonl")
    with gpu_lock():
        from oops.bench.gpu_wait import wait_gpu_free
        wait_gpu_free(10.0)
        print(f"lock acquired {time.strftime('%T')}", flush=True)
        W = Weights()
        for ctx in map(int, a.ctx.split(",")):
            for B in map(int, a.B.split(",")):
                kv_gb = 2 * B * KVH * (ctx + 8) * DH * 2 / 1e9
                if kv_gb > a.max_kv_gb:
                    print(f"skip B={B} ctx={ctx} (KV {kv_gb:.1f} GB)", flush=True)
                    continue
                rec = dict(B=B, ctx=ctx, mode=MODE, t=time.strftime("%F %T"), guard0=guard_info())
                for gemm8 in ([False, True] if B == 8 else [False]):
                    parts = build(B, ctx, W, gemm8)
                    names = list(parts) if not gemm8 else ["dense", "shared", "router", "head"]
                    graphs = {n: capture(parts[n]) for n in names}
                    t = time_graphs(graphs, a.reps)
                    for n in names:
                        rec[n + ("_gemm" if gemm8 else "")] = t[n]["t"] * 1e6
                    del graphs, parts
                    torch.cuda.empty_cache()
                rec["total_us"] = sum(rec[n] for n in ("dense", "shared", "router", "attn", "gdn", "head"))
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                extra = (f" | B8 via qgemm: dense {rec['dense_gemm']:.0f} shared {rec['shared_gemm']:.0f}"
                         f" head {rec['head_gemm']:.0f}") if B == 8 else ""
                print(f"B={B:3d} ctx={ctx:6d} dense {rec['dense']:7.0f} shared {rec['shared']:6.0f} router "
                      f"{rec['router']:5.0f} attn {rec['attn']:6.0f} gdn {rec['gdn']:6.0f} head {rec['head']:6.0f} | "
                      f"total {rec['total_us']:7.0f} us{extra} | sm {rec['guard0'].get('sm_mhz')}", flush=True)
        print(f"done {time.strftime('%T')}", flush=True)


if __name__ == "__main__":
    main()
