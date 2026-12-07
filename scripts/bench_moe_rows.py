#!/usr/bin/env python
"""X2a (plan/THROUGHPUT_NEXT.md): MoE expert cost for R independent rows (multi-stream batched decode), 35B shape
(E 256, f 512, d 2048, top-8 + shared expert), int4 experts.

Two layouts of the same routing:
  dense  today's verify path: one slot per union expert, every slot computes all R rows (B = R <= 8), zero weight
         for rows that did not pick it (moe_mma with shared x).
  sparse one slot per (expert, chunk of <= 8 rows that picked it): rows gathered per slot (x_slot_stride), the tensor-
         core grouped GEMV of moe_mma at B = 8, then an index_add of the weighted slot outputs into the R rows. Works
         for any R; compute grows with R * 8, not with union * R.
Routing is generated on the host (independent rows: per-row random logits, optional per-expert popularity skew), top-8
gates renormalised over the top-8, shared expert = one more slot for all rows (int4 here; the real one is int8).
Timed: gather + up + down + combine (routing kernels excluded; they are per-row and small). L distinct layers in one
CUDA graph (weights >> 6 MB L2), per-layer time = replay / L, median of interleaved replays. Holds the GPU lock.

    .venv/bin/python scripts/bench_moe_rows.py --R 1,2,4,8,16,32,64 --skew 0,1 --tag x2a
    .venv/bin/python scripts/bench_moe_rows.py --check            # sparse vs dense outputs (R <= 8), no lock needed
"""
from __future__ import annotations

import argparse
import contextlib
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
from oops.kernels.moe_gemv import random_qweight  # noqa: E402
from oops.kernels.moe_mma import combine_rows, moe_mma  # noqa: E402

SOL = 930e9
E, F, D, KTOP, CH = 256, 512, 2048, 8, 8
UPCFG: dict | None = None  # --up-cfg (engine default since 11-05: {"V": 8}, fast_moe.DEFAULT_MMA)
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "measurements", "moe_rows")


def make_routing(R: int, skew: float, seed: int):
    """Per-row top-8 experts + gates (renormalised top-8 softmax) and a shared-expert gate. Returns (sel [R, 8] long,
    gw [R, 8] fp32, sg [R] fp32)."""
    g = torch.Generator().manual_seed(seed)
    pop = torch.randn(E, generator=g) * skew  # per-expert popularity (log-odds), same for all rows
    lg = torch.randn(R, E, generator=g) + pop
    top, sel = lg.softmax(-1).topk(KTOP, -1)
    gw = top / top.sum(-1, keepdim=True)
    sg = torch.sigmoid(torch.randn(R, generator=g))
    return sel, gw, sg


FMT = "int4"


class Layer:
    def __init__(self, seed: int):
        self.gate = random_qweight(FMT, (E + 1) * F, D, seed=seed + 1)
        self.up = random_qweight(FMT, (E + 1) * F, D, seed=seed + 2)
        self.down = random_qweight(FMT, (E + 1) * D, F, seed=seed + 3)
        self.eb = (self.gate.nbytes() + self.up.nbytes() + self.down.nbytes()) / (E + 1)


class Dense:
    """Today's verify layout (R <= 8): union slots x all rows."""

    def __init__(self, R, sel, gw, sg, dev="cuda"):
        assert R <= 8
        experts = sorted(set(sel.flatten().tolist()))
        S = 1 + len(experts)
        ids = torch.tensor([E] + experts, dtype=torch.int32)
        wts = torch.zeros(S, 8)
        wts[0, :R] = sg
        pos = {e: i + 1 for i, e in enumerate(experts)}
        for r in range(R):
            for j in range(KTOP):
                wts[pos[int(sel[r, j])], r] = gw[r, j]
        self.R, self.S, self.union = R, S, len(experts)
        self.ids, self.wts = ids.to(dev), wts.to(dev)
        self.hb = torch.zeros(S, 8, F, dtype=torch.float16, device=dev)
        self.yd = torch.zeros(S, 8, D, dtype=torch.float16, device=dev)

    def run(self, L: Layer, xn, h):
        moe_mma(xn, 0, L.up, F, self.ids, self.hb, gate=L.gate, B=self.R, config=UPCFG)
        moe_mma(self.hb, self.hb.stride(0), L.down, D, self.ids, self.yd, wts=self.wts, B=self.R, role="down")
        combine_rows(self.yd, self.ids, h, h, self.R, D)


class Sparse:
    """Multi-stream layout: one slot per (expert, <= 8 rows that picked it)."""

    def __init__(self, R, sel, gw, sg, dev="cuda"):
        rows = {}
        for r in range(R):
            for j in range(KTOP):
                rows.setdefault(int(sel[r, j]), []).append((r, float(gw[r, j])))
        rows[E] = [(r, float(sg[r])) for r in range(R)]  # shared expert
        ids, ridx, w = [], [], []
        for e in sorted(rows):
            lst = rows[e]
            for c in range(0, len(lst), CH):
                ch = lst[c:c + CH]
                ids.append(e)
                ridx.append([r for r, _ in ch] + [-1] * (CH - len(ch)))
                w.append([x for _, x in ch] + [0.0] * (CH - len(ch)))
        self.R, self.S, self.union = R, len(ids), len(rows) - 1
        self.ids = torch.tensor(ids, dtype=torch.int32, device=dev)
        ridx = torch.tensor(ridx, dtype=torch.long)
        self.valid = (ridx >= 0).flatten().to(dev)
        self.gidx = ridx.clamp(min=0).flatten().to(dev)          # gather rows (pads read row 0, weight 0)
        self.sidx = ridx.flatten()[ridx.flatten() >= 0].to(dev)  # scatter targets of the valid (slot, j)
        self.vpos = torch.nonzero(self.valid).flatten()
        self.wts = torch.tensor(w, dtype=torch.float32, device=dev)
        self.xs = torch.zeros(self.S * CH, D, dtype=torch.float16, device=dev)
        self.hb = torch.zeros(self.S, CH, F, dtype=torch.float16, device=dev)
        self.yd = torch.zeros(self.S, CH, D, dtype=torch.float16, device=dev)
        self.acc = torch.zeros(R, D, dtype=torch.float32, device=dev)

    def run(self, L: Layer, xn, h):
        torch.index_select(xn, 0, self.gidx, out=self.xs)
        xs = self.xs.view(self.S, CH, D)
        moe_mma(xs, xs.stride(0), L.up, F, self.ids, self.hb, gate=L.gate, B=CH, config=UPCFG)
        moe_mma(self.hb, self.hb.stride(0), L.down, D, self.ids, self.yd, wts=self.wts, B=CH, role="down")
        self.acc.copy_(h)
        self.acc.index_add_(0, self.sidx, self.yd.view(-1, D)[self.vpos].float())
        h.copy_(self.acc)


def check():
    L = Layer(0)
    worst = 0.0
    for R in (1, 2, 4, 8):
        for skew in (0.0, 1.0):
            sel, gw, sg = make_routing(R, skew, 7 + R)
            g = torch.Generator(device="cuda").manual_seed(R)
            xn = torch.randn(R, D, device="cuda", generator=g).half()
            h0 = torch.randn(R, D, device="cuda", generator=g).half()
            hd, hs = h0.clone(), h0.clone()
            Dense(R, sel, gw, sg).run(L, xn, hd)
            Sparse(R, sel, gw, sg).run(L, xn, hs)
            err = ((hd.float() - hs.float()).abs().max() / (hd.float() - h0.float()).abs().max()).item()
            worst = max(worst, err)
            print(f"check R={R} skew={skew}: max |dense - sparse| / max |delta| = {err:.2e}", flush=True)
    ok = worst < 2e-2
    print("CHECK", "OK" if ok else "FAIL", f"(worst {worst:.2e})")
    return ok


def run_case(R, skew, Ls, reps):
    sel, gw, sg = make_routing(R, skew, 1000 + R)
    g = torch.Generator(device="cuda").manual_seed(R)
    xn = torch.randn(R, D, device="cuda", generator=g).half()
    h = torch.randn(R, D, device="cuda", generator=g).half()
    sp = Sparse(R, sel, gw, sg)
    graphs = {"sparse": capture(lambda: [sp.run(L, xn, h) for L in Ls])}
    dn = None
    if R <= 8:
        dn = Dense(R, sel, gw, sg)
        graphs["dense"] = capture(lambda: [dn.run(L, xn, h) for L in Ls])
    g0 = guard_info()
    t = time_graphs(graphs, reps)
    eb = Ls[0].eb
    sol_us = (sp.union + 1) * eb / SOL * 1e6
    rec = dict(R=R, skew=skew, union=sp.union, slots=sp.S, expert_mb=eb / 1e6, sol_us=sol_us, guard0=g0,
               t=time.strftime("%F %T"))
    rec.update(E=E, F=F, D=D, K=KTOP, fmt=FMT)
    for k, v in t.items():
        us = v["t"] / len(Ls) * 1e6
        rec[k] = dict(us=us, pct_sol=100 * sol_us / us, p10=v["p10"] / len(Ls) * 1e6, p90=v["p90"] / len(Ls) * 1e6)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", default="1,2,4,8,16,32,64")
    ap.add_argument("--skew", default="0,1")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--up-cfg", default=None, help='moe_mma config for the up GEMV, JSON, e.g. \'{"V": 8}\'')
    ap.add_argument("--no-lock", action="store_true", help="(debug only: timings are NOT valid)")
    ap.add_argument("--shape", default=None, help='HWOPT: "E,F,D,K,fmt" (default 256,512,2048,8,int4 = the 35B)')
    a = ap.parse_args()
    global UPCFG, E, F, D, KTOP, FMT
    if a.shape:
        e_, f_, d_, k_, FMT = a.shape.split(",")
        E, F, D, KTOP = int(e_), int(f_), int(d_), int(k_)
    UPCFG = json.loads(a.up_cfg) if a.up_cfg else None
    if a.check:
        sys.exit(0 if check() else 1)
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f"{a.tag}.jsonl")
    with (contextlib.nullcontext() if a.no_lock else gpu_lock()):
        if not a.no_lock:
            from oops.bench.gpu_wait import wait_gpu_free
            wait_gpu_free(6.0)
        print(f"lock acquired {time.strftime('%T')}", flush=True)
        if not check():
            sys.exit(1)
        Ls = [Layer(10 * i) for i in range(a.L)]
        for skew in map(float, a.skew.split(",")):
            for R in map(int, a.R.split(",")):
                rec = run_case(R, skew, Ls, a.reps)
                rec["valid"] = not a.no_lock
                rec["up_cfg"] = UPCFG
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                s = rec["sparse"]
                d = f" | dense {rec['dense']['us']:.1f} us ({rec['dense']['pct_sol']:.0f}%)" if "dense" in rec else ""
                print(f"R={R:3d} skew={skew} union={rec['union']:3d} slots={rec['slots']:3d} SOL {rec['sol_us']:.1f} us"
                      f" | sparse {s['us']:.1f} us ({s['pct_sol']:.0f}%) = {s['us'] / R:.1f} us/row{d}"
                      f" | sm {rec['guard0'].get('sm_mhz')}", flush=True)
        print(f"done {time.strftime('%T')}", flush=True)


if __name__ == "__main__":
    main()
