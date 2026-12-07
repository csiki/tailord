#!/usr/bin/env python
"""Per-layer MoE decode time: the FastMoE `moe_gemv` graph path (6 launches) vs the exact v2 path (oops.kernels.moe_v2,
4 launches), Qwen3.6-35B-A3B shape (E 256, f 512, d 2048, top-8 + shared), T = 1..8 verify rows.

Each timed graph holds L distinct layers chained through the residual h (x' = add_rmsnorm(tmp, h) -> MoE -> h),
preceded by h.copy_(h0) (timed alone and subtracted). Old / new graphs are replayed interleaved (ABAB...) so clock
or foreign-load drift hits both. Components: each kernel alone, L instances in one graph (real routing of the
chained run). SOL = (fp16 router (E+1)*d + (union + shared) * expert bytes) / 930 GB/s. Holds the GPU lock.

    .venv/bin/python scripts/bench_moe_v2.py --fmt int4 --T 1,4 --tag dev
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import torch  # noqa: E402
import triton  # noqa: E402

from oops.bench.gpu_lock import gpu_lock  # noqa: E402
from oops.kernels.gemv import gemv  # noqa: E402
from oops.kernels.moe_gemv import combine_kernel, moe_gemv, random_qweight, topk_union_kernel  # noqa: E402
from oops.kernels.moe_mma import combine_rows, moe_mma  # noqa: E402
from oops.kernels.moe_v2 import MoEV2Buffers, moe_down_combine, moe_route, moe_v2_down, moe_v2_step  # noqa: E402
from oops.kernels.norm_rope import add_rmsnorm  # noqa: E402
from oops.kernels.quant import QWeight  # noqa: E402

SOL = 930e9
E, F, D, KTOP = 256, 512, 2048, 8
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "measurements", "moe_v2")


def guard_info():
    try:
        from oops.bench.gpu_guard import GpuGuard
        g = GpuGuard()
        s = g.sample()
        return dict(sm_mhz=s.sm_mhz, mem_mhz=s.mem_mhz, power_w=s.power_w, util=s.util_gpu,
                    foreign=list(s.foreign_pids))
    except Exception as e:  # noqa: BLE001
        return dict(err=repr(e))


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    return g


def time_graphs(graphs: dict, reps: int = 60) -> dict:
    """Interleaved replays; median seconds per replay for each graph."""
    ts = {k: [] for k in graphs}
    for _ in range(reps):
        for k, g in graphs.items():
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            ts[k].append(a.elapsed_time(b) / 1e3)
    out = {}
    for k, v in ts.items():
        v.sort()
        out[k] = dict(t=statistics.median(v), p10=v[len(v) // 10], p90=v[(9 * len(v)) // 10])
    return out


class Layer:
    def __init__(self, fmt, T, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.router = QWeight("fp16", E + 1, D, (torch.randn(E + 1, D, device="cuda", generator=g) * 0.03).half())
        self.gate = random_qweight(fmt, (E + 1) * F, D, seed=seed + 1)
        self.up = random_qweight(fmt, (E + 1) * F, D, seed=seed + 2)
        self.down = random_qweight(fmt, (E + 1) * D, F, seed=seed + 3)
        self.n2 = (1.0 + 0.1 * torch.randn(D, device="cuda", generator=g)).half()
        self.T, self.BB, self.S = T, triton.next_power_of_2(T), 1 + min(T * KTOP, E)
        z = lambda *s, dt=torch.float16: torch.zeros(*s, dtype=dt, device="cuda")  # noqa: E731
        self.lg = z(T, E + 1)
        self.ids = torch.full((self.S,), -1, dtype=torch.int32, device="cuda")
        self.wts = z(self.S, self.BB, dt=torch.float32)
        self.hb = z(self.S, self.BB, F)
        self.yd = z(self.S, self.BB, D)
        self.buf = MoEV2Buffers(E, D, T, "cuda")
        self.eb = (self.gate.nbytes() + self.up.nbytes() + self.down.nbytes()) / (E + 1)

    # ---- old (FastMoE._moe_ops) pieces
    def router_op(self, xn):
        gemv(xn, self.router, out=self.lg)

    def topk_op(self):
        topk_union_kernel[(1,)](self.lg, self.lg.stride(0), self.ids, self.wts, self.T, E, E, self.S, BB=self.BB,
                                EP=256, TOPK=KTOP, SG=True, num_warps=4)

    def up_op(self, xn):
        moe_gemv(xn, 0, self.up, F, self.ids, self.hb, gate=self.gate, B=self.T)

    def down_op(self):
        moe_gemv(self.hb, self.hb.stride(0), self.down, D, self.ids, self.yd, wts=self.wts, B=self.T, role="down")

    def combine_op(self, h):
        combine_kernel[(triton.cdiv(D, 128),)](self.yd, self.ids, h, h, self.T, D, self.S, BB=self.BB,
                                               SP=triton.next_power_of_2(self.S), BLOCK=128, num_warps=4)

    def old(self, tmp, h, xn):
        add_rmsnorm(tmp, h, self.n2, out=xn)
        self.router_op(xn)
        self.topk_op()
        self.up_op(xn)
        self.down_op()
        self.combine_op(h)

    def mma(self, tmp, h, xn, cfg):
        """graph path with the tensor-core expert GEMVs (oops.kernels.moe_mma) + used-slot combine."""
        cfg = cfg or {}
        add_rmsnorm(tmp, h, self.n2, out=xn)
        self.router_op(xn)
        self.topk_op()
        moe_mma(xn, 0, self.up, F, self.ids, self.hb, gate=self.gate, B=self.T, config=cfg.get("up"))
        moe_mma(self.hb, self.hb.stride(0), self.down, D, self.ids, self.yd, wts=self.wts, B=self.T, role="down",
                config=cfg.get("down"))
        if cfg.get("combine", 1):
            combine_rows(self.yd, self.ids, h, h, self.T, D, block=cfg.get("cblock", 256))
        else:
            self.combine_op(h)

    def new(self, tmp, h, xn, cfg):
        cfg = dict(cfg or {})
        if cfg.pop("fuse_norm", False):
            moe_v2_step(xn, h, self.router, self.gate, self.up, self.down, self.lg, self.ids, self.wts, self.hb,
                        self.buf, k=KTOP, f=F, d=D, B=self.T, cfg=cfg, norm=(tmp, self.n2, 1e-6, 1.0))
            return
        add_rmsnorm(tmp, h, self.n2, out=xn)
        moe_v2_step(xn, h, self.router, self.gate, self.up, self.down, self.lg, self.ids, self.wts, self.hb,
                    self.buf, k=KTOP, f=F, d=D, B=self.T, cfg=cfg)


def run_case(fmt, T, corr, L, variants, reps, components):
    layers = [Layer(fmt, T, 1000 * l + 7) for l in range(L)]
    g = torch.Generator(device="cuda").manual_seed(5)
    if corr:
        h0 = (torch.randn(1, D, device="cuda", generator=g) + 0.05 * torch.randn(T, D, device="cuda", generator=g))
        tmp = (torch.randn(1, D, device="cuda", generator=g) + 0.05 * torch.randn(T, D, device="cuda", generator=g))
    else:
        h0, tmp = torch.randn(T, D, device="cuda", generator=g), torch.randn(T, D, device="cuda", generator=g)
    h0, tmp = h0.half().contiguous(), tmp.half().contiguous()
    h, xn = h0.clone(), torch.zeros_like(h0)

    def chain(which, cfg=None):
        def fn():
            h.copy_(h0)
            for Ly in layers:
                if which == "old":
                    Ly.old(tmp, h, xn)
                elif which == "mma":
                    Ly.mma(tmp, h, xn, cfg)
                else:
                    Ly.new(tmp, h, xn, cfg)
        return fn
    graphs = {"copy": capture(lambda: h.copy_(h0)), "old": capture(chain("old"))}
    # union size (old path), outputs for a correctness spot check
    graphs["old"].replay()
    torch.cuda.synchronize()
    out_old = h.clone()
    union = statistics.mean(int((Ly.ids >= 0).sum()) - 1 for Ly in layers)
    for name, cfg in variants.items():
        graphs[name] = capture(chain("mma" if name.startswith("mma") else "new", cfg))
        graphs[name].replay()
        torch.cuda.synchronize()
        dev = ((h.float() - out_old.float()).abs().max() / out_old.float().abs().max()).item()
        if dev > 5e-3:
            print(f"WARNING {name}: rel dev {dev:.2e} vs old")
    info0 = guard_info()
    tt = time_graphs(graphs, reps)
    info1 = guard_info()
    tc = tt.pop("copy")["t"]
    mb = (E + 1) * D * 2 + (union + 1) * layers[0].eb
    sol = mb / SOL
    rec = dict(fmt=fmt, T=T, corr=corr, L=L, union=union, MB=mb / 1e6, sol_us=sol * 1e6, copy_us=tc * 1e6,
               guard0=info0, guard1=info1, ts=time.time())
    for k, v in tt.items():
        per = (v["t"] - tc) / L
        rec[k] = dict(us=per * 1e6, p10=(v["p10"] - tc) / L * 1e6, p90=(v["p90"] - tc) / L * 1e6,
                      pct_sol=100 * sol / per, cfg=variants.get(k))
    if components:
        comp = {"norm": lambda Ly: add_rmsnorm(tmp, h, Ly.n2, out=xn),
                "router": lambda Ly: Ly.router_op(xn), "topk": lambda Ly: Ly.topk_op(),
                "up": lambda Ly: Ly.up_op(xn), "down": lambda Ly: Ly.down_op(),
                "combine": lambda Ly: Ly.combine_op(xn),  # into xn (scratch): no residual drift
                "v2.route": lambda Ly: moe_route(xn, Ly.router, Ly.lg, Ly.ids, Ly.wts, Ly.buf, k=KTOP, w_up=Ly.up,
                                                 w_gate=Ly.gate, hs=Ly.hb[0], f=F),
                "v2n.route": lambda Ly: moe_route(xn, Ly.router, Ly.lg, Ly.ids, Ly.wts, Ly.buf, k=KTOP, w_up=Ly.up,
                                                  w_gate=Ly.gate, hs=Ly.hb[0], f=F, router_cfg={"num_warps": 1},
                                                  norm=(tmp, h, Ly.n2, 1e-6, 1.0, Ly.buf.hnew[:T])),
                "v2.down": lambda Ly: moe_v2_down(Ly.hb, Ly.down, Ly.ids, Ly.wts, xn, xn, Ly.buf, B=T, d=D),
                "v2.up_routed": lambda Ly: moe_gemv(xn, 0, Ly.up, F, Ly.ids[1:], Ly.hb[1:], gate=Ly.gate, B=T),
                "v2.down_combine": lambda Ly: moe_down_combine(Ly.hb, Ly.down, Ly.ids, Ly.wts, xn, xn, Ly.buf,
                                                               B=T, d=D),
                "mma.up": lambda Ly: moe_mma(xn, 0, Ly.up, F, Ly.ids, Ly.hb, gate=Ly.gate, B=T),
                "mma.down": lambda Ly: moe_mma(Ly.hb, Ly.hb.stride(0), Ly.down, D, Ly.ids, Ly.yd, wts=Ly.wts, B=T,
                                               role="down"),
                "mma.combine": lambda Ly: combine_rows(Ly.yd, Ly.ids, xn, xn, T, D)}
        # run the v2 chain once so ids/hb are the routing of the measured graphs
        graphs[next(iter(variants))].replay()
        torch.cuda.synchronize()
        cg = {}
        for k, fn in comp.items():
            cg[k] = capture(lambda fn=fn: [fn(Ly) for Ly in layers])
        ct = time_graphs(cg, max(20, reps // 2))
        rec["components_us"] = {k: v["t"] / L * 1e6 for k, v in ct.items()}
    del graphs, layers
    torch.cuda.empty_cache()
    return rec


DEFAULT_VARIANTS = {
    "v2": {},
    "v2_r1": {"router": {"num_warps": 1}},
    "v2_r1_dold": {"router": {"num_warps": 1}, "down": {"OLD": 1}},
    "v2_r1_dnw2": {"router": {"num_warps": 1}, "down": {"num_warps": 2}},
    "v2_r1_dR2": {"router": {"num_warps": 1}, "down": {"R": 2}},
    "v2_r1_dnw4": {"router": {"num_warps": 1}, "down": {"num_warps": 4}},
    "v2_r1_notree": {"router": {"num_warps": 1}, "down": {"TREE": 0}},
    "v2_r4": {"router": {"num_warps": 4}},
    "v2n": {"fuse_norm": True},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="int4")
    ap.add_argument("--T", default="1,2,3,4,8")
    ap.add_argument("--corr", default="0,1")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--variants", default="", help="JSON {name: cfg} (default: built-in sweep)")
    ap.add_argument("--no-components", action="store_true")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--no-lock", action="store_true", help="(debug only: timings are NOT valid)")
    a = ap.parse_args()
    variants = json.loads(a.variants) if a.variants else DEFAULT_VARIANTS
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f"{a.tag}.jsonl")
    import contextlib
    with (contextlib.nullcontext() if a.no_lock else gpu_lock()):
        if not a.no_lock:  # the previous lock holder may still be freeing its VRAM after releasing the lock
            from oops.bench.gpu_wait import wait_gpu_free
            wait_gpu_free(6.0)
        print(f"lock acquired {time.strftime('%T')}", flush=True)
        for fmt in a.fmt.split(","):
            for T in map(int, a.T.split(",")):
                for corr in map(int, a.corr.split(",")):
                    if T == 1 and corr:
                        continue
                    rec = run_case(fmt, T, corr, a.L, variants, a.reps, not a.no_components)
                    rec["valid"] = not a.no_lock
                    with open(path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    best = min((k for k in variants), key=lambda k: rec[k]["us"])
                    print(f"{fmt} T={T} corr={corr} union={rec['union']:.1f} SOL {rec['sol_us']:.1f}us | old "
                          f"{rec['old']['us']:.1f} ({rec['old']['pct_sol']:.0f}%) | " +
                          " ".join(f"{k} {rec[k]['us']:.1f}" for k in variants) +
                          f" | best {best} {rec[best]['pct_sol']:.0f}% | sm {rec['guard0'].get('sm_mhz')} "
                          f"foreign {rec['guard0'].get('foreign')}", flush=True)
                    if "components_us" in rec:
                        print("   components " + " ".join(f"{k} {v:.2f}" for k, v in rec["components_us"].items()),
                              flush=True)
        print(f"done {time.strftime('%T')}", flush=True)


if __name__ == "__main__":
    main()
