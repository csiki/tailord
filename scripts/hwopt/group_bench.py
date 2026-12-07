"""Timing-faithful multi-group decode cycle (runtime gap 1, 2026-11-21): ParScale streams (P) x PLT loops (K) on the
real fast runner's kernels, for random-weight designs (numerics irrelevant, shapes / traffic / launches exact).

One cycle = embed -> L layers on R = P*K*T rows -> aggregate the P last-stage streams -> the runner's own LM head,
verify, MTP draft chain (unchanged, T rows). Per layer:
  weight GEMMs   one pass over R rows (R <= 8: the runner's fused GEMV; R > 8: --gemm, default the best of
                 gemv / rows_gemm / w8a8 per cycle, the epilogues as extra kernels when not fused)
  mixer state    Gs state groups, Rg rows each, folded into the head dimension of the runner's attention / GDN
                 kernels (heads x Gs, one launch per <= 8-row chunk):
                   --mode plt    Gs = P,   Rg = K*T  (loops share KV / GDN state, the v2 model's assumption)
                   --mode indep  Gs = P*K, Rg = T    (every loop stage its own KV / state)
  MoE FFN        R <= 8: the runner's MoE ops; R > 8: chunks of 8 rows through the same ops (today's runner)
Output: one JSON line per run (step_ms, per-op us) -> data/hwopt/rt/group/<label>.jsonl

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/hwopt/group_bench.py --model models/hwopt/rt/mid_al2 --P 2 --K 2 --k 3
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
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/hwopt/rt/group"


class Folded:
    """Mixer state of one layer for Gs groups, heads folded: KV [1, KVH*Gs, ctx, D], GDN S [2, HV*Gs, DK, DV]."""

    def __init__(self, fm, L, Gs: int):
        import torch
        from oops.kernels import step as K
        from oops.model.fast import RING_SLOTS, T_MAX
        m, dev = L.mixer, fm.dev
        self.kind, self.Gs = L.kind, Gs
        if L.kind == "attn":
            self.kc = torch.zeros(1, m.n_kv * Gs, fm.max_len, m.d_h, dtype=torch.float16, device=dev)
            self.vc = torch.zeros_like(self.kc)
            self.ws = K.AttnStepWorkspace(T_MAX, m.n_h * Gs, m.d_h, K.attn_nsplit(fm.max_len, m.n_kv * Gs), dev)
            self.qnw, self.knw = L.qnw, L.knw
            self.nq, self.nkv, self.nz = 2 * m.n_h * m.d_h, m.n_kv * m.d_h, m.n_h * m.d_h
        else:
            self.ring = torch.zeros(RING_SLOTS, m.conv_dim * Gs, dtype=torch.float16, device=dev)
            self.S = torch.zeros(2, m.n_v * Gs, m.d_k, m.d_v, dtype=torch.float32, device=dev)
            self.pr = torch.zeros(K.PR_SLOTS, K.pr_width(m.n_k * Gs, m.n_v * Gs, m.d_k, m.d_v), dtype=torch.float32,
                                  device=dev)
            self.ws = K.GdnStepWorkspace(m.n_v * Gs, m.d_v, dev, T=T_MAX)
            self.cw = L.cw.repeat(Gs, 1).contiguous()
            self.alog, self.dtb = L.alog.repeat(Gs).contiguous(), L.dtb.repeat(Gs).contiguous()
            self.nw = L.nw if L.nw.numel() == m.d_v else L.nw.repeat(Gs).contiguous()
            self.nqkv, self.nz, self.nv = m.conv_dim, m.n_v * m.d_v, m.n_v
            self.HK, self.HV, self.DK, self.DV = m.n_k * Gs, m.n_v * Gs, m.d_k, m.d_v


def build(fm, P: int, K: int, kv: int, mode: str, gemm: str):
    """The grouped cycle program (list of StepOp), its buffers kept alive on fm._grp."""
    import torch
    from oops.model import fast as FM
    from oops.model.fast import StepOp, T_MAX
    from oops.model.fast import R as REG
    T = kv + 1
    R = P * K * T
    Gs, Rg = (P, K * T) if mode == "plt" else (P * K, T)
    d, dev = fm.spec.d_model, fm.dev
    nL = len(fm.layers)
    if not hasattr(fm, "_fold") or fm._fold[0] != (Gs,):
        fm._fold = ((Gs,), [Folded(fm, L, Gs) for L in fm.layers])
    folds = fm._fold[1]
    z = lambda *sh, dt=torch.float16: torch.zeros(*sh, dtype=dt, device=dev)  # noqa: E731
    win = max(L.w_in.N for L in fm.layers)
    wout = max(f.nz for f in folds)
    fup = max((L.w_up.N for L in fm.layers if getattr(L, "w_up", None) is not None and getattr(L, "ffn_kind", None) != "moe"),
              default=1)
    hg, X, O, A = z(R, d), z(R * win), z(R * wout), z(R, fup)
    hn, ffo = z(R, d), z(R, 2 * fup)
    fm._grp = (hg, X, O, A, hn, ffo)
    c, eps, off = REG.call, fm.cfg.eps, fm.cfg.norm_offset
    is_moe = hasattr(fm, "_moe_ops")

    def gemv_op(name, x, qw, out, layer, gate=None, norm_w=None, residual=None):
        """R rows through one weight: the runner's fused GEMV (R <= 8 or gemm='gemv'), else rows_gemm / w8a8 with
        a fused epilogue (residual add, SwiGLU over the repacked [up; gate] weight) and one rmsnorm kernel before."""
        if R <= T_MAX or gemm == "gemv":
            return [fm._gemv(name, "gemv", x, qw, out, layer, gate=gate, norm_w=norm_w, residual=residual)]
        from oops.kernels.rows_gemm import rows_gemm, rows_gemm_w8a8
        f = rows_gemm if gemm == "rows_gemm" else rows_gemm_w8a8
        ops = []
        xin = x
        if norm_w is not None:
            from oops.kernels.norm_rope import add_rmsnorm
            zb = fm._grp_zero.setdefault(x.shape, torch.zeros_like(x))
            ops.append(StepOp(name + ".norm", "misc", lambda: add_rmsnorm(zb, x, norm_w, out=hn[:, :x.shape[1]], eps=eps,
                                                                         offset=off), layer=layer))
            xin = hn[:, :x.shape[1]]
        if gate is not None:          # SwiGLU over the repacked [up; gate] weight, fused epilogue (one GEMM, no act kernel)
            cat, scat = L_cat(qw, gate)
            ops.append(StepOp(name, "gemv", lambda: f(xin, cat, scat, out=out, glu=True), layer=layer))
        elif residual is not None:    # residual add fused into the epilogue (in place on the residual stream)
            ops.append(StepOp(name, "gemv", lambda: f(xin, qw.data, qw.scale, out=out, residual=out), layer=layer))
        else:
            ops.append(StepOp(name, "gemv", lambda: f(xin, qw.data, qw.scale, out=out), layer=layer))
        return ops

    fm._grp_cat = getattr(fm, "_grp_cat", {})
    fm._grp_zero = {}
    # token ids are irrelevant (random weights). All R rows are (re)written each cycle: a real PLT shifts stage l's
    # output into stage l+1's rows; carrying the residual in place over cycles grows without bound (NaN after ~12 cycles)
    # distinct ids per row: identical rows would route every MoE row to the same experts (union = k)
    idx = torch.randint(0, fm.emb.shape[0], (R,), generator=torch.Generator().manual_seed(R)).to(dev)
    fm._grp = fm._grp + (idx,)
    ops = [StepOp("embed", "embed", lambda: torch.index_select(fm.emb, 0, idx, out=hg), lambda ctx: 2.0 * R * d)]
    chunks = [(a, min(a + T_MAX, Rg)) for a in range(0, Rg, T_MAX)]
    for i, (L, fl) in enumerate(zip(fm.layers, folds)):
        Nin = L.w_in.N
        Xr = X[:R * Nin].view(R, Nin)
        Xm = X[:R * Nin].view(Rg, Gs * Nin)
        ops += gemv_op(f"L{i}.in_proj", hg, L.w_in, Xr, i, norm_w=L.n1)
        Om = O[:R * fl.nz].view(Rg, Gs * fl.nz)
        for (a, b) in chunks:
            xm, om_ = Xm[a:b], Om[a:b]
            if fl.kind == "attn":
                nq, nkv = fl.nq * Gs, fl.nkv * Gs
                ops.append(StepOp(f"L{i}.attn", "attn", lambda xm=xm, om_=om_, fl=fl, nq=nq, nkv=nkv: c(
                    "attn_step", xm[:, :nq], xm[:, nq:nq + nkv], xm[:, nq + nkv:nq + 2 * nkv], fm.pos, fl.kc, fl.vc,
                    fl.qnw, fl.knw, fm.inv_freq, out=om_, ws=fl.ws, eps=eps, norm_offset=off, **fm.attn_cfg), layer=i))
            else:
                a0, a1, a2 = fl.nqkv * Gs, (fl.nqkv + fl.nz) * Gs, (fl.nqkv + fl.nz + fl.nv) * Gs
                a3 = a2 + fl.nv * Gs
                ops.append(StepOp(f"L{i}.gdn", "gdn", lambda xm=xm, om_=om_, fl=fl, a0=a0, a1=a1, a2=a2, a3=a3: c(
                    "gdn_replay", xm[:, :a0], xm[:, a0:a1], xm[:, a2:a3], xm[:, a1:a2], fm.pos, fm.rep, fl.ring, fl.pr,
                    fl.S, fl.cw, fl.alog, fl.dtb, fl.nw, out=om_, ws=fl.ws, HK=fl.HK, HV=fl.HV, DK=fl.DK, DV=fl.DV,
                    eps=eps), layer=i))
        Or = O[:R * fl.nz].view(R, fl.nz)
        if is_moe and getattr(L, "ffn_kind", None) == "moe":
            ops += gemv_op(f"L{i}.out_proj", Or, L.w_out, fm.tmp[:min(R, T_MAX)] if R <= T_MAX else hn, i)
            if R <= T_MAX:
                ops += fm._moe_ops(i, L, hg, R)
            else:
                for a in range(0, R, T_MAX):
                    b = min(a + T_MAX, R)
                    ops.append(StepOp(f"L{i}.chunk", "misc", lambda a=a, b=b: (fm.h[:b - a].copy_(hg[a:b]),
                                                                              fm.tmp[:b - a].copy_(hn[a:b])), layer=i))
                    ops += fm._moe_ops(i, L, fm.h[:b - a], b - a)
                    ops.append(StepOp(f"L{i}.unchunk", "misc", lambda a=a, b=b: hg[a:b].copy_(fm.h[:b - a]), layer=i))
        else:
            ops += gemv_op(f"L{i}.out_proj", Or, L.w_out, hg, i, residual=hg)
            ops += gemv_op(f"L{i}.gate_up", hg, L.w_up, A[:, :L.w_up.N], i, gate=L.w_gate, norm_w=L.n2)
            ops += gemv_op(f"L{i}.down", A[:, :L.w_up.N], L.w_down, hg, i, residual=hg)
    ops.append(StepOp("aggregate", "misc", lambda: torch.sum(hg[:P * T].view(P, T, d), 0, out=fm.h[:T]), layer=nL))
    tail = fm.program_spec(kv, kv)
    j = max(n for n, o in enumerate(tail) if o.name.startswith("L") and (o.layer or 0) < nL)
    return ops + tail[j + 1:]


def L_cat(up, gate):
    """[up; gate] int8 weight + scales in one tensor; up / gate become row views of it (load-time repack, no extra VRAM)."""
    import torch
    c = getattr(up, "_cat", None)
    if c is None or c[0].data_ptr() != up.data.data_ptr():
        n = up.N
        cat = torch.cat([up.data, gate.data], 0).contiguous()
        scat = torch.cat([up.scale.float(), gate.scale.float()], 0).contiguous()
        up.data, gate.data = cat[:n], cat[n:]
        up.scale, gate.scale = scat[:n].to(up.scale.dtype), scat[n:].to(gate.scale.dtype)
        c = up._cat = (cat, scat)
        torch.cuda.empty_cache()
    return c


def _cat(qw, gate):
    import torch
    from types import SimpleNamespace
    return SimpleNamespace(data=torch.cat([qw.data, gate.data], 0).contiguous(),
                           scale=torch.cat([qw.scale, gate.scale], 0).contiguous())


def reset(fm, ctx):
    fm.pos.fill_(ctx)
    fm.mpos.fill_(ctx)
    fm.rep.fill_(1)
    fm.acc.zero_()
    fm.nout.zero_()


def time_prog(fm, prog, ctx, reps=200, chunk=10):
    """(step ms, per-op us): CUDA graph replays timed with events; per-op times from a second graph with an
    external timing event between ops."""
    import torch
    reset(fm, ctx)
    for _ in range(2):
        for op in prog:
            op.fn()
    torch.cuda.synchronize()
    reset(fm, ctx)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for op in prog:
            op.fn()
    ev = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(len(prog) + 1)]
    gi = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gi):
        ev[0].record()
        for n, op in enumerate(prog):
            op.fn()
            ev[n + 1].record()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    tot, n = 0.0, 0
    for r in range(reps // chunk + 1):
        reset(fm, ctx)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(chunk):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        if r:                     # first chunk = warm-up
            tot += e0.elapsed_time(e1)
            n += chunk
    per = {}
    for r in range(5):
        reset(fm, ctx)
        gi.replay()
        torch.cuda.synchronize()
        for k, op in enumerate(prog):
            per.setdefault(f"{k}:{op.name}", []).append(ev[k].elapsed_time(ev[k + 1]) * 1e3)
    import numpy as np
    return tot / n, {k: float(np.median(v)) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--grid", default="1,1;1,2;2,1;2,2", help="P,K pairs ';'-separated")
    ap.add_argument("--ks", default="0,3", help="drafts per cycle (0 = plain)")
    ap.add_argument("--modes", default="plt")
    ap.add_argument("--gemm", default="auto", help="auto | gemv | rows_gemm | w8a8 (rows > 8)")
    ap.add_argument("--precision", default="int8")
    ap.add_argument("--moe-fmt", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--no-lock", action="store_true", help="dev runs (A6000 / no timing)")
    ap.add_argument("--tune", action="store_true", help="tune GEMV configs of R <= 8 programs first (as bench_fast)")
    a = ap.parse_args()
    import contextlib
    import torch
    from oops.bench.gpu_lock import gpu_lock
    from oops.model.fast_moe import load_fast
    OUT.mkdir(parents=True, exist_ok=True)
    cm = contextlib.nullcontext() if a.no_lock else gpu_lock()
    with cm, torch.no_grad():
        if not a.no_lock:
            from oops.bench.gpu_wait import wait_gpu_free
            wait_gpu_free(0.0)
        kw = dict(moe_fmt=a.moe_fmt) if a.moe_fmt else {}
        # draft head as the runner / GPU·viz capture use it: ranked 16k + 8k-context ids (not the full vocabulary)
        fm = load_fast(Path(a.model), precision=a.precision, max_len=a.ctx + 256, qckpt=None, **kw,
                       draft_rank=ROOT / "data/tuning/draft_vocab_qwen35.txt", draft_vocab=98304)
        fm.build(graphs=False)
        res = []
        for pk in a.grid.split(";"):
            P, K = (int(x) for x in pk.split(","))
            for kv in (int(x) for x in a.ks.split(",")):
                for mode in a.modes.split(","):
                    if P * K == 1 and mode != a.modes.split(",")[0]:
                        continue
                    R = P * K * (kv + 1)
                    cands = ["gemv"] if R <= 8 else (["gemv", "rows_gemm", "w8a8"] if a.gemm == "auto" else [a.gemm])
                    best = None
                    for gm in cands:
                        try:
                            prog = build(fm, P, K, kv, mode, gm)
                            if a.tune and R <= 8:   # GEMV configs per (shape, B) as deployment tunes them (fast_gemv.json)
                                fm.programs = {"grp": prog}
                                fm.tune(log=lambda *x, **y: None)
                                prog = build(fm, P, K, kv, mode, gm)
                            st, per = time_prog(fm, prog, a.ctx)
                        except Exception as e:  # noqa: BLE001
                            print(f"P{P} K{K} k{kv} {mode} {gm}: failed {e!r}"[:300], flush=True)
                            continue
                        print(f"P{P} K{K} k{kv} {mode:5s} R={R:3d} {gm:9s} step {st:.3f} ms", flush=True)
                        if best is None or st < best[0]:
                            best = (st, per, gm)
                        del prog
                        torch.cuda.empty_cache()
                    if best:
                        res.append(dict(label=a.label, model=str(Path(a.model).resolve()), ctx=a.ctx, P=P, K=K, k=kv, mode=mode,
                                        R=R, gemm=best[2], step_ms=best[0], ops=best[1], t=time.time()))
        with open(OUT / f"{a.label}.jsonl", "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
