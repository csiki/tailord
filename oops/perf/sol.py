"""Speed-of-light (SOL) model from measured constants (hw/3090ti/constants.yaml).

Per node:  t_SOL = max( DRAM bytes / BW(par),  activation bytes / L2 BW,  FLOPs / peak[mma] )
  BW(par)  measured DRAM read BW scaled by the BW-vs-concurrent-CTAs curve (dram_vs_ctas run),
           par = CTAs the node can keep streaming (opgraph.Node.par).
  Activations stay in L2 if the node's activation footprint fits in L2, else they count as DRAM traffic.
Per step:
  t_roofline   sum of per-node max(bytes / peak BW, FLOPs / peak)  -- the SOL used for gates (PLAN §0)
  t_sol        same with the CTA-limited BW per node (what a one-kernel-per-node schedule could reach)
  t_sync       one grid barrier per node (persistent megakernel), reported separately
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from ..ir.archspec import ArchSpec
from ..ir.opgraph import OpGraph, Step, lower, vram_breakdown

HW_DIR = Path(__file__).resolve().parents[2] / "hw" / "3090ti"


@dataclass
class HW:
    bw_read: float                  # B/s
    bw_write: float
    l2_bw: float
    l2_bytes: float
    peaks: dict                     # mma key -> FLOP/s
    cta_curve: list = field(default_factory=list)  # [(ctas, B/s)]
    barrier_s: float = 0.57e-6
    graph_launch_s: float = 0.63e-6
    vram_bytes: float = 24 * 2 ** 30
    name: str = "rtx3090ti"

    def bw_frac(self, ctas: int) -> float:
        """Fraction of peak DRAM BW reachable with `ctas` concurrently streaming CTAs (log-linear interp)."""
        if not self.cta_curve:
            return 1.0
        xs = [c for c, _ in self.cta_curve]
        top = max(b for _, b in self.cta_curve)
        if ctas >= xs[-1]:
            return 1.0
        if ctas <= xs[0]:
            return self.cta_curve[0][1] / top * ctas / xs[0]
        j = bisect.bisect_right(xs, ctas)
        (x0, y0), (x1, y1) = self.cta_curve[j - 1], self.cta_curve[j]
        w = (math.log(ctas) - math.log(x0)) / (math.log(x1) - math.log(x0))
        return (y0 + w * (y1 - y0)) / top


def _v(x):
    return x["value"] if isinstance(x, dict) else x


@lru_cache(maxsize=4)
def load_hw(constants: str | Path = HW_DIR / "constants.yaml",
            ctas_constants: str | Path = HW_DIR / "dram_vs_ctas_run" / "constants.yaml") -> HW:
    c = yaml.safe_load(open(constants))
    peaks = {k: _v(v) * 1e12 for k, v in c["mma_tflops"].items()}
    peaks["fp32_ffma"] = _v(c["ffma_tflops"]["fp32"]) * 1e12
    curve = []
    p = Path(ctas_constants)
    if p.exists():
        cc = yaml.safe_load(open(p))
        curve = sorted((int(k), float(v) * 1e9) for k, v in cc["dram"]["read_gbps_by_ctas"].items())
    return HW(bw_read=_v(c["dram"]["read_gbps"]) * 1e9, bw_write=_v(c["dram"]["write_gbps"]) * 1e9,
              l2_bw=_v(c["l2"]["read_gbps"]) * 1e9, l2_bytes=c["meta"]["env"]["l2_bytes"], peaks=peaks,
              cta_curve=curve, barrier_s=_v(c["grid_barrier_us"][84]) * 1e-6,
              graph_launch_s=_v(c["launch_us"]["triton_noop_graph"]) * 1e-6)


def node_times(n, hw: HW, fp16_acc: bool = False, cta_limited: bool = True) -> dict:
    act = n.a_read + n.a_write
    act_in_l2 = act <= hw.l2_bytes
    frac = hw.bw_frac(n.par) if cta_limited else 1.0
    rd = n.dram_read + (0 if act_in_l2 else n.a_read)
    wr = n.dram_write + (0 if act_in_l2 else n.a_write)
    t_mem = rd / (hw.bw_read * frac) + wr / (hw.bw_write * frac)
    t_l2 = act / hw.l2_bw if act_in_l2 else 0.0
    mma = n.mma
    if fp16_acc and mma in ("bf16_acc32", "fp16_acc32"):
        mma = "fp16_acc16"
    t_cmp = n.flops / hw.peaks[mma]
    t = max(t_mem, t_l2, t_cmp)
    bound = "dram" if t == t_mem else ("l2" if t == t_l2 else "compute")
    return {"t_mem": t_mem, "t_l2": t_l2, "t_compute": t_cmp, "t": t, "bound": bound, "bw_frac": frac}


def timeline(g: OpGraph, hw: HW | None = None, fp16_acc: bool = False):
    """pandas DataFrame, one row per node: bytes by level, FLOPs, times, bound label."""
    import pandas as pd

    hw = hw or load_hw()
    rows = []
    for n in g.nodes:
        t = node_times(n, hw, fp16_acc)
        t_rf = node_times(n, hw, fp16_acc, cta_limited=False)["t"]
        rows.append({"name": n.name, "layer": n.layer, "op": n.op, "kind": n.kind, "class": n.tensor_class,
                     "w_bits": n.w_bits, "mma": n.mma, "flops": n.flops, "w_bytes": n.w_bytes,
                     "cache_read": n.c_read, "cache_write": n.c_write, "act_bytes": n.a_read + n.a_write,
                     "ctas": n.par, "bw_frac": t["bw_frac"], "t_mem_us": t["t_mem"] * 1e6,
                     "t_compute_us": t["t_compute"] * 1e6, "t_us": t["t"] * 1e6, "t_roofline_us": t_rf * 1e6,
                     "bound": t["bound"]})
    return pd.DataFrame(rows)


@dataclass
class StepTime:
    t_roofline: float
    t_sol: float
    t_sync: float
    flops: float
    dram_bytes: float
    n_nodes: int
    bound_share: dict


def step_time(g: OpGraph, hw: HW | None = None, fp16_acc: bool = False) -> StepTime:
    hw = hw or load_hw()
    t_rf = t_sol = 0.0
    share: dict[str, float] = {}
    for n in g.nodes:
        a = node_times(n, hw, fp16_acc)
        t_sol += a["t"]
        t_rf += node_times(n, hw, fp16_acc, cta_limited=False)["t"]
        share[a["bound"]] = share.get(a["bound"], 0) + a["t"]
    return StepTime(t_rf, t_sol, len(g.nodes) * hw.barrier_s, g.total("flops"),
                    g.total("dram_read") + g.total("dram_write"), len(g.nodes),
                    {k: v / t_sol for k, v in share.items()})


def mtp_tau(k: int, accept: float) -> float:
    """Expected tokens per verify cycle with k chained drafts, i.i.d. per-draft acceptance `accept`."""
    return sum(accept ** i for i in range(k + 1))


def decode_tok_s(spec: ArchSpec, ctx: int = 4096, batch: int = 1, hw: HW | None = None, fp16_acc: bool = False,
                 mtp_k: int = 0, mtp_accept: float = 0.85, tau: float | None = None, which: str = "t_roofline"):
    """Decode throughput (tokens/s summed over the batch) at SOL. With mtp_k > 0: verify k+1 + k drafts."""
    hw = hw or load_hw()
    if not mtp_k:
        st = step_time(lower(spec, Step.decode(batch, ctx)), hw, fp16_acc)
        return batch / getattr(st, which)
    t_ver = getattr(step_time(lower(spec, Step.verify(mtp_k, ctx, batch)), hw, fp16_acc), which)
    t_dr = getattr(step_time(lower(spec, Step.draft(ctx, batch)), hw, fp16_acc), which)
    tau = tau if tau is not None else mtp_tau(mtp_k, mtp_accept)
    return batch * tau / (t_ver + mtp_k * t_dr)


def report(spec: ArchSpec, ctx: int = 4096, batch: int = 1, hw: HW | None = None, fp16_acc: bool = False,
           mtp_k: int = 1, mtp_accept: float = 0.85, prefill_T: int = 4096) -> dict:
    hw = hw or load_hw()
    g = lower(spec, Step.decode(batch, ctx))
    st = step_time(g, hw, fp16_acc)
    pre = step_time(lower(spec, Step.prefill(prefill_T, 0)), hw, fp16_acc)
    vr = vram_breakdown(spec, ctx, batch)
    vr_max = vram_breakdown(spec, spec.max_context, batch)
    out = {"name": spec.name, "ctx": ctx, "batch": batch, "params": spec.param_counts(),
           "decode": st, "decode_tok_s": batch / st.t_roofline, "decode_tok_s_cta": batch / st.t_sol,
           "decode_tok_s_cta_sync": batch / (st.t_sol + st.t_sync),
           "prefill": pre, "prefill_tok_s": prefill_T / pre.t_roofline,
           "vram": vr, "vram_at_max_context": vr_max, "fits_24gb": vr["total"] <= hw.vram_bytes,
           "timeline": timeline(g, hw, fp16_acc)}
    if spec.mtp_heads and mtp_k:
        out["mtp"] = {"k": mtp_k, "accept": mtp_accept, "tau": mtp_tau(mtp_k, mtp_accept),
                      "tok_s": decode_tok_s(spec, ctx, batch, hw, fp16_acc, mtp_k, mtp_accept)}
    return out
