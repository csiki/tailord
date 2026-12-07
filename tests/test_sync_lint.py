"""CPU-only PTX sync-lint of every kernel that synchronizes CTAs through global-memory atomics / flags
(docs/research/12_formalizing_ptx.md §5.1). Guards Triton upgrades and refactors that move a `thread_barrier()`,
drop a `cache_modifier=".cg"` or a fence: the memory-model argument of the doc only holds if the compiled PTX keeps
these shapes.

How: the real Python wrappers are called with CPU tensors inside `oops.tools.ptx.capture_compiles()`, which swaps in
a fake Triton driver (sm_86 target, no CUDA context) and turns every launch into a compile-only warmup. So the
kernels are compiled with exactly the constexpr specializations production uses (Triton cache: ~seconds when warm,
first run ~1 min). Nothing touches the GPU.

Rules checked on each kernel's PTX (`oops.tools.ptx.RULES`; all pattern matching is on the CFG / def-use graph,
never on register numbers or line positions):
  R1  every release / acq_rel arrival RMW (atom/red add, inc, ...; not exch/cas resets or watchdog flags) is
      preceded in its basic block by an unpredicated bar.sync, with no store between barrier and RMW
      (CTA barrier + one thread's gpu-scope release publishes all threads' partials: cumulativity).
  R2  a single-thread (predicated) RMW's result is used only via st.shared + bar.sync (broadcast), never directly
      by other threads (which would read the `mov 0` placeholder).
  R3  every exit path of a spin loop (loop whose branch depends on a volatile/relaxed/acquire load or atomic made
      in the loop) executes an unpredicated fence.acq_rel.gpu / fence.sc / membar.gl before any non-strong global
      load (.cg and cp.async included), unless the poll is ld.acquire.
  R4  no ld.global.nc / texture loads except from whitelisted module constants (libdevice `__cudart_*` tables).
  R5  after an acquire point (acq_rel arrival with used result, or spin-loop exit), loads of buffers stored to in
      this launch (by pointer provenance: kernel param, with declared aliases) are .cg / .cv / volatile / relaxed
      / acquire, never L1-cacheable.
Each kernel must also actually contain the expected synchronization (counts of arrivals / spin loops), so a
refactor that silently drops it fails too. `test_mutations` checks that each rule fires on a broken PTX.

Run: `pytest --noconftest tests/test_sync_lint.py` (no GPU lock needed).
"""
import re

import pytest
import torch
import triton

from oops.tools import ptx as P

H = lambda *s: torch.zeros(*s, dtype=torch.float16)  # noqa: E731
F32 = lambda *s: torch.zeros(*s, dtype=torch.float32)  # noqa: E731
I32 = lambda *s: torch.zeros(*s, dtype=torch.int32)  # noqa: E731


def _qw(fmt, N, K, group=128):
    from oops.kernels.quant import QWeight
    if fmt == "fp16":
        return QWeight("fp16", N, K, torch.empty(N, K, dtype=torch.float16))
    if fmt == "int8":
        return QWeight("int8", N, K, torch.empty(N, K, dtype=torch.int8), scale=torch.empty(N, dtype=torch.float16))
    return QWeight("int4", N, K, torch.empty(N, K // 8, dtype=torch.int32),
                   sz=torch.empty(N, K // group, 2, dtype=torch.float16), group=group, sym=True)


# ------------------------------------------------------------------------------------------- kernel launches
def _attn_step(T):
    from oops.kernels.step import AttnStepWorkspace, attn_step
    QH, KVH, D = 16, 4, 256
    ws = AttnStepWorkspace(T, QH, D, 16, device="cpu")
    attn_step(H(T, QH * 2 * D), H(T, KVH * D), H(T, KVH * D), I32(1), H(1, KVH, 4096, D), H(1, KVH, 4096, D),
              H(D), H(D), F32(32), out=H(T, QH * D), ws=ws, fused=True)


def _gdn_step():
    from oops.kernels.step import GdnStepWorkspace, gdn_step, gdn_step_replay, pr_width
    HK, HV, DK, DV, KC = 16, 32, 128, 128, 4
    C = 2 * HK * DK + HV * DV
    for T in (1, 2):
        ws = GdnStepWorkspace(HV, DV, device="cpu", T=T)
        gdn_step(H(T, C), H(T, HV * DV), H(T, HV), H(T, HV), I32(1), I32(1), H(8, C), F32(2, HV, DK, DV),
                 H(C, KC), F32(HV), F32(HV), H(DV), out=H(T, HV * DV), ws=ws)
    T = 4
    ws = GdnStepWorkspace(HV, DV, device="cpu", T=T)
    gdn_step_replay(H(T, C), H(T, HV * DV), H(T, HV), H(T, HV), I32(1), I32(1), H(16, C),
                    F32(16, pr_width(HK, HV, DK, DV)), F32(HV, DK, DV), H(C, KC), F32(HV), F32(HV), H(DV),
                    out=H(T, HV * DV), ws=ws)


def _gdn_decode():
    from oops.kernels.gdn_decode import GdnWorkspace, gdn_decode
    HK, HV, DK, DV, KC = 16, 32, 128, 128, 4
    C = 2 * HK * DK + HV * DV
    for B in (1, 2):
        gdn_decode(H(B, C), H(B, HV * DV), H(B, HV), H(B, HV), I32(B), H(B, KC, C), F32(B, HV, DK, DV),
                   H(C, KC), F32(HV), F32(HV), H(DV), ws=GdnWorkspace(B, HV, DV, device="cpu"))


def _attn_decode():
    from oops.kernels.attn_decode import attn_decode
    QH, KVH, D, B = 16, 4, 256, 1
    for int8 in (False, True):
        dt = torch.int8 if int8 else torch.float16
        kc, vc = torch.zeros(B, KVH, 4096, D, dtype=dt), torch.zeros(B, KVH, 4096, D, dtype=dt)
        sc = dict(k_scale=H(B, KVH, 4096), v_scale=H(B, KVH, 4096)) if int8 else {}
        attn_decode(H(B, QH * 2 * D), H(B, KVH * D), H(B, KVH * D), I32(B), kc, vc, H(D), H(D), F32(32),
                    fused_reduce=True, **sc)


def _gemv_splitk():
    from oops.kernels.gemv import gemv
    x = H(1, 2560)
    gemv(x, _qw("int4", 4096, 2560), config=dict(SPLIT_K=4))
    gemv(H(4, 2560), _qw("int4", 4096, 2560), config=dict(MMA=True, R=1, TR=8, TC=4, V=8, num_warps=4, SPLIT_K=4))
    gemv(H(4, 2048), _qw("int4", 4096, 2048), config=dict(MMA=True, WA=1, WK=2, R=1, TR=8, TC=4, V=4, XR=0, ACC16=0,
                                                          CH=4, GP=0, PS=0, num_warps=2, SPLIT_K=4))
    gemv(H(1, 2048), _qw("fp16", 257, 2048), config=dict(SPLIT_K=8))  # MoE router shape


def _moe_v2(launch, T=1, extra=None):
    from oops.kernels.moe_v2 import MoEV2Buffers, moe_v2_step
    E, F, D, K = 256, 512, 2048, 8
    BB = triton.next_power_of_2(T)
    S = 1 + min(T * K, E)
    w = dict(router=_qw("fp16", E + 1, D), gate=_qw("int4", (E + 1) * F, D), up=_qw("int4", (E + 1) * F, D),
             down=_qw("int4", (E + 1) * D, F))
    cfg = dict(launch=launch, **(extra or {}))
    norm = (H(T, D), H(D), 1e-6, 1.0) if launch == 3 and (extra or {}).get("_norm") else None
    cfg.pop("_norm", None)
    moe_v2_step(H(T, D), H(T, D), w["router"], w["gate"], w["up"], w["down"], H(T, E + 1), I32(S), F32(S, BB),
                H(S, BB, F), MoEV2Buffers(E, D, T, "cpu", k=K), k=K, f=F, d=D, B=T, cfg=cfg, norm=norm)


def _moe_fused():
    from oops.kernels.moe_fused import FusedMoE
    E, F, D, K = 256, 512, 2048, 8
    for B, cfg in ((1, None), (2, None), (1, dict(ord=2))):
        w = dict(router=torch.zeros(E + 1, D, dtype=torch.bfloat16), norm=torch.zeros(D, dtype=torch.bfloat16),
                 gate=_qw("int4", (E + 1) * F, D), up=_qw("int4", (E + 1) * F, D), down=_qw("int4", (E + 1) * D, F))
        FusedMoE(E, F, D, K, "int4", B, weights=w, device="cpu", cfg=cfg).step(H(B, D))


def _megakernel():
    from oops.megakernel.chain import make_layers
    from oops.megakernel.interp import MegaKernel
    from oops.megakernel.schedule import build_mlp_chain, schedule
    for fused in (True, False):
        layers = make_layers("int4", 256, 512, 2, seed=0, device="cpu")
        cb = build_mlp_chain(layers, torch.zeros(256).half(), tasks_per_stage=6, fused=fused)
        MegaKernel(cb.ir, schedule(cb.ir, 6), device="cpu")()


def _moe_persistent():
    from oops.megakernel.moe_persistent import MoEMegaKernel
    E, F, D, K, L = 256, 512, 2048, 8, 2
    n = L * (E + 1)
    w = dict(router=_qw("fp16", L * E, D), gate=_qw("int4", n * F, D), up=_qw("int4", n * F, D),
             down=_qw("int4", n * D, F))
    MoEMegaKernel(E, F, D, K, "int4", 1, L, weights=w, device="cpu")()


# moe_layer_kernel gets `res` as both RES and OUT; each RES element is read and then written only by the single last-
# arriving CTA of its column tile, so its plain read is not of data another CTA wrote in this launch.
_LAYER = dict(arrivals=1, spin_loops=1, alias=[("RES", "OUT")], weak_ok=("RES",))
# The megakernel interpreter addresses every tensor as base (B16/B32/BF32, one buffer) + table offset, so provenance
# cannot tell weights from activations, and it reads activations through L1 ON PURPOSE (measured: L1 reuse matters)
# after each thread's own fence.acq_rel.gpu (SASS: MEMBAR.ALL.GPU; ERRBAR; CCTL.IVALL = L1 invalidated), which is
# sound under the PTX model. R5 (a defence-in-depth rule) is waived there; R1-R4 still apply.
_MK = dict(arrivals=1, spin_loops=1, weak_ok=("B16", "B32", "BF32"))

# name -> (launcher, {kernel name: expectations}); expectations: min arrivals / spin loops, R5 aliases, weak_ok.
CASES = {
    "attn_step_T1": (lambda: _attn_step(1), {"_attn_step_kernel": dict(arrivals=1)}),
    "attn_step_T4": (lambda: _attn_step(4), {"_attn_step_kernel": dict(arrivals=1)}),
    "gdn_step": (_gdn_step, {"_gdn_step_kernel": dict(arrivals=1), "_gdn_replay_kernel": dict(arrivals=1)}),
    "gdn_decode": (_gdn_decode, {"_gdn_kernel": dict(arrivals=1)}),
    "attn_decode_fused": (_attn_decode, {"_attn_split_kernel": dict(arrivals=1)}),
    "gemv_splitk": (_gemv_splitk, {"gemv_kernel": dict(arrivals=1), "gemv_mma_kernel": dict(arrivals=1),
                                   "gemv_mmaa_kernel": dict(arrivals=1)}),
    "moe_v2_route_3l": (lambda: _moe_v2(3), {"moe_route_kernel": dict(arrivals=1)}),
    "moe_v2_route_3l_norm": (lambda: _moe_v2(3, extra=dict(_norm=True)), {"moe_route_kernel": dict(arrivals=1)}),
    "moe_v2_down_combine": (lambda: _moe_v2(3, extra=dict(down=dict(OLD=0))),
                            {"moe_down_combine_kernel": dict(arrivals=1)}),
    "moe_v2_layer_2l": (lambda: _moe_v2(2, T=4), {"moe_route_kernel": dict(arrivals=1), "moe_layer_kernel": _LAYER}),
    "moe_v2_layer_1l": (lambda: _moe_v2(1), {"moe_layer_kernel": _LAYER}),  # T = 1: TREE16 down tiles
    "moe_v2_layer_1l_T4": (lambda: _moe_v2(1, T=4), {"moe_layer_kernel": _LAYER}),
    "moe_fused": (_moe_fused, {"moe_fused_kernel": dict(arrivals=1, spin_loops=1)}),
    "megakernel": (_megakernel, {"megakernel": _MK}),
    "moe_persistent": (_moe_persistent, {"moe_megakernel": dict(arrivals=1, spin_loops=1)}),
}

_CACHE: dict = {}


def compiled(case):
    if case not in _CACHE:
        with P.capture_compiles() as got:
            CASES[case][0]()
        _CACHE[case] = got
    return _CACHE[case]


@pytest.mark.parametrize("case", list(CASES))
def test_sync_lint(case):
    cuda_was = torch.cuda.is_initialized()
    got = compiled(case)
    assert torch.cuda.is_initialized() == cuda_was, "sync-lint must not create a CUDA context"
    want = CASES[case][1]
    names = {c.name for c in got}
    assert set(want) <= names, f"expected kernels {set(want) - names} not compiled (got {sorted(names)})"
    report, best = [], {}
    for c in got:
        if c.name not in want:
            continue
        exp = want[c.name]
        f, st = P.lint(c, alias=exp.get("alias"), weak_ok=exp.get("weak_ok", ()))
        report += [f"{c.name}: {x}" for x in f]
        b = best.setdefault(c.name, dict(st))
        for key in ("arrivals", "spin_loops"):
            b[key] = max(b[key], st[key])
    for name, exp in want.items():  # the synchronization is still there (in at least one compiled variant)
        assert best[name]["arrivals"] >= exp.get("arrivals", 0), (name, best[name])
        assert best[name]["spin_loops"] >= exp.get("spin_loops", 0), (name, best[name])
    assert not report, "\n".join(report)


# ------------------------------------------------------------------------------------------- the lint itself
def _mutate(ptx, pattern, repl, count=1):
    new, n = re.subn(pattern, repl, ptx, count=count, flags=re.M)
    assert n, f"mutation pattern {pattern!r} not found"
    return new


def _lint_ptx(c, ptx, **kw):
    return {x.rule for x in P.lint(P.Compiled(c.name, ptx, c.params, {}, c.ptr_params), **kw)[0]}


def test_mutations():
    """Each rule fires on a deliberately broken copy of real PTX (the lint is not vacuous)."""
    c = next(x for x in compiled("attn_step_T1") if x.name == "_attn_step_kernel")
    assert not _lint_ptx(c, c.ptx)
    # R1: drop the barrier right before the arrival
    bad = _mutate(c.ptx, r"bar\.sync\s+0;(?=(?:(?!bar\.sync)[\s\S])*?atom\.global\.gpu\.acq_rel\.add)", "")
    assert "R1" in _lint_ptx(c, bad)
    # R2: the barrier after the broadcast store is gone
    bad = _mutate(c.ptx, r"(atom\.global\.gpu\.acq_rel\.add[^;]*;(?:(?!bar\.sync)[\s\S])*?st\.shared[^;]*;[^b]*)"
                         r"bar\.sync\s+0;", r"\1")
    assert "R2" in _lint_ptx(c, bad)
    # R4: a partial read through the non-coherent path
    bad = _mutate(c.ptx, r"ld\.global\.cg\.", "ld.global.nc.")
    assert {"R4", "R5"} <= _lint_ptx(c, bad)
    # R5: an L1-cacheable partial read after the acquire
    bad = _mutate(c.ptx, r"ld\.global\.cg\.v4", "ld.global.v4")
    assert _lint_ptx(c, bad) == {"R5"}
    # R3: spin loop without its fence
    m = next(x for x in compiled("moe_v2_layer_1l") if x.name == "moe_layer_kernel")
    kw = dict(alias=_LAYER["alias"], weak_ok=_LAYER["weak_ok"])
    assert not _lint_ptx(m, m.ptx, **kw)
    bad = re.sub(r"fence\.acq_rel\.gpu;", "", m.ptx)
    assert "R3" in _lint_ptx(m, bad, **kw)
    # R3 again: the per-thread fence made conditional (e.g. only thread 0 fences)
    bad = re.sub(r"(?m)^(\s*)fence\.acq_rel\.gpu;", r"\1@%p1 fence.acq_rel.gpu;", m.ptx)
    assert "R3" in _lint_ptx(m, bad, **kw)
    # R1 on a flag release: drop the bar.sync of _signal (red.release.gpu inline asm)
    bad = _mutate(m.ptx, r"bar\.sync\s+0;(?=(?:(?!bar\.sync)[\s\S])*?red\.release\.gpu)", "")
    assert "R1" in _lint_ptx(m, bad, **kw)
