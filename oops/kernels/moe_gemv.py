"""Expert-indexed (grouped) decode GEMV for fine-grained MoE on the RTX 3090 Ti (sm_86).

One routed-expert MoE step for n <= 4 tokens (batch-1 decode, or n = 3 speculative verify tokens):

    1. router     logits[b, e] = x[b] . Wr[e]           fp16 Wr [E, d]   (oops.kernels.gemv, unchanged)
    2. topk       per token: softmax -> top-k -> renormalise; union of the n tokens' experts
                  -> ids[S] (slot 0 = shared expert, id E; unused slots = -1), wts[S, BB] (0 where a
                  token did not pick that expert). S = 1 + min(n*k, E) (static grid; empty slots exit).
    3. gate_up    h[s, b, :] = silu(Wg[ids[s]] x[b]) * (Wu[ids[s]] x[b])     grid (f / BN, S)
    4. down       yd[s, b, :] = wts[s, b] * (Wd[ids[s]] h[s, b])            grid (d / BN, S)
    5. combine    out[b, :] = res[b, :] + sum_s yd[s, b, :]

Expert weights are stored *stacked*: Wg / Wu = one QWeight [(E+1)*f, d], Wd = one QWeight [(E+1)*d, f]
(row-wise quantization, so stacking = per-expert quantization). Expert e's rows are e*Ne .. (e+1)*Ne;
the shared expert is stacked as expert E (same width f). The grouped kernel reuses the weight
format / dequant / f16x2-dot building blocks of `oops.kernels.gemv` (imported, not modified);
the only additions are the slot grid dimension, the device-side expert id -> row offset, per-slot
activations / outputs, and the routing-weight epilogue. CUDA-core path only (no split-K, no
tensor-core variant): parallelism comes from (row tiles x slots).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .gemv import EPW, FMT_ID, _dequant, _dot, _wload, _wprep, _xpairs, gemv
from .quant import QWeight, interleave_k, pack_int4


# ----------------------------------------------------------------------------- grouped GEMV
@gluon.jit
def moe_gemv_kernel(X32, x_slot_stride, stride_xb, W, S, W2, S2, IDS, WTS, Y, y_slot_stride, stride_yb,
                    B, Ne, K, row_stride, WS, SS, WS2, SS2, sh_row_stride,
                    FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                    R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
                    GATED: gl.constexpr, SCALE_OUT: gl.constexpr, PF: gl.constexpr, num_warps: gl.constexpr,
                    SH: gl.constexpr = False):
    """Y[slot, b, n] = epi(sum_k W[ids[slot]*Ne + n, k] * X[slot, b, k]) for rows n of tile pid_n.
    epi: int8 per-channel scale, SwiGLU with W2 (= gate) if GATED, * WTS[slot, b] if SCALE_OUT.
    PF = 1: one-tile-ahead register prefetch of the weight words (each CTA only runs a few K tiles).
    SH: slot 0 (the shared expert) reads its own int8 weights WS / SS (/ WS2 / SS2 = gate) [Ne, K] (FMT 1, P 2,
    row stride sh_row_stride) instead of stacked expert ids[0]; the routed slots run the unchanged tile code."""
    pid_n = gl.program_id(0)
    slot = gl.program_id(1)
    eid = gl.load(IDS + slot)
    if SH and slot == 0:
        _moe_tile(X32, x_slot_stride, stride_xb, WS, SS, WS2, SS2, WTS, Y, y_slot_stride, stride_yb, B, Ne, K,
                  sh_row_stride, slot, 0, pid_n, 1, 2, 128, BB, R, V, TR, TC, GATED, SCALE_OUT, PF, num_warps)
    elif eid >= 0:
        _moe_tile(X32, x_slot_stride, stride_xb, W, S, W2, S2, WTS, Y, y_slot_stride, stride_yb, B, Ne, K,
                  row_stride, slot, eid, pid_n, FMT, P, GROUP, BB, R, V, TR, TC, GATED, SCALE_OUT, PF, num_warps)


@gluon.jit
def _moe_tile(X32, x_slot_stride, stride_xb, W, S, W2, S2, WTS, Y, y_slot_stride, stride_yb, B, Ne, K, row_stride,
              slot, eid, pid_n,
              FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
              R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
              GATED: gl.constexpr, SCALE_OUT: gl.constexpr, PF: gl.constexpr, num_warps: gl.constexpr):
    """One (row tile pid_n, slot) of moe_gemv_kernel: expert eid of the stack W (rows eid * Ne + n), slot's x / y."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    n_w = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
    nn = gl.expand_dims(gl.minimum(n_w, Ne - 1) + eid * Ne, 1)  # global (stacked) weight row
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    if P == 1:
        xk = j_x
    else:
        BW: gl.constexpr = 8 if P == 8 else 16
        xk = (j_x // BW) * (BW * P) + j_x % BW
    xp = X32 + slot * x_slot_stride + bb * stride_xb + xk
    xm = bb < B
    r2 = gl.zeros([BB, 1], gl.int32, layout=LX)
    KT = (K // (2 * P)) // CW
    prep = _wprep(W, S, nn, j_w, K, row_stride, FMT, P, GROUP)
    prep2 = _wprep(W2, S2, nn, j_w, K, row_stride, FMT, P, GROUP)
    acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    acc2 = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    if PF == 0:
        for t in range(0, KT):
            raw = _wload(prep, t, CW, FMT, P, GROUP)
            xs = _xpairs(xp, xp, t, r2, xm, r2, P, CW, False, False, LX)
            acc += _dot(_dequant(raw, FMT), xs, P)
            if GATED:
                raw2 = _wload(prep2, t, CW, FMT, P, GROUP)
                acc2 += _dot(_dequant(raw2, FMT), xs, P)
    else:
        raw = _wload(prep, 0, CW, FMT, P, GROUP)
        raw2 = raw
        if GATED:
            raw2 = _wload(prep2, 0, CW, FMT, P, GROUP)
        for t in range(0, KT):
            tn = gl.minimum(t + 1, KT - 1)
            nxt = _wload(prep, tn, CW, FMT, P, GROUP)
            nxt2 = nxt
            if GATED:
                nxt2 = _wload(prep2, tn, CW, FMT, P, GROUP)
            xs = _xpairs(xp, xp, t, r2, xm, r2, P, CW, False, False, LX)
            acc += _dot(_dequant(raw, FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(raw2, FMT), xs, P)
            raw = nxt
            raw2 = nxt2
    y = gl.sum(acc, axis=2)
    y2 = gl.sum(acc2, axis=2)
    ni = gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    nmask = ni < Ne
    if FMT == 1:
        y = y * gl.load(S + eid * Ne + ni, mask=nmask, other=0.0).to(gl.float32)
        if GATED:
            y2 = y2 * gl.load(S2 + eid * Ne + ni, mask=nmask, other=0.0).to(gl.float32)
    if GATED:
        y = y * (y2 / (1.0 + gl.exp(-y2)))
    m = (bi < B) & nmask
    if SCALE_OUT:
        y = y * gl.load(WTS + slot * BB + bi, mask=bi < B, other=0.0)
    gl.store(Y + slot * y_slot_stride + bi * stride_yb + ni, y.to(Y.dtype.element_ty), mask=m)


# ----------------------------------------------------------------------------- routing / combine
@triton.jit
def topk_union_kernel(LOGITS, stride_l, IDS, WTS, B, E, SHARED_ID, S_MAX,
                      BB: tl.constexpr, EP: tl.constexpr, TOPK: tl.constexpr, SG: tl.constexpr = False,
                      KDEN: tl.constexpr = 0, TAU: tl.constexpr = 0.0, TAU_U: tl.constexpr = 0.0):
    """One program. Per token: top-k of the fp16 logits by k max-reductions of an exact packed int32 key
    (monotone fp16 bits << 16 | (0xFFFF - e): value and index in one reduction, lowest index wins
    ties), then gate = softmax over the k selected (= softmax over all E + renormalisation,
    norm_topk_prob). Union over the B tokens -> compacted ids (ascending expert id) in slots 1..,
    slot 0 = shared expert (gate 1, or sigmoid(LOGITS[b, E]) if SG: Qwen3.5/3.6 shared_expert_gate stacked as
    router row E), unused slots -1. WTS[s, b] = 0 where token b did not pick ids[s]."""
    b = tl.arange(0, BB)[:, None]
    e = tl.arange(0, EP)[None, :]
    valid = (b < B) & (e < E)
    raw = tl.load(LOGITS + b * stride_l + e, mask=valid, other=0.0)
    h = raw.to(tl.int16, bitcast=True).to(tl.int32)
    o = tl.where(h < 0, h ^ 0x7FFF, h)
    NEG: tl.constexpr = -2147483647 - 1
    key = tl.where(valid, (o << 16) | (0xFFFF - e), NEG)
    sel = e < 0
    for _ in tl.static_range(TOPK):
        km = tl.max(key, axis=1)[:, None]
        hit = (key == km) & valid
        sel = sel | hit
        key = tl.where(hit, NEG, key)
    lg = raw.to(tl.float32)
    mx = tl.max(tl.where(sel, lg, -float("inf")), axis=1)[:, None]
    p = tl.where(sel, tl.exp(lg - mx), 0.0)
    if KDEN > TOPK:  # served k < trained k: gates over the top-KDEN softmax mass (ref_ops.served_k)
        den = sel
        for _ in tl.static_range(KDEN - TOPK):
            km = tl.max(key, axis=1)[:, None]
            hit = (key == km) & valid
            den = den | hit
            key = tl.where(hit, NEG, key)
        g = p / tl.maximum(tl.sum(tl.where(den, tl.exp(lg - mx), 0.0), axis=1)[:, None], 1e-20)
    else:
        g = p / tl.maximum(tl.sum(p, axis=1)[:, None], 1e-20)
    if TAU > 0.0:  # per-token adaptive k: drop gates < TAU (the top-1 always stays; gates not renormalised)
        sel = sel & ((g >= TAU) | (lg == mx))
        g = tl.where(sel, g, 0.0)
    if TAU_U > 0.0:  # union-level drop: expert stays (for every token that picked it) if some token's gate >= TAU_U
        top1 = sel & (lg == mx)
        gmax = tl.max(tl.where(sel, g, 0.0), axis=0)[None, :]
        anyt1 = tl.max(top1.to(tl.int32), axis=0)[None, :] > 0
        sel = sel & ((gmax >= TAU_U) | anyt1)
        g = tl.where(sel, g, 0.0)
    used = tl.max(sel.to(tl.int32), axis=0)
    pos = tl.cumsum(used, axis=0)                      # 1-based slot (0 = shared)
    ev = tl.arange(0, EP)
    m = (used > 0) & (pos < S_MAX)
    tl.store(IDS + pos, ev, mask=m)
    gb = tl.arange(0, BB)
    tl.store(WTS + pos[None, :] * BB + gb[:, None], g, mask=m[None, :])
    nused = tl.sum(used, axis=0)
    if SG:
        sl = tl.load(LOGITS + gb * stride_l + E, mask=gb < B, other=0.0).to(tl.float32)
        tl.store(WTS + gb, tl.where(gb < B, 1.0 / (1.0 + tl.exp(-sl)), 0.0))
    else:
        tl.store(WTS + gb, tl.where(gb < B, 1.0, 0.0))
    tl.store(IDS, SHARED_ID)
    tl.store(IDS + 1 + nused + ev, -1, mask=(1 + nused + ev) < S_MAX)


@triton.jit
def combine_kernel(YD, IDS, RES, OUT, B, D, S_MAX, BB: tl.constexpr, SP: tl.constexpr, BLOCK: tl.constexpr):
    """OUT[b, :] = RES[b, :] + sum_s YD[s, b, :] over used slots (YD already carries the gate weights).
    All slots of a column block are loaded in one shot ([SP, BLOCK] tile) -> one L2 round trip."""
    pid = tl.program_id(0)
    s = tl.arange(0, SP)
    ids = tl.load(IDS + s, mask=s < S_MAX, other=-1)
    sm = (ids >= 0)[:, None]
    c = pid * BLOCK + tl.arange(0, BLOCK)
    cm = c < D
    for b in tl.static_range(BB):
        if b < B:
            y = tl.load(YD + (s[:, None] * BB + b) * D + c[None, :], mask=sm & cm[None, :], other=0.0).to(tl.float32)
            acc = tl.sum(y, axis=0) + tl.load(RES + b * D + c, mask=cm, other=0.0).to(tl.float32)
            tl.store(OUT + b * D + c, acc.to(tl.float16), mask=cm)


# ----------------------------------------------------------------------------- host side
def default_moe_config(fmt: str, Ne: int, K: int, B: int, role: str = "up") -> dict:
    """Tile config for the grouped kernel, from scripts/bench_moe.py-style sweeps on the 3090 Ti
    (E=512, f=640, d=2560; see docs/user_research/measured_moe_3090ti.md). role: "up" (K = d, gated
    gate/up pair) or "down" (K = f). CW = V*TC must divide K's words, cover whole interleave blocks
    (16 words) and whole 128-groups (int4: CW * 8 % 128 == 0); TC is halved until it does."""
    one = B == 1
    if fmt == "int4":
        if role == "up":
            c = dict(R=1, V=4, TC=16, num_warps=2) if one else dict(R=2, V=2, TC=32, num_warps=1)
        else:
            c = dict(R=2, V=4, TC=4, num_warps=2) if one else dict(R=4, V=2, TC=8, num_warps=1)
    elif fmt == "int8":
        if role == "up":
            c = dict(R=1, V=4, TC=32, num_warps=4 if one else 1)
        else:
            c = dict(R=1 if one else 2, V=4, TC=8, num_warps=4 if one else 2)
    else:
        c = dict(R=1 if one else 2, V=4, TC=16, num_warps=2)
    words = K // EPW[fmt]
    while c["TC"] > 1 and words % (c["V"] * c["TC"]) != 0:
        c["TC"] //= 2
    c["TR"] = 32 // c["TC"]
    c["PF"] = 0
    return c


def _i32(t):
    return t if t.dtype == torch.int32 else t.view(torch.int32)


def _scales(q: QWeight, dummy):
    return q.scale if q.fmt == "int8" else (_i32(q.sz) if q.sz is not None else dummy)


def moe_gemv(x, x_slot_stride, qw: QWeight, Ne: int, ids, y, *, gate: QWeight | None = None, wts=None,
             config: dict | None = None, B: int | None = None, role: str = "up", shared: QWeight | None = None,
             shared_gate: QWeight | None = None):
    """Grouped GEMV launch. x: fp16 [*, B, K] (x_slot_stride elements between slots; 0 = shared x),
    qw: stacked [(E+1)*Ne, K], ids: int32 [S], y: [S, BB, Ne] (fp16 or fp32), wts fp32 [S, BB].
    shared (+ shared_gate): the shared expert's own int8 QWeight(s) [Ne, K] read by slot 0 instead of stacked
    expert ids[0] (the stack then only needs experts 0 .. E-1); the routed slots are bit-identical either way."""
    K = x.shape[-1]
    B = B or x.shape[-2]
    S = ids.numel()
    fmt = qw.fmt
    cfg = dict(default_moe_config(fmt, Ne, K, B, role))
    if config:
        cfg.update(config)
    R, V, TR, TC, nw = cfg["R"], cfg["V"], cfg["TR"], cfg["TC"], cfg["num_warps"]
    BN, CW = R * TR * nw, V * TC
    P = EPW[fmt] // 2
    words = K // EPW[fmt]
    assert words % CW == 0 and (P == 1 or CW % 16 == 0) and (P < 4 or (CW * 2 * P) % (qw.group or 128) == 0), \
        (fmt, K, cfg)
    BB = y.shape[1]
    data = _i32(qw.data)
    Sx = _scales(qw, y)
    data2, S2 = (_i32(gate.data), _scales(gate, y)) if gate is not None else (data, Sx)
    sh = shared is not None
    if sh:
        assert shared.fmt == "int8" and shared.N == Ne and shared.K == K and (gate is None) == (shared_gate is None), \
            (shared.fmt, shared.N, Ne, shared.K, K)
        assert (K // 2) % CW == 0, ("shared int8 slot needs CW | K/2", K, cfg)
        ws_ = _i32(shared.data)
        ss_ = shared.scale
        ws2, ss2 = (_i32(shared_gate.data), shared_gate.scale) if shared_gate is not None else (ws_, ss_)
        sh_rs = ws_.stride(0)
    else:
        ws_, ss_, ws2, ss2, sh_rs = data, Sx, data2, S2, 0
    grid = (triton.cdiv(Ne, BN), S)
    moe_gemv_kernel[grid](_i32(x), x_slot_stride // 2, x.stride(-2) // 2, data, Sx, data2, S2, ids,
                          wts if wts is not None else y, y, y.stride(0), y.stride(1),
                          B, Ne, K, data.stride(0), ws_, ss_, ws2, ss2, sh_rs,
                          FMT=FMT_ID[fmt], P=P, GROUP=qw.group or 128, BB=BB, R=R, V=V, TR=TR, TC=TC,
                          GATED=gate is not None, SCALE_OUT=wts is not None, PF=int(cfg.get("PF", 1)),
                          num_warps=nw, SH=sh)
    return y


def random_qweight(fmt: str, N: int, K: int, group: int = 128, device="cuda", seed: int = 0) -> QWeight:
    """Kernel-valid QWeight with random codes (for bandwidth benchmarks at sizes where RTN-quantizing a
    random fp16 matrix would need several GB of scratch). Values are well-scaled (|w| ~ 0.02)."""
    g = torch.Generator(device=device).manual_seed(seed)
    if fmt == "fp16":
        return QWeight("fp16", N, K, (torch.randn(N, K, device=device, generator=g) * 0.02).half())
    if fmt == "int8":
        q = torch.randint(-127, 128, (N, K), device=device, dtype=torch.int8, generator=g)
        return QWeight("int8", N, K, q, scale=torch.full((N,), 0.02 / 127, device=device, dtype=torch.float16))
    assert fmt == "int4"
    data = torch.randint(-2**31, 2**31 - 1, (N, K // 8), device=device, dtype=torch.int32, generator=g)
    s = torch.full((N, K // group), 0.04 / 15, device=device, dtype=torch.float16)
    sz = torch.stack([s, -8 * s], -1).contiguous()
    return QWeight("int4", N, K, data, sz=sz, group=group, sym=True)


class MoELayer:
    """One MoE FFN layer's decode step (weights + preallocated buffers; CUDA-graph capturable).

    step(x, res) -> out: router + topk + grouped gate_up + grouped down + combine = 5 kernel launches.
    """

    def __init__(self, E, f, d, k, fmt, B, *, router_fmt="fp16", shared=True, device="cuda", seed=0,
                 weights=None, cfg_up=None, cfg_down=None,
                 topk_warps=4, comb_block=128, router_cfg=None):
        self.E, self.f, self.d, self.k, self.fmt, self.B = E, f, d, k, fmt, B
        self.BB = triton.next_power_of_2(B)
        if weights is None:
            nexp = E + 1
            weights = dict(router=random_qweight(router_fmt, E, d, device=device, seed=seed),
                           gate=random_qweight(fmt, nexp * f, d, device=device, seed=seed + 1),
                           up=random_qweight(fmt, nexp * f, d, device=device, seed=seed + 2),
                           down=random_qweight(fmt, nexp * d, f, device=device, seed=seed + 3))
        self.w = weights
        self.shared = shared
        self.S = 1 + min(B * k, E)
        dev = device
        self.logits = torch.empty(B, E, device=dev, dtype=torch.float16)
        self.ids = torch.full((self.S,), -1, device=dev, dtype=torch.int32)
        self.wts = torch.zeros(self.S, self.BB, device=dev, dtype=torch.float32)
        self.h = torch.zeros(self.S, self.BB, f, device=dev, dtype=torch.float16)
        self.yd = torch.zeros(self.S, self.BB, d, device=dev, dtype=torch.float16)
        self.out = torch.empty(B, d, device=dev, dtype=torch.float16)
        self.cfg_up, self.cfg_down = cfg_up, cfg_down
        self.topk_warps, self.comb_block = topk_warps, comb_block
        self.router_cfg = {"SPLIT_K": 8} if router_cfg is None else router_cfg

    def bytes_active(self, n_used: int) -> dict:
        """DRAM bytes of one step given n_used routed experts (+ shared, + router)."""
        def per_row(q):
            return q.nbytes() / q.N
        e1 = self.f * (per_row(self.w["gate"]) + per_row(self.w["up"])) + self.d * per_row(self.w["down"])
        return dict(router=self.w["router"].nbytes(), expert=e1,
                    routed=n_used * e1, shared=e1 if self.shared else 0.0)

    def step(self, x, res):
        B, E = self.B, self.E
        gemv(x, self.w["router"], out=self.logits, config=self.router_cfg)
        self.topk()
        moe_gemv(x, 0, self.w["up"], self.f, self.ids, self.h, gate=self.w["gate"], config=self.cfg_up)
        moe_gemv(self.h, self.h.stride(0), self.w["down"], self.d, self.ids, self.yd, wts=self.wts,
                 config=self.cfg_down, B=B, role="down")
        self.combine(res)
        return self.out

    def topk(self):
        topk_union_kernel[(1,)](self.logits, self.logits.stride(0), self.ids, self.wts, self.B, self.E,
                                self.E if self.shared else -1, self.S,
                                BB=self.BB, EP=triton.next_power_of_2(self.E), TOPK=self.k,
                                num_warps=self.topk_warps)

    def combine(self, res):
        combine_kernel[(triton.cdiv(self.d, self.comb_block),)](
            self.yd, self.ids, res, self.out, self.B, self.d, self.S, BB=self.BB,
            SP=triton.next_power_of_2(self.S), BLOCK=self.comb_block, num_warps=4)

    def reference(self, x, res):
        """fp32 torch reference of step() (dequantized weights, same routing rule)."""
        from .quant import dequantize
        E, f, d = self.E, self.f, self.d
        xf = x.float()
        lg = (xf @ dequantize(self.w["router"]).T).half().float()
        p = torch.softmax(lg, -1)
        top = p.topk(self.k, -1)
        g = top.values / top.values.sum(-1, keepdim=True)
        out = res.float().clone()
        gate, up, down = self.w["gate"], self.w["up"], self.w["down"]

        def expert(e, xb):
            def rows(q, Ne):
                sub = QWeight(q.fmt, Ne, q.K, q.data[e * Ne:(e + 1) * Ne],
                              scale=None if q.scale is None else q.scale[e * Ne:(e + 1) * Ne],
                              sz=None if q.sz is None else q.sz[e * Ne:(e + 1) * Ne], group=q.group)
                return dequantize(sub)
            hg = xb @ rows(gate, f).T
            hu = xb @ rows(up, f).T
            h = (torch.nn.functional.silu(hg) * hu).half().float()
            return h @ rows(down, d).T
        for b in range(self.B):
            xb = xf[b:b + 1]
            acc = torch.zeros(1, d, device=x.device)
            for j in range(self.k):
                acc += g[b, j] * expert(int(top.indices[b, j]), xb)
            if self.shared:
                acc += expert(E, xb)
            out[b] += acc[0]
        return out, top.indices
