"""Persistent dataflow kernel for a whole decode weight pass (HWOPT 2026-11-18; the op model's "fused" stack).

One launch runs every weight GEMM of the decoder (mixer in/out projections, FFN gate-up/down, LM head) for R <= 128
activation rows. Why: the per-kernel version (385 launches of rows_gemm_kn) spends ~half the pass in kernel ramp-up and
tail (measured 64 rows: 11.6 ms vs 5.3 ms DRAM/tensor bound). Here there is no boundary between GEMMs:

* Work = tasks (gemm j, output tile of BN columns, K slice of KP). Tasks are ordered gemm-major, tile-major; CTA p runs
  tasks p, p + NPROG, ... (static round robin, no queue atomics). Every CTA is resident (NPROG = SMs x occupancy), and a
  task only waits on lower-numbered tasks, so the lowest unfinished task can always run: no deadlock.
* Each task loads its weight block [KP, BN] (int8, K-major, streamed evict_first) BEFORE waiting on its inputs, so the
  next GEMM's weights are in flight while the previous GEMM finishes - DRAM never idles at a GEMM boundary.
* Inputs: per output tile a ready flag; a task waits (acquire spin) only on the producer tiles covering its K slice.
* Split-K partials go to an fp32 accumulator with atomics; the last split of a tile (acq_rel counter) runs the fused
  epilogue: per-channel weight scale, folded RMSNorm of the input (1/rms from a per-row sum of squares that the producer
  epilogues accumulate; norm gains are folded into the weights offline), then by kind: plain store / SiLU-gate (gate-up
  weights column-interleaved g0 u0 g1 u1 ...) / residual add (+ sum of squares for the next norm). It zeroes its
  accumulator tile for the next replay and releases the tile's ready flag.
* Mixer cores (GDN recurrence / attention) are not in this pass: the out projection reads the first K columns of the in
  projection's output directly (same bytes and dependency structure as the real pass, minus the core).

    fp = FusedPass(gemms, R)      # see build_decoder()
    fp(x)                         # -> logits fp16 [R, vocab]; CUDA-graph capturable
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

PLAIN, SILU, RESID = 0, 1, 2
NMETA = 20


@triton.jit
def _fence():
    tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _fused_pass_kernel(W, SC, ACT, ACC, SS, FLAG, META, TASK, QCTR, T, R, eps,
                       BM: tl.constexpr, BN: tl.constexpr, KP: tl.constexpr, NPROG: tl.constexpr,
                       DEPS: tl.constexpr = True, BK: tl.constexpr = 64, PREF: tl.constexpr = True,
                       NS: tl.constexpr = 3, PRELOAD: tl.constexpr = False):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    mmask = rm < R
    # dynamic queue: claim order = start order, and a task waits only on lower-numbered tasks, which were claimed
    # earlier by CTAs that are running - deadlock-free even if not every CTA is resident (static round robin hung)
    t = tl.atomic_add(QCTR, 1, sem="relaxed")
    while t < T:
        j = tl.load(TASK + t * 3)
        tile = tl.load(TASK + t * 3 + 1)
        sp = tl.load(TASK + t * 3 + 2)
        mb = META + j * 20
        w_off = tl.multiple_of(tl.load(mb + 0), 16)
        N = tl.multiple_of(tl.load(mb + 1), 16)
        K = tl.multiple_of(tl.load(mb + 2), 16)
        sc_off = tl.multiple_of(tl.load(mb + 3), 16)
        in_off = tl.multiple_of(tl.load(mb + 4), 16)
        in_ld = tl.multiple_of(tl.load(mb + 5), 16)
        prod_rdy = tl.load(mb + 6)          # FLAG offset of the producer's ready flags, -1: input given
        prod_obn = tl.load(mb + 7)          # output columns per producer tile
        out_off = tl.multiple_of(tl.load(mb + 8), 16)
        out_ld = tl.multiple_of(tl.load(mb + 9), 16)
        acc_off = tl.multiple_of(tl.load(mb + 10), 16)
        kind = tl.load(mb + 11)
        nsplit = tl.load(mb + 12)
        ss_in = tl.load(mb + 13)            # SS offset of the input's per-row sum of squares, -1: no norm
        res_off = tl.multiple_of(tl.load(mb + 14), 16)
        ss_out = tl.load(mb + 15)
        rdy = tl.load(mb + 16)
        cnt = tl.load(mb + 17)
        n0 = tile * BN
        k0 = sp * KP
        ncol = n0 + rn
        nmask = ncol < N
        # 1. prefetch this task's weight block [KP, BN] into L2 (independent of the previous GEMM): the next GEMM's
        #    weights stream from DRAM while its inputs are still being produced
        if PREF:
            pk = tl.minimum(k0 + tl.arange(0, KP), K - 1)
            for c in range(0, BN, 128):
                pp = W + w_off + pk.to(tl.int64) * N + tl.minimum(n0 + c, N - 1)
                tl.inline_asm_elementwise("mov.u32 $0, 0; prefetch.global.L2 [$1];", "=r,l", [pp], dtype=tl.int32,
                                          is_pure=False, pack=1)
        if PRELOAD:
            # weight block held on chip (registers) across the wait: DRAM streams the next GEMM's weights while its
            # inputs are being produced, without the L2 capacity limit of a prefetch
            kk = k0 + tl.arange(0, KP)
            wblk = tl.load(W + w_off + kk[:, None].to(tl.int64) * N + ncol[None, :],
                           mask=(kk[:, None] < K) & nmask[None, :], other=0)
            # 2. wait for the producer tiles that cover this K slice
            if DEPS and prod_rdy >= 0:
                p0 = k0 // prod_obn
                p1 = (tl.minimum(k0 + KP, K) - 1) // prod_obn
                for p in range(p0, p1 + 1):
                    # poll with plain volatile loads, then one acquire to order the input loads after it
                    while tl.load(FLAG + prod_rdy + p, volatile=True) == 0:
                        pass
                _fence()                         # every thread: acquire side of the flag handshake
                tl.debug_barrier()
            x = tl.load(ACT + in_off + rm[:, None] * in_ld + kk[None, :], mask=mmask[:, None] & (kk[None, :] < K),
                        other=0.0, cache_modifier=".cg")
            acc = tl.dot(x, wblk.to(tl.float16))
        else:
            # 2. wait for the producer tiles that cover this K slice
            if DEPS and prod_rdy >= 0:
                p0 = k0 // prod_obn
                p1 = (tl.minimum(k0 + KP, K) - 1) // prod_obn
                for p in range(p0, p1 + 1):
                    # poll with plain volatile loads, then one acquire to order the input loads after it
                    while tl.load(FLAG + prod_rdy + p, volatile=True) == 0:
                        pass
                _fence()                         # every thread: acquire side of the flag handshake
                tl.debug_barrier()
            # 3. pipelined K loop over BK chunks (cp.async stages)
            acc = tl.zeros([BM, BN], dtype=tl.float32)
            for kc in tl.range(0, KP, BK, num_stages=NS):
                kk = k0 + kc + tl.arange(0, BK)
                w = tl.load(W + w_off + kk[:, None].to(tl.int64) * N + ncol[None, :],
                            mask=(kk[:, None] < K) & nmask[None, :], other=0)
                # .cg: inputs were written by other CTAs during this launch; co-resident CTAs share L1, plain loads read
                # stale lines (measured: wrong results at occupancy > 1)
                x = tl.load(ACT + in_off + rm[:, None] * in_ld + kk[None, :], mask=mmask[:, None] & (kk[None, :] < K),
                            other=0.0, cache_modifier=".cg")
                acc += tl.dot(x, w.to(tl.float16))
        accp = ACC + acc_off + rm[:, None] * N + ncol[None, :]
        omask = mmask[:, None] & nmask[None, :]
        tl.atomic_add(accp, acc, mask=omask, sem="relaxed")
        _fence()                             # every thread: its partial sums are visible before the split counter
        tl.debug_barrier()
        c = tl.atomic_add(FLAG + cnt + tile, 1, sem="acq_rel")
        if c == nsplit - 1:
            # 3. fused epilogue by the last split of this tile
            y = tl.atomic_xchg(accp, tl.zeros([BM, BN], dtype=tl.float32), mask=omask, sem="relaxed")   # read + zero at L2
            s = tl.load(SC + sc_off + ncol, mask=nmask, other=0.0).to(tl.float32)
            y = y * s[None, :]
            if ss_in >= 0:
                ss = tl.load(SS + ss_in + rm, mask=mmask, other=1.0, cache_modifier=".cg")
                y = y * tl.rsqrt(ss / K + eps)[:, None]
            if kind == 1:
                g, u = tl.split(tl.reshape(y, [BM, BN // 2, 2]))
                a = g * tl.sigmoid(g) * u
                oc = tile * (BN // 2) + tl.arange(0, BN // 2)
                tl.store(ACT + out_off + rm[:, None] * out_ld + oc[None, :], a.to(tl.float16),
                         mask=mmask[:, None] & (oc[None, :] < N // 2))
            elif kind == 2:
                res = tl.load(ACT + res_off + rm[:, None] * out_ld + ncol[None, :], mask=omask, other=0.0,
                              cache_modifier=".cg").to(tl.float32)
                h = (y + res).to(tl.float16)
                tl.store(ACT + out_off + rm[:, None] * out_ld + ncol[None, :], h, mask=omask)
                hf = h.to(tl.float32)
                tl.atomic_add(SS + ss_out + rm, tl.sum(hf * hf, axis=1), mask=mmask, sem="relaxed")
            else:
                tl.store(ACT + out_off + rm[:, None] * out_ld + ncol[None, :], y.to(tl.float16), mask=omask)
            _fence()
            tl.debug_barrier()
            tl.atomic_xchg(FLAG + rdy + tile, 1, sem="release")
        t = tl.atomic_add(QCTR, 1, sem="relaxed")


class FusedPass:
    """gemms: list of dicts with keys
        w      int8 [K, N] K-major weight (SILU: columns interleaved gate/up), scale [N]
        kind   PLAIN / SILU / RESID
        inp    index of the producing gemm, or -1 for the pass input x
        in_cols  None (all) - K is w.shape[0]; reads the first K columns of the producer output
        norm   True: RMS-normalise the input rows (input must be x or a RESID output)
        res    (RESID) index of the gemm whose output is the residual stream, or -1 for x
    """

    def __init__(self, gemms, R, BN=128, KP=256, num_warps=4, num_stages=3, occupancy=None, BK=64, pref=True, preload=False, eps=1e-6, device="cuda", deps=True):
        assert R <= 128
        self.R, self.BN, self.KP, self.eps, self.nw = R, BN, KP, eps, num_warps
        self.BM = max(16, triton.next_power_of_2(R))
        dev = torch.device(device)
        d = gemms[0]["w"].shape[0]
        self.d = d
        # pad every N to a multiple of 16 (zero columns, zero scale): META sizes / offsets are loaded at run time, so the
        # kernel declares them multiples of 16 (tl.multiple_of); without that Triton emits byte loads and no cp.async
        # pipeline (measured ~2x slower)
        self.N_out = gemms[-1]["w"].shape[1]
        gemms = [dict(g) for g in gemms]
        for g in gemms:
            K_, N_ = g["w"].shape
            pad = -N_ % 16
            if pad:
                g["w"] = torch.cat([g["w"], g["w"].new_zeros(K_, pad)], 1)
                g["scale"] = torch.cat([g["scale"], g["scale"].new_zeros(pad)])
            assert K_ % 16 == 0
        # one weight arena, one scale arena
        self.W = torch.cat([g["w"].reshape(-1) for g in gemms])
        self.SC = torch.cat([g["scale"].float().reshape(-1) for g in gemms])
        meta, tasks = [], []
        act_off = self.BM * d                      # x lives at ACT[0 : BM * d]
        acc_off = ss_off = flag_off = w_off = sc_off = 0
        ss_off = self.BM                           # SS[0 : BM] = sum of squares of x
        outs = []
        for j, g in enumerate(gemms):
            K, N = g["w"].shape
            nout = N // 2 if g["kind"] == SILU else N
            ntile = triton.cdiv(N, BN)
            nsplit = triton.cdiv(K, KP)
            if g["inp"] < 0:
                in_off, in_ld, prod_rdy, prod_obn, in_ss = 0, d, -1, 1, 0
            else:
                p = outs[g["inp"]]
                in_off, in_ld, prod_rdy, prod_obn, in_ss = p["off"], p["ld"], p["rdy"], p["obn"], p["ss"]
            if g.get("res") is not None:
                res_off = 0 if g["res"] < 0 else outs[g["res"]]["off"]
            else:
                res_off = 0
            o = dict(off=act_off, ld=nout, rdy=flag_off, obn=BN // 2 if g["kind"] == SILU else BN,
                     ss=ss_off if g["kind"] == RESID else -1)
            m = [w_off, N, K, sc_off, in_off, in_ld, prod_rdy, prod_obn, act_off, nout, acc_off, g["kind"], nsplit,
                 in_ss if g.get("norm") else -1, res_off, ss_off if g["kind"] == RESID else 0, flag_off, flag_off + ntile,
                 0, 0]
            assert not g.get("norm") or in_ss >= 0
            meta.append(m)
            tasks += [(j, t, s) for t in range(ntile) for s in range(nsplit)]
            outs.append(o)
            w_off += K * N
            sc_off += N
            act_off += self.BM * nout
            acc_off += self.BM * N
            flag_off += 2 * ntile
            if g["kind"] == RESID:
                ss_off += self.BM
        self.out = outs[-1]
        self.N_last = gemms[-1]["w"].shape[1]
        self.META = torch.tensor(meta, dtype=torch.int64, device=dev)
        self.TASK = torch.tensor(tasks, dtype=torch.int32, device=dev)
        self.T = len(tasks)
        self.ACT = torch.zeros(act_off, dtype=torch.float16, device=dev)
        self.ACC = torch.zeros(acc_off, dtype=torch.float32, device=dev)
        self.SS = torch.zeros(ss_off, dtype=torch.float32, device=dev)
        self.FLAG = torch.zeros(flag_off + 1, dtype=torch.int32, device=dev)
        self.QCTR = self.FLAG[flag_off:]          # task queue head, zeroed with the flags every call
        self.nprog = None
        self.occupancy = occupancy
        self.num_stages = num_stages
        self.BK, self.pref, self.preload = min(BK, KP), pref and not preload, preload
        self.deps = deps              # False: no input waits (wrong results; streaming ceiling for benchmarks)

    def _occ(self):
        props = torch.cuda.get_device_properties(self.W.device)
        k = _fused_pass_kernel.warmup(self.W, self.SC, self.ACT, self.ACC, self.SS, self.FLAG, self.META, self.TASK,
                                      self.QCTR, self.T, self.R, self.eps, BM=self.BM, BN=self.BN, KP=self.KP, NPROG=1, BK=self.BK, PREF=self.pref, NS=self.num_stages, PRELOAD=self.preload,
                                      num_warps=self.nw, num_stages=self.num_stages, grid=(1,))
        k._init_handles()
        regs = k.n_regs * 32 * self.nw
        smem = k.metadata.shared
        occ = min(65536 // max(regs, 1), (props.shared_memory_per_multiprocessor - 1024) // max(smem + 1024, 1),
                  props.max_threads_per_multi_processor // (32 * self.nw), 16)
        self.res_info = dict(regs_per_thread=k.n_regs, smem=smem, occ_max=occ)
        return props.multi_processor_count, max(1, occ)

    def __call__(self, x):
        R, d = x.shape
        assert R == self.R and d == self.d
        if self.nprog is None:
            sms, occ = self._occ()
            self.nprog = sms * min(occ, self.occupancy or occ)
        self.FLAG.zero_()
        xv = self.ACT[: self.BM * d].view(self.BM, d)
        xv[:R].copy_(x)
        self.SS[: self.BM].zero_()
        self.SS[:R].copy_(x.float().pow(2).sum(1))
        self.SS[self.BM:].zero_()
        _fused_pass_kernel[(self.nprog,)](self.W, self.SC, self.ACT, self.ACC, self.SS, self.FLAG, self.META, self.TASK,
                                          self.QCTR, self.T, R, self.eps, BM=self.BM, BN=self.BN, KP=self.KP, NPROG=self.nprog, DEPS=self.deps, BK=self.BK, PREF=self.pref, NS=self.num_stages, PRELOAD=self.preload,
                                          num_warps=self.nw, num_stages=self.num_stages)
        o = self.out
        return self.ACT[o["off"]: o["off"] + self.BM * o["ld"]].view(self.BM, o["ld"])[:R, : self.N_out]


def build_decoder(d, L, k_attn, nq, nkv, hd, nv, dff, vocab, R=None, device="cuda", seed=0):
    """Random int8 weights for the op-best style decoder (mixer in/out, FFN gate-up/down, LM head) as FusedPass gemms.
    Scales give unit-gain projections; norm gains are 1 (folded)."""
    g = torch.Generator(device=device).manual_seed(seed)
    nk = max(1, nv // 2)

    def W(K, N):
        w = torch.randint(-127, 128, (K, N), generator=g, device=device, dtype=torch.int8)
        return w, torch.full((N,), 1.0 / (73.3 * K ** 0.5), device=device, dtype=torch.float16)

    gemms, h = [], -1
    for i in range(L):
        if (i + 1) % k_attn == 0:
            n_in, k_out = 2 * nq * hd + 2 * nkv * hd, nq * hd
        else:
            n_in, k_out = 2 * nk * 128 + 2 * nv * 128 + 2 * nv, nv * 128
        w, s = W(d, n_in)
        gemms.append(dict(w=w, scale=s, kind=PLAIN, inp=h, norm=True))
        w, s = W(k_out, d)
        gemms.append(dict(w=w, scale=s, kind=RESID, inp=len(gemms) - 1, res=h))
        h = len(gemms) - 1
        w, s = W(d, 2 * dff)
        gemms.append(dict(w=w, scale=s * 4, kind=SILU, inp=h, norm=True))
        w, s = W(dff, d)
        gemms.append(dict(w=w, scale=s, kind=RESID, inp=len(gemms) - 1, res=h))
        h = len(gemms) - 1
    w, s = W(d, vocab)
    gemms.append(dict(w=w, scale=s, kind=PLAIN, inp=h, norm=True))
    return gemms


def reference(gemms, x, eps=1e-6):
    """Plain torch version of FusedPass (fp32 math, fp16 at every buffer, same as the kernel)."""
    outs = []
    ss_of = {-1: x.float().pow(2).sum(1)}
    val = {-1: x.half()}
    for j, g in enumerate(gemms):
        w = g["w"].float() * g["scale"].float()[None, :]
        K = w.shape[0]
        xin = val[g["inp"]][:, :K].float()
        y = xin @ w
        if g.get("norm"):
            y = y * torch.rsqrt(ss_of[g["inp"]] / K + eps)[:, None]
        if g["kind"] == SILU:
            gg, uu = y[:, 0::2], y[:, 1::2]
            o = (gg * torch.sigmoid(gg) * uu).half()
        elif g["kind"] == RESID:
            o = (y + val[g["res"]].float()).half()
            ss_of[j] = o.float().pow(2).sum(1)
        else:
            o = y.half()
        val[j] = o
    return val[len(gemms) - 1]
