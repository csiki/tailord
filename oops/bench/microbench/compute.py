"""Compute-throughput microbenchmarks.

mma_throughput   tl.dot on register-resident tiles (no memory traffic in the loop) per dtype /
                 accumulator. GeForce GA102: FP16->FP32-acc and BF16 run at half the FP16-acc rate.
ffma_throughput  FP32 FFMA and FP16 (HFMA2) with 4 independent chains per element.
"""
from __future__ import annotations

import re

import torch
import triton
import triton.language as tl

from ._common import SMS, add_rate, run_sweep

# name -> (input torch dtype, acc triton dtype, out torch dtype, input_precision, spec dense TFLOPS @1860MHz)
MMA_DTYPES = {
    "fp16_acc16": (torch.float16, tl.float16, torch.float16, None, 160.0),
    "fp16_acc32": (torch.float16, tl.float32, torch.float32, None, 80.0),
    "bf16_acc32": (torch.bfloat16, tl.float32, torch.float32, None, 80.0),
    "tf32_acc32": (torch.float32, tl.float32, torch.float32, "tf32", 40.0),
    "int8_acc32": (torch.int8, tl.int32, torch.int32, None, 320.0),
}


@triton.jit
def _mma(a_ptr, b_ptr, c_ptr, iters, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
         ACC: tl.constexpr, PREC: tl.constexpr):
    rm, rn, rk = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    a = tl.load(a_ptr + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + rk[:, None] * BN + rn[None, :])
    acc = tl.zeros((BM, BN), dtype=ACC)
    for _ in range(iters):
        if PREC == "tf32":
            acc = tl.dot(a, b, acc, input_precision="tf32", out_dtype=ACC)
        else:
            acc = tl.dot(a, b, acc, out_dtype=ACC)
    tl.store(c_ptr + tl.program_id(0) * BM * BN + rm[:, None] * BN + rn[None, :], acc)


@triton.jit
def _fma(out, iters, a, b, BLOCK: tl.constexpr, DT: tl.constexpr):
    x0 = tl.arange(0, BLOCK).to(DT) * 1e-3
    x1, x2, x3 = x0 + 1, x0 + 2, x0 + 3
    av, bv = a.to(DT), b.to(DT)
    for _ in range(iters):
        x0 = x0 * av + bv
        x1 = x1 * av + bv
        x2 = x2 * av + bv
        x3 = x3 * av + bv
    tl.store(out + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK), (x0 + x1 + x2 + x3).to(tl.float32))


def _mma_instr(kernel) -> str:
    m = re.search(r"(mma\.sync\.\S+)", kernel.asm["ptx"])
    return m.group(1) if m else "none"


def mma_throughput(quick=True, reps=30):
    BM = BN = 128
    iters = 256 if quick else 2048
    warps = [4, 8]
    per_sm = [2] if quick else [1, 2]
    instr = {}

    def make(dtype, num_warps, ctas_per_sm):
        tin, acc, tout, prec, _ = MMA_DTYPES[dtype]
        BK = 64 if tin == torch.int8 else 32
        if tin == torch.int8:
            a = torch.randint(-3, 3, (BM, BK), device="cuda", dtype=tin)
            b = torch.randint(-3, 3, (BK, BN), device="cuda", dtype=tin)
        else:
            a = (torch.randn(BM, BK, device="cuda") * 1e-2).to(tin)
            b = (torch.randn(BK, BN, device="cuda") * 1e-2).to(tin)
        grid = SMS * ctas_per_sm
        c = torch.empty(grid * BM * BN, device="cuda", dtype=tout)

        def f():
            k = _mma[(grid,)](a, b, c, iters, BM=BM, BN=BN, BK=BK, ACC=acc, PREC=prec or "",
                              num_warps=num_warps)
            instr.setdefault((dtype, num_warps), _mma_instr(k))
        return f

    cfgs = [{"dtype": d, "num_warps": w, "ctas_per_sm": p} for d in MMA_DTYPES for w in warps for p in per_sm]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=False)
    bk = df.dtype.map(lambda d: 64 if d.startswith("int8") else 32)
    df["flops"] = 2 * BM * BN * bk * iters * SMS * df.ctas_per_sm
    df["spec_tflops"] = df.dtype.map(lambda d: MMA_DTYPES[d][4])
    df["mma_instr"] = [instr.get((d, w), "?") for d, w in zip(df.dtype, df.num_warps)]
    df = add_rate(df, "flops", "tflops", 1e12)
    df["frac_of_spec_smnorm"] = df.tflops_smnorm / df.spec_tflops
    return df


def ffma_throughput(quick=True, reps=30):
    iters = 1024 if quick else 8192
    W, PER_T = 8, 8
    BLOCK = W * 32 * PER_T
    out = torch.empty(SMS * 8 * BLOCK, device="cuda")

    def make(dtype, ctas_per_sm):
        dt = tl.float32 if dtype == "fp32" else tl.float16
        return lambda: _fma[(SMS * ctas_per_sm,)](out, iters, 0.999, 1e-4, BLOCK=BLOCK, DT=dt, num_warps=W)

    cfgs = [{"dtype": d, "ctas_per_sm": p} for d in ("fp32", "fp16") for p in ([4] if quick else [2, 4, 6])]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=False)
    df["flops"] = 2 * 4 * BLOCK * iters * SMS * df.ctas_per_sm
    df["spec_tflops"] = 40.0
    return add_rate(df, "flops", "tflops", 1e12)
