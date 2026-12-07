"""Memory-system microbenchmarks (Triton). Feeds: eta_stream, cap_sm, Little's-law latency, task-size
efficiency (-> page_bytes / tile size), gather efficiency (expert & Engram rows), L2 bandwidth/footprint.

  stream      P programs (~1 per SM) each stream a contiguous slice.   sweep P, block, warps, stages
  tasks       memory split into T-byte tasks dealt round-robin to P programs (= megakernel tiles)
  gather      random rows of R bytes from a big table                    (expert / embedding / Engram rows)
  l2          repeated reads of a W-byte working set                     (L2 hit bandwidth vs footprint)
  write       streaming stores (KV append, state write-back)
"""
import argparse
import torch, triton
import triton.language as tl
from common import Writer, measure, N_SM, env_record
from tl_hooks import smid


@triton.jit
def k_stream(x, out, sm_out, n_per, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    pid = tl.program_id(0)
    base = x + pid.to(tl.int64) * n_per
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in tl.range(0, n_per, BLOCK, num_stages=STAGES):
        acc ^= tl.load(base + i + tl.arange(0, BLOCK), cache_modifier=".cg")
    tl.store(out + pid, tl.sum(acc))
    tl.store(sm_out + pid, smid())


@triton.jit
def k_tasks(x, out, n_tasks, P, T: tl.constexpr, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for t in range(pid, n_tasks, P):
        base = x + t.to(tl.int64) * T
        for i in tl.range(0, T, BLOCK, num_stages=STAGES):
            acc ^= tl.load(base + i + tl.arange(0, BLOCK), cache_modifier=".cg")
    tl.store(out + pid, tl.sum(acc))


@triton.jit
def k_gather(x, idx, out, n_rows_per, ROW: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([ROW], dtype=tl.int32)
    for r in range(n_rows_per):
        row = tl.load(idx + pid * n_rows_per + r).to(tl.int64)
        acc ^= tl.load(x + row * ROW + tl.arange(0, ROW), cache_modifier=".cg")
    tl.store(out + pid, tl.sum(acc))


@triton.jit
def k_l2(x, out, n_per, reps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = x + pid.to(tl.int64) * n_per
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for _ in range(reps):
        for i in range(0, n_per, BLOCK):
            acc ^= tl.load(base + i + tl.arange(0, BLOCK))
    tl.store(out + pid, tl.sum(acc))


@triton.jit
def k_write(y, n_per, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = y + pid.to(tl.int64) * n_per
    v = tl.full([BLOCK], 7, tl.int32)
    for i in range(0, n_per, BLOCK):
        tl.store(base + i + tl.arange(0, BLOCK), v, cache_modifier=".cs")


def run(quick=False):
    env_record()
    GB = 1 << 30
    total = GB if not quick else GB // 8
    x = torch.randint(0, 1 << 30, (total // 4,), dtype=torch.int32, device="cuda")
    out = torch.empty(4096, dtype=torch.int32, device="cuda")
    sm = torch.empty(4096, dtype=torch.int32, device="cuda")

    w = Writer("stream")
    Ps = [1, 2, 4, 8, 12, 16, 24, 32, 42, 48, 56, 64, 72, 84, 168, 336]
    for P in Ps:
        for BLOCK in [512, 2048, 8192]:
            for warps in [4, 8, 16]:
                for st in [1, 2, 3, 4]:
                    if quick and (warps != 8 or st not in (1, 3)):
                        continue
                    n_per = (total // 4 // P) // BLOCK * BLOCK
                    if n_per < BLOCK:
                        continue
                    f = lambda: k_stream[(P,)](x, out, sm, n_per, BLOCK=BLOCK, STAGES=st, num_warps=warps)
                    r = measure(w, f, reps=1, trials=7, P=P, block_bytes=BLOCK * 4, warps=warps, stages=st,
                                bytes=n_per * 4 * P)
                    # distinct SMs actually used (placement check for the per-SM cap fit)
    f()
    torch.cuda.synchronize()
    Writer("stream_placement")(P=Ps[-3], distinct_sms=int(torch.unique(sm[:84]).numel()))

    w = Writer("tasks")
    for T in [4096, 8192, 16384, 32768, 65536, 131072, 262144]:
        for P in [84, 168]:
            n_tasks = total // T
            BLOCK = min(T // 4, 2048)
            f = lambda: k_tasks[(P,)](x, out, n_tasks, P, T=T // 4, BLOCK=BLOCK, STAGES=3, num_warps=8)
            measure(w, f, reps=1, trials=7, task_bytes=T, P=P, bytes=n_tasks * T)

    w = Writer("gather")
    nrow_tot = 1 << 16
    for ROW in [64, 128, 256, 512, 1024, 2048, 4096, 16384]:
        n_rows_tbl = total // ROW
        for P in [84, 336, 1344]:
            per = max(1, nrow_tot // P)
            idx = torch.randint(0, n_rows_tbl, (P * per,), dtype=torch.int32, device="cuda")
            f = lambda: k_gather[(P,)](x, idx, out, per, ROW=ROW // 4, num_warps=4)
            measure(w, f, reps=3, trials=9, row_bytes=ROW, P=P, bytes=P * per * ROW)

    w = Writer("l2")
    for ws_kb in [256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 12288, 16384]:
        P = 84 * 2
        n_per = ws_kb * 1024 // 4 // P // 256 * 256
        reps = max(4, (256 << 20) // (n_per * 4 * P))
        f = lambda: k_l2[(P,)](x, out, n_per, reps, BLOCK=256, num_warps=4)
        measure(w, f, reps=1, trials=7, ws_bytes=n_per * 4 * P, bytes=n_per * 4 * P * reps)

    w = Writer("write")
    for P in [42, 84, 168]:
        n_per = (total // 4 // P) // 2048 * 2048
        f = lambda: k_write[(P,)](x, n_per, BLOCK=2048, num_warps=8)
        measure(w, f, reps=1, trials=7, P=P, bytes=n_per * 4 * P)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
