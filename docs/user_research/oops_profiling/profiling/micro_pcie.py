"""Host<->GPU path for Engram tables in host RAM (and any CPU offload).

  h2d       pinned cudaMemcpyAsync bandwidth vs transfer size (PCIe 4.0 x16 ~ 25 GB/s achievable)
  zerocopy  GPU kernel gathers random rows of R bytes straight from pinned host memory (UVA), rows/s vs R
  cpu_gather  CPU gathers rows into a pinned staging buffer + one H2D copy (the alternative path)
  overlap   zero-copy gather running concurrently with a DRAM-streaming kernel: does it slow decode?
Feeds: Engram lookup latency/throughput per token, whether prefetch one step ahead hides it.
"""
import argparse, time
import torch, triton
import triton.language as tl
from common import Writer, measure, bench, env_record


class HostPtr:
    """Lets Triton take a pinned host tensor through its UVA pointer."""
    def __init__(self, t):
        self.t, self.dtype = t, t.dtype

    def data_ptr(self):
        return self.t.data_ptr()


@triton.jit
def k_gather_host(tbl, idx, out, rows_per, ROW: tl.constexpr):
    pid = tl.program_id(0)
    for r in range(rows_per):
        i = pid * rows_per + r
        row = tl.load(idx + i).to(tl.int64)
        v = tl.load(tbl + row * ROW + tl.arange(0, ROW), volatile=True)
        tl.store(out + i.to(tl.int64) * ROW + tl.arange(0, ROW), v)


@triton.jit
def k_stream(x, out, n_per, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], tl.int32)
    for i in tl.range(0, n_per, BLOCK, num_stages=3):
        acc ^= tl.load(x + pid.to(tl.int64) * n_per + i + tl.arange(0, BLOCK), cache_modifier=".cg")
    tl.store(out + pid, tl.sum(acc))


def run(table_gb=8, quick=False):
    env_record()
    w = Writer("h2d")
    src = torch.empty(256 * 2**20, dtype=torch.uint8).pin_memory()
    dst = torch.empty_like(src, device="cuda")
    for sz in [4 << 10, 64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20]:
        r = bench(lambda: dst[:sz].copy_(src[:sz], non_blocking=True), reps=10, trials=9, graph=False)
        w(bytes=sz, GBps=sz / r["t_s"] / 1e9, **r)

    n_el = int(table_gb * 2**30) // 2
    print(f"allocating {table_gb} GB pinned table ...", flush=True)
    tbl = torch.empty(n_el, dtype=torch.float16).pin_memory()
    tbl[::4096] = 1
    hp = HostPtr(tbl)
    w = Writer("zerocopy")
    for ROW_B in [128, 256, 512, 1024, 2048, 4096]:
        ROW = ROW_B // 2
        n_rows = n_el // ROW
        for n_lookup in [64, 512, 4096, 32768]:
            for P in [8, 32, 84, 168]:
                if P > n_lookup:
                    continue
                per = n_lookup // P
                idx = torch.randint(0, n_rows, (P * per,), dtype=torch.int32, device="cuda")
                out = torch.empty(P * per * ROW, dtype=torch.float16, device="cuda")
                f = lambda: k_gather_host[(P,)](hp, idx, out, per, ROW=ROW, num_warps=4)
                measure(w, f, reps=5, trials=9, row_bytes=ROW_B, lookups=P * per, P=P, bytes=P * per * ROW_B)

    w = Writer("cpu_gather")
    stage = torch.empty(32768 * 2048, dtype=torch.float16).pin_memory()
    for ROW_B in [256, 1024, 4096]:
        ROW = ROW_B // 2
        tv = tbl[: (n_el // ROW) * ROW].view(-1, ROW)
        for n_lookup in [64, 512, 4096]:
            idx = torch.randint(0, tv.shape[0], (n_lookup,))
            gd = torch.empty(n_lookup * ROW, dtype=torch.float16, device="cuda")
            ts = []
            for _ in range(9):
                t0 = time.perf_counter()
                torch.index_select(tv, 0, idx, out=stage[: n_lookup * ROW].view(n_lookup, ROW))
                gd.copy_(stage[: n_lookup * ROW], non_blocking=True)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            ts.sort()
            w(row_bytes=ROW_B, lookups=n_lookup, t_s=ts[len(ts) // 2], GBps=n_lookup * ROW_B / ts[len(ts) // 2] / 1e9)

    w = Writer("pcie_overlap")
    x = torch.zeros(2**28, dtype=torch.int32, device="cuda")
    o = torch.empty(4096, dtype=torch.int32, device="cuda")
    ROW = 512
    idx = torch.randint(0, n_el // ROW, (4096,), dtype=torch.int32, device="cuda")
    out = torch.empty(4096 * ROW, dtype=torch.float16, device="cuda")
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    stream_alone = bench(lambda: k_stream[(84,)](x, o, x.numel() // 84 // 2048 * 2048, BLOCK=2048, num_warps=8),
                         reps=1, trials=9, graph=False)["t_s"]

    def both():
        with torch.cuda.stream(s1):
            k_stream[(76,)](x, o, x.numel() // 76 // 2048 * 2048, BLOCK=2048, num_warps=8)
        with torch.cuda.stream(s2):
            k_gather_host[(8,)](hp, idx, out, 512, ROW=ROW, num_warps=4)
        torch.cuda.synchronize()
    t_both = bench(both, reps=1, trials=9, graph=False)["t_s"]
    w(stream_alone_s=stream_alone, stream_plus_gather_s=t_both, gather_rows=4096, gather_sms=8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-gb", type=float, default=8)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.table_gb, a.quick)
