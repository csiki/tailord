"""P0 toolchain smoke test: Triton 3.6.x on driver 530 / sm_86.

Run:  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/smoke_toolchain.py
Checks: (1) compile+run with bundled ptxas, (2) tl.dot -> mma.sync path, (3) cooperative-grid
persistent kernel with a global-memory spin barrier, (4) Gluon Ampere module import.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)


@triton.jit
def matmul_kernel(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        at = tl.load(a + rm[:, None] * K + (k + rk)[None, :])
        bt = tl.load(b + (k + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(at, bt)
    tl.store(c + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def grid_barrier_kernel(counter, out, n_ctas):
    pid = tl.program_id(0)
    tl.atomic_add(counter, 1, sem="release")
    seen = tl.atomic_add(counter, 0, sem="acquire")
    while seen < n_ctas:
        seen = tl.atomic_add(counter, 0, sem="acquire")
    tl.store(out + pid, seen)


def main():
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"device={props.name} sm={props.major}{props.minor} SMs={props.multi_processor_count}")
    print(f"torch={torch.__version__} triton={triton.__version__}")

    n = 1 << 20
    x, y = torch.randn(n, device=dev), torch.randn(n, device=dev)
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    assert torch.allclose(out, x + y), "add mismatch"
    print("[ok] elementwise kernel")

    M = N = K = 512
    a = torch.randn(M, K, device=dev, dtype=torch.float16)
    b = torch.randn(K, N, device=dev, dtype=torch.float16)
    c = torch.empty(M, N, device=dev, dtype=torch.float16)
    k = matmul_kernel[(M // 64, N // 64)](a, b, c, M, N, K, BM=64, BN=64, BK=32)
    torch.testing.assert_close(c, a @ b, atol=1e-1, rtol=1e-2)
    has_mma = "mma.sync" in k.asm["ptx"]
    print(f"[ok] tl.dot matmul (mma.sync in PTX: {has_mma})")

    n_ctas = props.multi_processor_count
    counter = torch.zeros(1, device=dev, dtype=torch.int32)
    seen = torch.zeros(n_ctas, device=dev, dtype=torch.int32)
    grid_barrier_kernel[(n_ctas,)](counter, seen, n_ctas, launch_cooperative_grid=True)
    torch.cuda.synchronize()
    assert int(seen.min()) == n_ctas, f"barrier failed: {seen.tolist()}"
    print(f"[ok] cooperative persistent grid ({n_ctas} CTAs) + global spin barrier")

    from triton.experimental.gluon.language.nvidia import ampere  # noqa: F401
    print(f"[ok] gluon ampere module: {ampere.__all__}")


if __name__ == "__main__":
    main()
