"""Lossless bf16 codec (oops.lossless): CPU and GPU round trips are bit-exact on edge cases and real-like weights.
Small (< 100 MB VRAM): `pytest --noconftest -q tests/test_lossless.py`."""
import numpy as np
import pytest
import torch

from oops.lossless import codec as C


def _pack(meta, parts):
    b = torch.zeros(meta["size"], dtype=torch.uint8)
    for o, a in parts:
        b[o:o + a.nbytes] = torch.from_numpy(a.view(np.uint8))
    return b


def _cases():
    g = torch.Generator().manual_seed(0)
    for N in (1, 2, 15, 16, 17, 127, 128, 129, 16383, 16384, 16385, 100_003):
        yield f"w{N}", (torch.randn(N, generator=g) * 0.02).bfloat16()
        yield f"wide{N}", (torch.randn(N, generator=g) * torch.exp(torch.randn(N, generator=g) * 8)).bfloat16()
        yield f"bits{N}", torch.randint(-32768, 32768, (N,), generator=g, dtype=torch.int32).to(torch.int16) \
            .view(torch.bfloat16)
    yield "const", torch.full((5000,), -0.25).bfloat16()
    yield "zeros", torch.zeros(70_000, dtype=torch.bfloat16)
    yield "specials", torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e-40, -1e-40] * 300
                                   ).bfloat16()
    yield "2d", (torch.randn(300, 517, generator=g) * 0.05).bfloat16()


@pytest.mark.parametrize("S", [64, 128])
def test_cpu_roundtrip(S):
    for name, x in _cases():
        meta, parts = C.encode(x, S=S)
        y = C.decode_cpu(_pack(meta, parts), meta)
        assert torch.equal(y.view(torch.int16), x.reshape(-1).view(torch.int16)), name
        assert C.sha256_of(y) == meta["sha256"], name


def test_ratio_and_lengths():
    x = (torch.randn(1 << 20) * 0.02).bfloat16()
    meta, _ = C.encode(x)
    assert meta["ratio"] < 0.70        # gaussian weights: exponent ~2.6-2.7 bits
    h = np.zeros(256, np.int64)
    h[:40] = np.logspace(9, 0, 40).astype(np.int64)
    L = C.huff_lengths(h, 12)
    assert L.max() <= 12 and (2.0 ** -L[L > 0]).sum() <= 1.0


def test_store_roundtrip(tmp_path):
    w = C.StoreWriter(tmp_path, "toy")
    ts = [(n, x) for n, x in _cases()][:6]
    w.write_unit("U0", ts)
    st = C.Store(tmp_path)
    for (n, x), y in zip(ts, st.decode_unit_cpu("U0")):
        assert torch.equal(y.reshape(-1).view(torch.int16), x.reshape(-1).view(torch.int16)), n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("kernel", ["2l", "refill", "window"])
def test_gpu_roundtrip(kernel):
    from oops.lossless import gpu as G
    for name, x in _cases():
        meta, parts = C.encode(x)
        gz = _pack(meta, parts).cuda()
        out = torch.full((meta["N"],), 7, dtype=torch.int16, device="cuda")
        G.decode_segment(gz, meta, out, kernel=kernel)
        assert torch.equal(out.cpu(), x.reshape(-1).view(torch.int16)), (kernel, name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_gpu_unit(tmp_path):
    from oops.lossless import gpu as G
    w = C.StoreWriter(tmp_path, "toy")
    ts = [(n, x) for n, x in _cases()][-8:]
    w.write_unit("U0", ts)
    st = C.Store(tmp_path)
    gz = st.data("U0").cuda()
    tot = sum(x.numel() for _, x in ts)
    out = torch.empty(tot, dtype=torch.bfloat16, device="cuda")
    assert G.decode_unit(gz, st.segments("U0"), out) == tot
    ref = torch.cat([x.reshape(-1) for _, x in ts])
    assert torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("lossless", [False, True])
def test_dense_run_pass_pipeline(tmp_path, lossless):
    """DenseStreamer.run_pass (raw and lossless worker paths) on a tiny fake model: every block / head chunk that
    layer_fn / head_fn sees equals the source bytes (two-buffer prefetch, copy + decode streams, events)."""
    from oops.lossless.stream import DenseLossless
    from oops.model.parent_dense import DenseStreamer
    g = torch.Generator().manual_seed(3)
    nl, names, lm, chunk, V, d = 5, ["a.weight", "b.weight"], "model.", 40, 130, 64
    srcs = [[(torch.randn(33 + i, d, generator=g) * 0.02).bfloat16(), (torch.randn(d, 17, generator=g)).bfloat16()]
            for i in range(nl)]
    head = (torch.randn(V, d, generator=g) * 0.05).bfloat16()
    S = DenseStreamer.__new__(DenseStreamer)
    S.dev = torch.device("cuda")
    S.model = torch.nn.Module()
    S.model.layers = [torch.nn.Module() for _ in range(nl)]
    S.big = [[(torch.nn.Parameter(torch.empty(0, device="cuda"), requires_grad=False), t) for t in ts] for ts in srcs]
    S.head = head
    S.head_chunks = [(r, min(chunk, V - r)) for r in range(0, V, chunk)]
    n = max(max(sum(t.numel() for t in ts) for ts in srcs), chunk * d)
    S.gbuf = [torch.empty(n, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    S.cstream = torch.cuda.Stream()
    S.stats = dict(passes=0, pass_s=0.0, wait_s=0.0, h2d_bytes=0)
    S.ll = None
    if lossless:
        w = C.StoreWriter(tmp_path, "fake", dict(head_chunk=chunk))
        for i, ts in enumerate(srcs):
            w.write_unit(f"L{i:02d}", [(f"{lm}layers.{i}.{nm}", t) for nm, t in zip(names, ts)])
        for k, (r0, m) in enumerate(S.head_chunks):
            w.write_unit(f"H{k:02d}", [(f"lm_head.weight[{r0}:{r0 + m}]", head[r0:r0 + m])])
        S.ll = DenseLossless(tmp_path, S.big, S.head_chunks, d, lm, [names] * nl)
        S.pz = [torch.empty(S.ll.max_bytes, dtype=torch.uint8).pin_memory() for _ in range(2)]
        S.gz = [torch.empty(S.ll.max_bytes, dtype=torch.uint8, device="cuda") for _ in range(2)]
        S.dstream = torch.cuda.Stream()
        S._ll_warmup()
    else:
        S.pbuf = [torch.empty(n, dtype=torch.bfloat16).pin_memory() for _ in range(2)]
    seen = []

    def layer_fn(i, blk):
        for p, t in S.big[i]:
            assert torch.equal(p.data.cpu().view(torch.int16), t.view(torch.int16)), i
        seen.append(i)

    def head_fn(r0, W):
        assert torch.equal(W.cpu().view(torch.int16), head[r0:r0 + W.shape[0]].view(torch.int16)), r0
        seen.append(("h", r0))
    for _ in range(2):
        S.run_pass(layer_fn, head_fn)
    assert len(seen) == 2 * (nl + len(S.head_chunks))
    raw = 2 * (sum(t.numel() for ts in srcs for t in ts) + head.numel())
    # (tiny tensors: the 8 KB tables + 256-B alignment make the lossless units larger than raw here)
    assert S.stats["h2d_bytes"] == (2 * S.ll.bytes_per_pass() if lossless else 2 * raw)
    if lossless:
        assert S.verify_lossless() == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_expert_lossless_load(tmp_path):
    """35B path: ExpertLossless.load (chunked pinned memcpy + H2D + decode) fills the _BUF-style tensors exactly."""
    from oops.lossless.stream import ExpertLossless
    g = torch.Generator().manual_seed(5)
    w = C.StoreWriter(tmp_path, "fake")
    layers = []
    for i in range(3):
        ts = [(torch.randn(5, 24, 40, generator=g) * 0.03).bfloat16() for _ in range(2)] + \
            [(torch.randn(5, 40, 24, generator=g) * 0.03).bfloat16()]
        w.write_unit(f"E{i:02d}", [(f"L{i:02d}_{n}.bin", t) for n, t in zip(("gate", "up", "down"), ts)])
        layers.append(ts)
    el = ExpertLossless(tmp_path, 3)
    el.CHUNK = 4096                                   # exercise the chunked copy
    bufs = [torch.empty(t.shape, dtype=torch.bfloat16, device="cuda") for t in layers[0]]
    for i in (0, 2, 1, 1):
        el.load(i, bufs)
        for b, t in zip(bufs, layers[i]):
            assert torch.equal(b.cpu().view(torch.int16), t.view(torch.int16)), i
