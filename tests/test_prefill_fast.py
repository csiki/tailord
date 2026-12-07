"""Fast prefill ops (oops.model.prefill_fast, oops.kernels.qgemm / attn_prefill) vs the reference ops, small shapes.
Run: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 pytest --noconftest tests/test_prefill_fast.py"""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest
import torch

from oops.kernels.quant import dequantize, quantize
from oops.model import ref_ops
from oops.model import registry as R
from oops.model.qtensor import QTensor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.mark.parametrize("fmt", ["int4", "int8", "fp16"])
@pytest.mark.parametrize("M,N,K", [(1, 256, 512), (37, 384, 1024), (513, 640, 2048), (300, 200, 256)])
def test_qgemm_vs_dense(fmt, M, N, K):
    from oops.kernels.qgemm import qgemm
    torch.manual_seed(0)
    qw = quantize(torch.randn(N, K, device="cuda") * 0.05, fmt)
    x = torch.randn(M, K, device="cuda").half()
    ref = x.float() @ dequantize(qw).half().float().T
    assert _rel(qgemm(x, qw), ref) < 1e-3


def test_qgemm_cfgs():
    """Several tile configs (incl. BK = 128 = group, 8 warps) give the same result."""
    from oops.kernels.qgemm import qgemm
    torch.manual_seed(1)
    x = torch.randn(200, 1024, device="cuda").half()
    for fmt in ("int4", "int8", "fp16"):
        qw = quantize(torch.randn(512, 1024, device="cuda") * 0.05, fmt)
        ref = x.float() @ dequantize(qw).half().float().T
        for c in [(64, 64, 32, 4, 2), (128, 128, 64, 8, 3), (128, 64, 128, 4, 2), (32, 128, 64, 4, 3),
                  (64, 128, 64, 4, 3, 1), (128, 128, 64, 8, 3, 1, 1), (64, 64, 128, 4, 3, 0, 1)]:
            assert _rel(qgemm(x, qw, cfg=c), ref) < 1e-3, (fmt, c)


def test_perm_matches_deinterleave():
    """Kernel tile column p (int4: word p // 8, nibble p % 8; int8: byte p as stored) holds logical column perm[p]."""
    from oops.kernels.qgemm import _perm_cpu
    from oops.kernels.quant import deinterleave_k, unpack_q
    K = 512
    qw = quantize(torch.randn(3, K), "int4")
    raw = torch.stack([(qw.data.to(torch.int64) >> (4 * i)) & 15 for i in range(8)], -1).reshape(3, K)
    assert torch.equal(raw.to(torch.uint8), unpack_q(qw)[:, _perm_cpu("int4", K)])
    q8 = quantize(torch.randn(3, K), "int8")
    assert torch.equal(q8.data, deinterleave_k(q8.data, 2)[:, _perm_cpu("int8", K)])


@pytest.mark.parametrize("B,T,s0,H,KVH,D", [(1, 100, 0, 16, 2, 256), (1, 77, 130, 16, 2, 256), (2, 64, 0, 8, 2, 128),
                                             (1, 1, 50, 16, 2, 256), (1, 300, 1000, 16, 2, 256), (1, 65, 0, 4, 4, 64)])
def test_attn_prefill(B, T, s0, H, KVH, D):
    from oops.kernels.attn_prefill import attn_prefill
    torch.manual_seed(0)
    S = s0 + T + 5
    kc = torch.randn(B, KVH, S, D, device="cuda").half()
    vc = torch.randn(B, KVH, S, D, device="cuda").half()
    q = torch.randn(B, T, H, D, device="cuda").half()
    st = torch.full((B,), s0, device="cuda")
    r = ref_ops._attention(q.float(), kc.float(), vc.float(), st, D ** -0.5)
    assert _rel(attn_prefill(q, kc, vc, s0, D ** -0.5), r) < 2e-3


def _moe_weights(E, f, d, fmt, fmt_down=None, seed=0):
    torch.manual_seed(seed)
    router = (torch.randn(E + 1, d, device="cuda") * 0.3).half()
    gq = quantize((torch.randn((E + 1) * f, d, device="cuda") * 0.2), fmt)
    uq = quantize((torch.randn((E + 1) * f, d, device="cuda") * 0.2), fmt)
    dq = quantize((torch.randn((E + 1) * d, f, device="cuda") * 0.2), fmt_down or fmt)
    return router, QTensor(gq, (E + 1, f, d)), QTensor(uq, (E + 1, f, d)), QTensor(dq, (E + 1, d, f))


@pytest.mark.parametrize("fmt,fmt_down", [("int4", "int4"), ("int8", "int8"), ("int4", "int8")])
@pytest.mark.parametrize("n", [1, 5, 300])
@pytest.mark.parametrize("cfg", [None, (32, 64, 64, 4, 2, 1, 1), (128, 128, 64, 8, 2)])
def test_moe_fast(fmt, fmt_down, n, cfg, monkeypatch):
    import oops.model.prefill_fast as PF
    if cfg is not None:
        import oops.kernels.qgemm as QG
        monkeypatch.setattr(QG, "_TUNE", {k: {"*": [[1 << 30, list(cfg)]]} for k in ("gsint4", "gsint8", "gint4",
                                                                                     "gint8")})
    E, f, d, k = 16, 128, 256, 4
    router, g, u, dn = _moe_weights(E, f, d, fmt, fmt_down)
    x = torch.randn(1, n, d, device="cuda").half()
    ref = ref_ops.moe(x, router, g, u, dn, k)
    ref32 = ref_ops.moe(x.float(), router.float(), *(QTensor(t.qw, t.shape, torch.float32) for t in (g, u, dn)), k)
    out = PF.moe_fast(x, router, g, u, dn, k)
    # same routing => error vs the fp32 reference no worse than the fp16 reference's
    assert _rel(out, ref32) < 2 * _rel(ref, ref32) + 1e-3, (_rel(out, ref32), _rel(ref, ref32))
    assert _rel(out, ref) < 3e-3


def test_moe_route_identical():
    import oops.model.prefill_fast as PF
    E, d, k = 32, 256, 8
    router = (torch.randn(E + 1, d, device="cuda") * 0.3).half()
    x = torch.randn(200, d, device="cuda").half()
    i1, w1 = PF.moe_route(x, router, k)
    i2, w2, _ = ref_ops.moe_route(x, router, k)
    assert torch.equal(i1, i2) and torch.equal(w1, w2)


def test_linear_fast_registry_and_cache():
    import oops.model.prefill_fast as PF
    torch.manual_seed(2)
    qw = quantize(torch.randn(768, 512, device="cuda") * 0.05, "int4")
    full = QTensor(qw, (768, 512))
    x = torch.randn(2, 33, 512, device="cuda").half()
    with PF.fast_ops():
        ys = [R.call("linear", x, full.rows(r, 256)) for r in (0, 256, 512)]   # q/k/v-style views, one permuted x
        assert len(PF.PHYS.ent) == 1
        x.add_(1.0)                                                             # in-place change -> recomputed
        y2 = R.call("linear", x, full.rows(0, 256))
    assert not PF.PHYS.ent
    ref = ref_ops.linear(x - 1.0, full)
    assert _rel(torch.cat(ys, -1), ref) < 1e-3
    assert _rel(y2, ref_ops.linear(x, full.rows(0, 256))) < 1e-3


# ----------------------------------------------------------------------------- tiny FastMoE end to end
@pytest.fixture(scope="module")
def tiny_moe(tmp_path_factory):
    import json
    from safetensors.torch import save_file
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_fast_moe import _cfg, _tensors
    d = tmp_path_factory.mktemp("tiny_moe_pf")
    (d / "config.json").write_text(json.dumps(_cfg()))
    save_file(_tensors(), str(d / "model.safetensors"))
    from oops.model.fast_moe import FastMoE
    m = FastMoE.from_pretrained(d, precision="int4", max_len=2048, prefill_chunk=128)
    m.build()
    return m


def _state(fm):
    out = []
    for L in fm.layers:
        out.append(L.S[0].float().clone() if L.kind == "gdn" else L.kc[0, :, :333].float().clone())
    return out


def test_fast_prefill_matches_ref_tiny(tiny_moe):
    fm = tiny_moe
    ids = torch.randint(0, 4096, (333,), generator=torch.Generator().manual_seed(5)).tolist()
    res = {}
    for mode, chunk in (("ref", None), ("fast", 128), ("fast", 4096)):
        fm.prefill_mode, fm.prefill_chunk_fast = mode, chunk
        x0 = fm.prefill(ids, mtp=True)
        res[(mode, chunk)] = (x0, int(fm.tok[1]), _state(fm), fm.generate_spec(ids, 24, k=0))
    fm.prefill_mode = "ref"
    r = res[("ref", None)]
    for key in (("fast", 128), ("fast", 4096)):
        f = res[key]
        assert f[0] == r[0] and f[1] == r[1], (key, f[:2], r[:2])
        for a, b in zip(f[2], r[2]):
            assert _rel(a, b) < 2e-2, key
        agree = sum(a == b for a, b in zip(f[3], r[3]))
        assert f[3][:8] == r[3][:8] and agree >= 20, (key, f[3], r[3])


def test_tune_script_smoke(monkeypatch, tmp_path):
    """scripts/prefill/tune_qgemm.py code paths on tiny shapes with the timer stubbed (no timing, no GPU lock)."""
    import random
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "prefill"))
    import tune_qgemm as T

    def fake(fn, reps=0):
        fn()
        return random.random() * 1e-3
    monkeypatch.setattr(T, "bench", fake)
    monkeypatch.setattr(T, "MS", [512, 4096])
    monkeypatch.setattr(T, "BUCKETS", [(768, 512), (1 << 30, 4096)])
    shapes = [("35b.gdn_qkv", 256, 512), ("35b.gdn_out", 128, 256)]
    dc, gc = T.dense_cands, T.grouped_cands
    monkeypatch.setattr(T, "dense_cands", lambda fmt, quick=False: dc(fmt, quick)[:3])
    monkeypatch.setattr(T, "grouped_cands", lambda fmt, g, quick=False: gc(fmt, g, quick)[:2])
    res = dict(rows=[])
    tune = T.tune_dense(res, False, ["int4", "int8"], shapes)
    assert set(tune["int4"]) == {"*", "256,512", "128,256"}
    tune.update(T.tune_grouped(res, False, ["int4"], dims=(16, 128, 256, 4), n=64))
    assert {"gsint4", "gint4"} <= set(tune)
    monkeypatch.setattr(T, "MS", [256])
    T.bench_gdn(res)
    T.write_md(dict(res, started="x", peak_fp16_tflops=140.0), tmp_path / "k.md")
    assert "grouped" in (tmp_path / "k.md").read_text()


def test_bench_prefill_smoke(tiny_moe):
    """scripts/prefill/bench_prefill.py functions on the tiny model (no lock, tiny sizes)."""
    import argparse
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "prefill"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_prefill as BP
    fm = tiny_moe
    stream = torch.randint(0, 4096, (9200,), generator=torch.Generator().manual_seed(9)).tolist()
    a = argparse.Namespace(depths="300,700", ref_max=700, chunk_warm=0, profile_depth=500, ppl_tokens=600,
                           ppl_offset=0, kl_every=64, prompts=2, long_prompts=1, prompt_len=200, long_len=300,
                           n_new=8, layer_len=512)
    res = dict(ttft=[], warmup_s={}, profile_top=[])
    BP.do_ttft(fm, a, stream, res)
    assert len(res["ttft"]) == 4 and all(r["x0"] == res["ttft"][i ^ 1]["x0"] for i, r in enumerate(res["ttft"]))
    BP.do_profile(fm, a, stream, res)
    assert res["profile"]
    BP.do_check(fm, a, stream, res)
    tf = res["teacher_forced"]
    assert tf["argmax_agree"] > 0.95 and abs(tf["dnll"]) < 0.01, tf
    assert max(p["rel_fast"] for p in res["per_layer"]) < 0.05
    assert len(res["greedy"]) == 2
    fm.prefill_mode = "ref"
