"""Exact bound-pruned lm_head (oops.kernels.head_pruned, docs/head_pruned.md). Small synthetic heads (< 1 GB VRAM):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m pytest --noconftest -q tests/test_head_pruned.py
The real-head checks live in scripts/check_head_pruned.py (bigger, GPU lock)."""
import pytest
import torch

from oops.kernels import step as K
from oops.kernels.gemv import gemv
from oops.kernels.head_pruned import PrunedHead, exact_rows
from oops.kernels.quant import quantize

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = "cuda"
# lm_head configs in use (data/tuning/fast_gemv.json, int8 N248320, K2560 / K2048)
CFGS = {
    "cc_b1_k2560": dict(MMA=False, R=1, SPLIT_K=1, TC=32, TR=1, V=4, num_warps=4),
    "cc_b2_k2560": dict(MMA=False, R=4, SPLIT_K=1, TC=8, TR=4, V=4, num_warps=8),
    "cc_b1_k2048": dict(MMA=False, R=1, SPLIT_K=1, TC=16, TR=2, V=4, num_warps=2),
    "mmaa_acc16": dict(ACC16=1, CH=4, GP=0, MMA=True, PS=0, R=2, SPLIT_K=1, TC=4, TR=8, V=8, WA=1, WK=1, XR=2,
                       num_warps=4),
    "mma": dict(MMA=True, R=1, SPLIT_K=1, TC=4, TR=8, V=8, num_warps=2),
    "default": None,
}


def _head(N, K, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(N, K, device=DEV, generator=g) * 0.02
    w[:, :8] *= 4  # a few heavy columns
    return quantize(w, "int8")


@pytest.mark.parametrize("name", list(CFGS))
@pytest.mark.parametrize("B", [1, 2, 3, 4, 8])
def test_exact_rows_bitwise(name, B):
    K = 2048 if "k2048" in name else 2560
    N = 12000
    qw = _head(N, K)
    torch.manual_seed(B)
    x = (torch.randn(B, K, device=DEV) * 3).half()
    x[:, 5] = 60.0
    nw = (1 + 0.1 * torch.randn(K, device=DEV)).half()
    cfg = CFGS[name]
    if cfg is not None and (cfg.get("MMA") and B < 3 or not cfg.get("MMA") and B > 2 and name.startswith("cc_b1")):
        pass
    ref = gemv(x, qw, norm_w=nw, config=cfg)
    rows = torch.randperm(N, device=DEV)[:3001].to(torch.int32)
    rows_buf = torch.zeros(N, dtype=torch.int32, device=DEV)
    rows_buf[:3001] = rows
    cnt = torch.tensor([3001], dtype=torch.int32, device=DEV)
    out = torch.full((B, N), float("nan"), dtype=torch.float16, device=DEV)
    st = torch.zeros(4, dtype=torch.long, device=DEV)
    exact_rows(x, qw, rows_buf, cnt, out, st, norm_w=nw, config=cfg)
    r = rows.long()
    assert torch.equal(out[:, r].view(torch.int16), ref[:, r].view(torch.int16))
    mask = torch.ones(N, dtype=torch.bool, device=DEV)
    mask[r] = False
    assert torch.isnan(out[:, mask]).all()  # untouched
    assert int(st[0]) == 3001 and int(st[2]) == 1


def _argmax_full(logits):
    T = logits.shape[0]
    ws = K.ArgmaxWorkspace(T, logits.shape[1], DEV)
    K.argmax_partial(logits, ws)
    return torch.stack([K_final(ws, t) for t in range(T)])


def K_final(ws, t):
    v, i = ws.pv[t], ws.pi[t]
    m = v.max()
    return i[v == m].min()


def _sample_full(logits, pos, seed, invt):
    T = logits.shape[0]
    ws = K.ArgmaxWorkspace(T, logits.shape[1], DEV)
    K.sample_partial(logits, ws, pos, 1, seed, invt, None, True)
    return torch.stack([K_final(ws, t) for t in range(T)])


@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("cfgname", ["cc_b1_k2560", "mmaa_acc16", "default"])
def test_pruned_argmax_equal(B, cfgname):
    """Greedy and Gumbel-sampled argmax of the pruned head == full head, with peaked rows aimed at exact ties
    (duplicate rows: lowest index must win) and near-ties (rows differing by one int8 step in 3 entries)."""
    from oops.kernels.quant import dequantize
    N, Kd = 50000, 2560
    qw = _head(N, Kd, seed=1)
    qw.data[40000:40100] = qw.data[100:200]          # exact duplicates of rows 100..199
    qw.scale[40000:40100] = qw.scale[100:200]
    qw.data[30000:30100] = qw.data[200:300]          # near duplicates of rows 200..299
    qw.data[30000:30100, :3] += 1
    qw.scale[30000:30100] = qw.scale[200:300]
    nw = (1 + 0.1 * torch.randn(Kd, device=DEV)).half()
    cfg = CFGS[cfgname]
    tun = {f"int8|g0|N{N}|K{Kd}|B{B}|gate0|norm1|res0": cfg} if cfg else {}
    ph = PrunedHead(qw, nw, 1e-6, gemv_cfg=tun)
    W = dequantize(qw)
    pos = torch.tensor([17], dtype=torch.int32, device=DEV)
    seed = torch.tensor([5], dtype=torch.int32, device=DEV)
    invt = torch.tensor([1.0 / 0.7], dtype=torch.float32, device=DEV)
    small = 0
    for trial in range(8):
        g = torch.Generator(device=DEV).manual_seed(100 + trial)
        j = torch.randint(100, 300, (B,), device=DEV, generator=g)
        a = torch.rand(B, 1, device=DEV, generator=g) * 3 + 0.05
        h = W[j] / W[j].norm(dim=1, keepdim=True) * a + torch.randn(B, Kd, device=DEV, generator=g) / Kd ** 0.5
        h = (h * 30).half()
        full = gemv(h, qw, norm_w=nw, config=cfg)
        lg = torch.empty_like(full)
        ph.run(h, lg)
        small += int(ph.cnt) < N // 10
        assert torch.equal(_argmax_full(lg), _argmax_full(full)), (trial, int(ph.cnt))
        pos.fill_(17 + trial)
        lg2 = torch.empty_like(full)
        ph.run(h, lg2, pos=pos, pos_off=1, seed=seed, invt=invt, sample=True)
        assert torch.equal(_sample_full(lg2, pos, seed, invt), _sample_full(full, pos, seed, invt)), trial
    assert small >= 2  # the test is not trivially "all rows are candidates"


# ----------------------------------------------------------------------------- model integration (tiny random MoE)
@pytest.fixture(scope="module")
def tiny_fm(tmp_path_factory):
    import json as _json
    from safetensors.torch import save_file
    from test_fast_moe import _cfg, _tensors
    from oops.model.fast_moe import FastMoE
    d = tmp_path_factory.mktemp("tiny_moe_head")
    (d / "config.json").write_text(_json.dumps(_cfg()))
    save_file(_tensors(), str(d / "model.safetensors"))
    m = FastMoE.from_pretrained(d, precision="int4", max_len=2048)
    m.build()
    return m


@pytest.mark.parametrize("mode", ["generate", "k0", "k1", "k3", "k1s", "k3s"])
def test_model_pruned_equals_full(tiny_fm, mode):
    fm = tiny_fm
    ids = torch.randint(0, 4096, (300,), generator=torch.Generator().manual_seed(4)).tolist()
    outs = {}
    for head in ("full", "pruned", "full"):
        fm.set_head(head)
        if mode == "generate":
            o = fm.generate(ids, 40)
        else:
            k = int(mode[1])
            o = fm.generate_spec(ids, 40, k=k, temperature=1.0 if mode.endswith("s") else 0.0, seed=3)
        assert outs.get(head, o) == o
        outs[head] = o
    assert fm.phead is None and fm.head_mode == "full"
    assert outs["pruned"] == outs["full"], mode
