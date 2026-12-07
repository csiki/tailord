"""v2 exact MoE path (oops.kernels.moe_v2) == the moe_gemv graph path of FastMoE (same ids / slots / gates, bit-
identical router logits and h, output within fp16 rounding), at the Qwen3.6-35B-A3B shape and T = 1..8.

Small (< 1 GB VRAM, seconds): run with `--noconftest` while the GPU lock is held by a long job."""
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402

from oops.kernels.gemv import gemv  # noqa: E402
from oops.kernels.moe_gemv import combine_kernel, moe_gemv, random_qweight, topk_union_kernel  # noqa: E402
from oops.kernels.moe_v2 import MoEV2Buffers, moe_v2_step  # noqa: E402
from oops.kernels.quant import QWeight  # noqa: E402

E, F, D, KTOP = 256, 512, 2048, 8
CFG_TREE = None  # (set {"TREE": 0} to see the inexact-sum test fail)
_W = {}


def _weights(fmt, seed=0):
    if (fmt, seed) not in _W:
        g = torch.Generator(device="cuda").manual_seed(seed)
        wr = (torch.randn(E + 1, D, device="cuda", generator=g) * 0.03).half()
        _W[(fmt, seed)] = dict(router=QWeight("fp16", E + 1, D, wr.contiguous()),
                               gate=random_qweight(fmt, (E + 1) * F, D, seed=seed + 1),
                               up=random_qweight(fmt, (E + 1) * F, D, seed=seed + 2),
                               down=random_qweight(fmt, (E + 1) * D, F, seed=seed + 3))
    return _W[(fmt, seed)]


def _bufs(T):
    BB = triton.next_power_of_2(T)
    S = 1 + min(T * KTOP, E)
    z = lambda *s, dt=torch.float16: torch.full(s, float("nan"), dtype=dt, device="cuda") if dt.is_floating_point \
        else torch.full(s, -7, dtype=dt, device="cuda")  # noqa: E731
    return dict(S=S, BB=BB, lg=z(T, E + 1), ids=z(S, dt=torch.int32), wts=z(S, BB, dt=torch.float32),
                hb=z(S, BB, F), yd=z(S, BB, D))


def graph_path(w, xn, h, T):
    """FastMoE._moe_ops after the norm (router -> topk -> up -> down -> combine)."""
    b = _bufs(T)
    S, BB, lg, ids, wts, hb, yd = b["S"], b["BB"], b["lg"], b["ids"], b["wts"], b["hb"], b["yd"]
    gemv(xn, w["router"], out=lg)
    topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB, EP=256, TOPK=KTOP, SG=True, num_warps=4)
    moe_gemv(xn, 0, w["up"], F, ids, hb, gate=w["gate"], B=T)
    moe_gemv(hb, hb.stride(0), w["down"], D, ids, yd, wts=wts, B=T, role="down")
    combine_kernel[(triton.cdiv(D, 128),)](yd, ids, h, h, T, D, S, BB=BB, SP=triton.next_power_of_2(S), BLOCK=128,
                                           num_warps=4)
    return b


def v2_path(w, xn, h, T, cfg=None, buf=None):
    b = _bufs(T)
    buf = buf or MoEV2Buffers(E, D, T, "cuda")
    moe_v2_step(xn, h, w["router"], w["gate"], w["up"], w["down"], b["lg"], b["ids"], b["wts"], b["hb"], buf,
                k=KTOP, f=F, d=D, B=T, cfg=cfg)
    return b


def _inputs(T, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(100 + seed)
    if kind == "corr":
        base = torch.randn(1, D, device="cuda", generator=g)
        xn = base + 0.05 * torch.randn(T, D, device="cuda", generator=g)
    elif kind == "same":
        xn = torch.randn(1, D, device="cuda", generator=g).expand(T, D)
    else:
        xn = torch.randn(T, D, device="cuda", generator=g)
    h = torch.randn(T, D, device="cuda", generator=g)
    return xn.half().contiguous(), h.half().contiguous()


def _check(a, b, T, h0, ha, hb_, exact=True):
    S = a["S"]
    assert torch.equal(a["lg"], b["lg"]), "router logits not bit-identical"
    assert torch.equal(a["ids"], b["ids"]), (a["ids"].tolist(), b["ids"].tolist())
    ids = a["ids"].tolist()
    used = [s for s in range(S) if ids[s] >= 0]
    for s in used:
        assert torch.equal(a["wts"][s, :T], b["wts"][s, :T]), f"gates of slot {s} differ"
        assert torch.equal(a["hb"][s, :T], b["hb"][s, :T]), f"h[{s}] differs"
    if exact:  # EXACT down tile: bit-identical output (fp32 sum of the fp16 slot terms is exact here)
        nd = int((ha != hb_).sum())
        assert nd == 0, f"{nd} output elements differ"
        return
    # EXACT = 0: fp16 rounding (the graph path rounds every slot's yd to fp16; v2 sums them in fp32)
    da, db = (ha.float() - h0.float()), (hb_.float() - h0.float())
    tol = 2.0 ** -10 * (h0.float().abs() + da.abs().amax(-1, keepdim=True) * (len(used) ** 0.5)) + 1e-3
    err = (ha.float() - hb_.float()).abs()
    assert bool((err <= tol).all()), (err.max().item(), (err / tol).max().item())


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("kind", ["indep", "corr", "same"])
@pytest.mark.parametrize("seed", [0, 1])
def test_v2_equals_graph(fmt, T, kind, seed):
    if kind == "same" and T == 1:
        pytest.skip("same as indep")
    w = _weights(fmt)
    xn, h0 = _inputs(T, kind, T + 10 * seed)
    ha, hb_ = h0.clone(), h0.clone()
    a = graph_path(w, xn, ha, T)
    b = v2_path(w, xn, hb_, T)
    torch.cuda.synchronize()
    _check(a, b, T, h0, ha, hb_)


def test_v2_ties_lowest_id():
    """Duplicated router rows -> exact fp16 logit ties; both paths must pick the lowest expert id."""
    w = dict(_weights("int4"))
    wr = w["router"].data.clone()
    wr[7] = wr[200]
    wr[9] = wr[200]
    wr[201] = wr[3]
    w["router"] = QWeight("fp16", E + 1, D, wr)
    for T in (1, 3):
        for s in range(4):
            g = torch.Generator(device="cuda").manual_seed(s)
            # x aligned with the duplicated rows so they are in the top-k
            xn = (wr[200].float() * 30 + wr[3].float() * 29 + torch.randn(T, D, device="cuda", generator=g) * 0.3)
            xn = xn.half().contiguous()
            h0 = torch.randn(T, D, device="cuda", generator=g).half()
            ha, hb_ = h0.clone(), h0.clone()
            a = graph_path(w, xn, ha, T)
            b = v2_path(w, xn, hb_, T)
            torch.cuda.synchronize()
            _check(a, b, T, h0, ha, hb_)


@pytest.mark.parametrize("cfg", [{"down": {"OLD": 0, "SPC": 4}}, {"down": {"OLD": 0, "SPLIT": 1, "SPC": 8}},
                                 {"down": {"OLD": 0, "SPLIT": 1}}, {"down": {"OLD": 0, "R": 2}},
                                 {"down": {"OLD": 0, "num_warps": 4}}, {"down": {"OLD": 0, "TREE": 0}},
                                 {"down": {"OLD": 0, "EXACT": 0}}, {"down": {"OLD": 0, "EXACT": 0, "SPC": 4}},
                                 {"down": {"OLD": 0, "EXACT": 0, "TC": 8, "V": 4}}, {"router": {"num_warps": 2}},
                                 {"router": {"INCTA": 0}}, {"shared_in_route": False}])
def test_v2_configs(cfg):
    w = _weights("int4")
    for T in (1, 4):
        xn, h0 = _inputs(T, "indep", 7)
        ha, hb_ = h0.clone(), h0.clone()
        a = graph_path(w, xn, ha, T)
        c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        b = v2_path(w, xn, hb_, T, cfg=c)
        torch.cuda.synchronize()
        d_ = c.get("down", {})
        _check(a, b, T, h0, ha, hb_, exact=d_.get("EXACT", 1) == 1 and (T > 1 or d_.get("TREE", 1) == 1))


@pytest.mark.parametrize("cfg", [{}, {"down": {"OLD": 0, "SPC": 4}}, {"launch": 2}, {"launch": 1}])
def test_v2_graph_replay_deterministic(cfg):
    """Counters self-reset: replaying a captured v2 step gives bit-identical results every time."""
    w = _weights("int4")
    T = 4
    xn, h0 = _inputs(T, "indep", 3)
    buf = MoEV2Buffers(E, D, T, "cuda")
    b = _bufs(T)
    hh = h0.clone()

    def step():
        hh.copy_(h0)
        moe_v2_step(xn, hh, w["router"], w["gate"], w["up"], w["down"], b["lg"], b["ids"], b["wts"], b["hb"], buf,
                    k=KTOP, f=F, d=D, B=T, cfg=cfg)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    ref = hh.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for _ in range(20):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(hh, ref)
    assert int(buf.cnt_r.abs().sum()) == 0 and int(buf.cnt_d.abs().sum()) == 0 and int(buf.sync.abs().sum()) == 0
    a = graph_path(w, xn, h0.clone(), T)
    assert torch.equal(a["lg"], b["lg"]) and torch.equal(a["ids"], b["ids"])


@pytest.mark.parametrize("launch,ticket", [(2, True), (1, True), (2, False), (1, False)])
@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_v2_layer_kernel(launch, ticket, fmt, T):
    """1- and 2-launch forms (moe_layer_kernel, in-launch waits) == graph path bit for bit; counters reset."""
    w = _weights(fmt)
    buf = MoEV2Buffers(E, D, T, "cuda")
    for rep in range(3):
        xn, h0 = _inputs(T, "indep", 40 + rep)
        ha, hb_ = h0.clone(), h0.clone()
        a = graph_path(w, xn, ha, T)
        b = v2_path(w, xn, hb_, T, cfg={"launch": launch, "ticket": ticket}, buf=buf)
        torch.cuda.synchronize()
        buf.check()
        _check(a, b, T, h0, ha, hb_)
        assert int(buf.sync.abs().sum()) == 0 and int(buf.cnt_r.abs().sum()) == 0 and int(buf.cnt_d.abs().sum()) == 0


@pytest.mark.parametrize("fmt", ["int4", "int8"])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("rnw", [1, 2, 4])
def test_v2_fused_norm(fmt, T, rnw):
    """add_rmsnorm fused into the route launch: x', residual, logits, ids, gates, h and output bit-identical."""
    from oops.kernels.norm_rope import add_rmsnorm
    w = _weights(fmt)
    g = torch.Generator(device="cuda").manual_seed(T * 7 + rnw)
    nw_ = (torch.randn(D, device="cuda", generator=g) * 0.2).half()
    for rep in range(2):
        tmp = (torch.randn(T, D, device="cuda", generator=g) * (1 + 3 * rep)).half()
        h0 = (torch.randn(T, D, device="cuda", generator=g) * 2).half()
        ha = h0.clone()
        xa = add_rmsnorm(tmp, ha, nw_, eps=1e-6, offset=1.0)
        hres = ha.clone()
        a = graph_path(w, xa, ha, T)
        b = _bufs(T)
        buf = MoEV2Buffers(E, D, T, "cuda")
        hb_ = h0.clone()
        xb = torch.full_like(xa, float("nan"))
        moe_v2_step(xb, hb_, w["router"], w["gate"], w["up"], w["down"], b["lg"], b["ids"], b["wts"], b["hb"], buf,
                    k=KTOP, f=F, d=D, B=T, cfg={"router": {"num_warps": rnw}}, norm=(tmp, nw_, 1e-6, 1.0))
        torch.cuda.synchronize()
        assert torch.equal(xa, xb), "x' differs"
        assert torch.equal(buf.hnew[:T], hres), "residual differs"
        _check(a, b, T, hres, ha, hb_)


@pytest.mark.parametrize("seed", range(8))
def test_v2_down_tree_inexact_sums(seed):
    """Large residual + tiny slot terms (fp32 sum of the fp16 terms inexact): the T = 1 down + combine must still
    match combine_kernel bit for bit (TREE16 summation order)."""
    from oops.kernels.moe_v2 import moe_down_combine
    w = _weights("int4")
    T = 1
    xn, _ = _inputs(T, "indep", 50 + seed)
    a = graph_path(w, xn, torch.zeros(T, D, device="cuda", dtype=torch.float16), T)
    g = torch.Generator(device="cuda").manual_seed(seed)
    # widen the dynamic range of the slot gates (as in a trained router) and use a large residual
    wts = a["wts"].clone()
    wts[1:] = wts[1:] * torch.logspace(0, -7, wts.shape[0] - 1, device="cuda")[:, None]
    res = (torch.randn(T, D, device="cuda", generator=g) * 30).half()
    ha, hb_ = res.clone(), res.clone()
    S = a["S"]
    moe_gemv(a["hb"], a["hb"].stride(0), w["down"], D, a["ids"], a["yd"], wts=wts, B=T, role="down")
    combine_kernel[(triton.cdiv(D, 128),)](a["yd"], a["ids"], ha, ha, T, D, S, BB=1, SP=16, BLOCK=128, num_warps=4)
    buf = MoEV2Buffers(E, D, T, "cuda")
    moe_down_combine(a["hb"], w["down"], a["ids"], wts, hb_, hb_, buf, B=T, d=D, config=CFG_TREE)  # new kernel
    torch.cuda.synchronize()
    assert int((ha != hb_).sum()) == 0, int((ha != hb_).sum())
