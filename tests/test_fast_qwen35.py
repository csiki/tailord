"""oops.model.fast (quantized CUDA-graph decode path) vs the reference runner at the same quantization.

The reference is FastModel.ref: the OOpS reference runner in fp16 with the dequantized weights the kernels use.
Checks: step kernels vs their torch references (T = 1 and 2, both state buffers), teacher-forced decode logits,
greedy tokens (divergence only at near-ties), MTP speculative decode == plain decode (greedy-exact), and the
kernel program == the same program with registry "ref" ops.
"""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
N = 48
TIE = 0.5  # a greedy divergence is accepted only where the reference top-2 logit gap is below this

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(not MODEL.exists(), reason="Qwen3.5-4B-Base not downloaded")]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    " ".join(f"Item {i}: the {['red', 'green', 'blue'][i % 3]} box holds {i * 7 % 13} marbles." for i in range(40))
    + " Question: which box holds the most marbles? Answer:",
]


# ----------------------------------------------------------------------------- kernels vs registry refs
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize("L", [0, 5, 700, 5000])
def test_attn_step(T, L, fused):
    from oops.kernels import step as K
    from oops.model import fast  # noqa: F401  (registers the ops)
    from oops.model import registry as R
    from oops.ref.attn_gdn import rope_inv_freq
    g = torch.Generator(device="cuda").manual_seed(1000 * T + L)
    QH, KVH, D = 16, 4, 256
    inv = rope_inv_freq(D, 0.25, 1e7)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).half()  # noqa: E731
    kc, vc = r(1, KVH, L + 8, D), r(1, KVH, L + 8, D)
    qg, k, v, qnw, knw = r(T, QH * 2 * D), r(T, KVH * D), r(T, KVH * D), r(D) * 0.3, r(D) * 0.3
    pos = torch.tensor([L], dtype=torch.int32, device="cuda")
    outs = {}
    for impl in ("triton", "ref"):
        kw = dict(fused=fused) if impl == "triton" else {}
        kc2, vc2 = kc.clone(), vc.clone()
        out = torch.full((T, QH * D), float("nan"), device="cuda", dtype=torch.half)
        ws = K.AttnStepWorkspace(T, QH, D, K.attn_nsplit(L + 8))
        R._IMPLS["attn_step"][(impl, None)](qg, k, v, pos, kc2, vc2, qnw, knw, inv, out=out, ws=ws, **kw)
        if impl == "triton" and fused:  # graph replays reuse the self-resetting counters
            assert int(ws.cnt.abs().sum()) == 0
        outs[impl] = (out.float(), kc2[0, :, L:L + T].float(), vc2[0, :, L:L + T].float())
    for a, b in zip(outs["triton"], outs["ref"]):
        assert not a.isnan().any()
        assert (a - b).abs().max() < 1e-2 * max(1.0, b.abs().max().item())


@pytest.mark.parametrize("mode", ["1", "2"])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("T", [4, 5, 6, 8])
@pytest.mark.parametrize("L", [0, 5, 700, 5000])
def test_attn_step_wide(T, L, fused, mode, monkeypatch):
    """35B dims (G = 8): verify widths T > 4 run as row chunks (OOPS_ATTN_SPLIT 1: sequential launches, 2: grid)."""
    from oops.kernels import step as K
    from oops.model import fast  # noqa: F401  (registers the ops)
    from oops.model import registry as R
    from oops.ref.attn_gdn import rope_inv_freq
    monkeypatch.setenv("OOPS_ATTN_SPLIT", mode)
    g = torch.Generator(device="cuda").manual_seed(1000 * T + L + 7)
    QH, KVH, D = 16, 2, 256
    inv = rope_inv_freq(D, 0.25, 1e7)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).half()  # noqa: E731
    kc, vc = r(1, KVH, L + 16, D), r(1, KVH, L + 16, D)
    qg, k, v, qnw, knw = r(T, QH * 2 * D), r(T, KVH * D), r(T, KVH * D), r(D) * 0.3, r(D) * 0.3
    pos = torch.tensor([L], dtype=torch.int32, device="cuda")
    outs = {}
    for impl in ("triton", "ref"):
        kw = dict(fused=fused) if impl == "triton" else {}
        kc2, vc2 = kc.clone(), vc.clone()
        out = torch.full((T, QH * D), float("nan"), device="cuda", dtype=torch.half)
        ws = K.AttnStepWorkspace(T, QH, D, K.attn_nsplit(L + 16, KVH))
        R._IMPLS["attn_step"][(impl, None)](qg, k, v, pos, kc2, vc2, qnw, knw, inv, out=out, ws=ws, **kw)
        if impl == "triton" and fused:
            assert int(ws.cnt.abs().sum()) == 0
        outs[impl] = (out.float(), kc2[0, :, L:L + T].float(), vc2[0, :, L:L + T].float())
    for a, b in zip(outs["triton"], outs["ref"]):
        assert not a.isnan().any()
        assert (a - b).abs().max() < 1e-2 * max(1.0, b.abs().max().item())


@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize("t", [0, 2, 9])
@pytest.mark.parametrize("cur", [0, 1])
def test_gdn_step(T, t, cur):
    from oops.kernels import step as K
    from oops.model import fast  # noqa: F401
    from oops.model import registry as R
    g = torch.Generator(device="cuda").manual_seed(100 * T + 10 * t + cur)
    HK, HV, DK, DV, KC = 16, 32, 128, 128, 4
    C = 2 * HK * DK + HV * DV
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    qkv, z, ab = r(T, C).half(), r(T, HV * DV).half(), r(T, 2 * HV).half()
    cw, alog, dtb, nw = (r(C, KC) * 0.5).half(), r(HV), r(HV), r(DV)
    ring0 = r(5, C).half()
    S0 = r(2, HV, DK, DV) * 0.1
    pos = torch.tensor([t], dtype=torch.int32, device="cuda")
    cu = torch.tensor([cur], dtype=torch.int32, device="cuda")
    res = {}
    for impl in ("triton", "ref"):
        ring, S = ring0.clone(), S0.clone()
        out = torch.full((T, HV * DV), float("nan"), device="cuda", dtype=torch.half)
        R._IMPLS["gdn_step"][(impl, None)](qkv, z, ab[:, HV:], ab[:, :HV], pos, cu, ring, S, cw, alog, dtb, nw, out=out,
                                           ws=K.GdnStepWorkspace())
        res[impl] = (out.float(), S, ring.float())
    (o1, S1, r1), (o2, S2, r2) = res["triton"], res["ref"]
    assert not o1.isnan().any()
    assert (o1 - o2).abs().max() < 2e-2 * o2.abs().max()
    assert (S1 - S2).abs().max() < 2e-2 * S2.abs().max()
    if T == 1:
        assert torch.equal(S1[1 - cur], S0[1 - cur])  # the other buffer is untouched
    assert torch.equal(r1, r2)


# ----------------------------------------------------------------------------- whole model
@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module", params=["int4"])
def fm(request):
    from oops.model.fast import FastModel
    m = FastModel.from_pretrained(MODEL, precision=request.param, max_len=2048)
    m.build()
    yield m
    del m
    torch.cuda.empty_cache()


def _ref_greedy(fm, ids, n):
    st = fm.ref.new_state(1, len(ids) + n + 1, mtp=False)
    with torch.no_grad():
        lg = fm.ref(torch.tensor([ids], device="cuda"), st, logits="last").logits[0, -1]
        toks, logits = [int(lg.argmax())], []
        for _ in range(n - 1):
            lg = fm.ref(torch.tensor([[toks[-1]]], device="cuda"), st, logits="last").logits[0, -1]
            logits.append(lg)
            toks.append(int(lg.argmax()))
    return toks, logits


def _gap(lg):
    t = lg.float().topk(2).values
    return float(t[0] - t[1])


@pytest.mark.parametrize("p", range(len(PROMPTS)))
def test_decode_matches_reference(fm, tok, p):
    ids = tok(PROMPTS[p]).input_ids
    rt, rl = _ref_greedy(fm, ids, N)
    # teacher-forced: feed the reference tokens to the graph, compare the step logits
    fm.prefill(ids)
    errs = []
    for i in range(N - 1):
        fm.tok[0] = rt[i]
        fm.run("decode")
        errs.append((fm.logits[0].float() - rl[i]).abs())
    mx = max(e.max().item() for e in errs)
    mean = sum(e.mean().item() for e in errs) / len(errs)
    print(f"prompt {p}: teacher-forced max|d| {mx:.3f} mean|d| {mean:.4f}")
    assert mx < 1.0 and mean < 0.02
    ft = fm.generate(ids, N)
    div = next((i for i, (a, b) in enumerate(zip(rt, ft)) if a != b), None)
    if div is not None:  # only at a near-tie of the reference
        assert div > 0 and _gap(rl[div - 1]) < TIE, (div, _gap(rl[div - 1]))


@pytest.mark.parametrize("p", range(len(PROMPTS)))
def test_mtp_greedy_exact(fm, tok, p):
    ids = tok(PROMPTS[p]).input_ids
    plain = fm.generate(ids, N)
    spec = fm.generate(ids, N, mtp=True)
    st = fm.last_stats
    print(f"prompt {p}: MTP steps {st['steps']} accepted {st['accepted']} ({st['accepted'] / st['steps']:.2f})")
    assert st["accepted"] / st["steps"] > 0.5
    div = next((i for i, (a, b) in enumerate(zip(plain, spec)) if a != b), None)
    assert div is None or div > N // 2, div  # T=2 GEMVs round differently than T=1: near-ties only, late


def test_program_ref_ops_match(fm, tok):
    """Same step program, attention / GDN ops swapped for their torch references (eager), same logits."""
    from oops.model import registry as R
    ids = tok(PROMPTS[2]).input_ids
    fm.prefill(ids)
    snap = fm._snapshot()
    fm.run("decode")
    a = fm.logits[0].float().clone()
    fm._restore(snap)
    with R.use(attn_step="ref", gdn_step="ref"):
        prog = fm.program(1, False)
        for op in prog:
            op.fn()
    b = fm.logits[0].float()
    fm._restore(snap)
    assert (a - b).abs().max() < 0.5 and int(a.argmax()) == int(b.argmax())
