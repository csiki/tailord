"""oops.model reference runner vs HF transformers on Qwen3.5-4B-Base (bf16).

HF reference results are computed first (model then freed) so peak memory stays ~10 GB.

Two parameter modes:
  keep_fp32=False  A_log / GDN norm weight cast to bf16 like HF does -> prefill must match HF (near) bit-exactly;
                   used by all tests below (the `model` fixture).
  keep_fp32=True   (default of from_pretrained) checkpoint fp32 tensors stay fp32 -> within bf16 tolerance of HF.
                   Note: at a few "fragile" positions both bf16 variants differ from an all-fp32 run by up to ~10
                   logits (measured: HF/bf16-params max 9.6, fp32-params max 6.0 on the 571-token prompt), so the
                   tolerance check is on the fraction of positions, not the global max.
Checks: prefill logits (all positions), 64 greedy decode steps with identical tokens (batch 1 and a ragged batch
of 3), decode logits close, chunked prefill == one-shot prefill, MTP head sanity, registry overrides, sliced
(pruned) student loading.
"""
import gc
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
N_DECODE = 64

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(not MODEL.exists(), reason="Qwen3.5-4B-Base not downloaded")]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Gated DeltaNet is a linear attention variant that combines the delta rule with gating. In this "
    "article we explain how the recurrent state is updated and why the chunked form is efficient on GPUs.",
    # long enough for several 64-token FLA chunks
    " ".join(f"Item {i}: the {['red', 'green', 'blue'][i % 3]} box holds {i * 7 % 13} marbles." for i in range(40))
    + " Question: which box holds the most marbles? Answer:",
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def hf_ref(tok):
    """Per prompt: prefill logits [T, V] (bf16, CPU), greedy tokens [N], decode-step logits [N, V] (fp32, CPU)."""
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    refs = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt").input_ids.cuda()
            logits = hf(ids).logits[0]
            g = hf.generate(ids, max_new_tokens=N_DECODE, do_sample=False, output_logits=True,
                            return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
            refs.append({"ids": ids.cpu(), "prefill": logits.to(torch.bfloat16).cpu(),
                         "tokens": g.sequences[0, ids.shape[1]:].cpu(),
                         "step_logits": torch.stack([x[0].float() for x in g.logits]).cpu()})
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    return refs


@pytest.fixture(scope="module")
def model(hf_ref):  # depends on hf_ref so HF is freed before we load
    from oops.model import OopsModel
    m = OopsModel.from_pretrained(MODEL, keep_fp32=False)
    yield m
    del m
    gc.collect()
    torch.cuda.empty_cache()


def _close(a, b, what, atol_max=1.0, atol_mean=0.05, max_frac_over=0.0):
    """bf16-tolerance logits check: mean |diff|, the fraction of positions whose max |diff| exceeds atol_max
    (<= max_frac_over), and argmax agreement (returned)."""
    a, b = a.float().cuda(), b.float().cuda()
    d = (a - b).abs()
    pos_max = d.reshape(-1, d.shape[-1]).amax(-1)
    frac = (pos_max > atol_max).float().mean().item()
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"{what}: max|d|={d.max():.3f} mean|d|={d.mean():.4f} frac(pos max|d|>{atol_max})={frac:.4f} "
          f"argmax-agree={agree:.4f} scale={b.abs().max():.1f}")
    assert d.mean() < atol_mean and frac <= max_frac_over, what
    return agree


def test_prefill_logits_fp32_params(hf_ref):
    """Default loading (fp32 A_log / GDN norm kept): bf16 tolerance vs HF. Runs before the `model` fixture."""
    from oops.model import OopsModel
    m = OopsModel.from_pretrained(MODEL, load_mtp=False)
    assert m.layers[0].mixer.A_log.dtype == torch.float32
    try:
        for r in hf_ref:
            with torch.no_grad():
                out = m(r["ids"].cuda(), m.new_state(1, r["ids"].shape[1]))
            agree = _close(out.logits[0], r["prefill"], f"fp32-params prefill T={r['ids'].shape[1]}",
                           max_frac_over=0.05)
            assert agree >= 0.97
    finally:
        del m
        gc.collect()
        torch.cuda.empty_cache()


def test_prefill_logits(model, hf_ref):
    """HF-compatible parameter dtypes: same kernels, same rounding -> (near) bit-exact."""
    for r in hf_ref:
        st = model.new_state(1, r["ids"].shape[1] + 8)
        with torch.no_grad():
            out = model(r["ids"].cuda(), st)
        agree = _close(out.logits[0], r["prefill"], f"prefill T={r['ids'].shape[1]}", atol_max=0.05,
                       atol_mean=1e-3)
        assert agree == 1.0


TIE_MARGIN = 0.25  # HF top1 - top2 logit gap below which a greedy flip is a bf16 tie (2 ulp at |logit| ~ 20-30)


def _greedy(model, ids, rows=None, state=None):
    """Free-running greedy decode of N_DECODE tokens. Returns tokens [N] and step logits [N, V]."""
    st = state or model.new_state(1, ids.shape[1] + N_DECODE)
    with torch.no_grad():
        logits = [model(ids.cuda(), st, logits="last").logits[0, -1]]
        toks = [logits[-1].argmax()]
        for _ in range(N_DECODE - 1):
            logits.append(model(toks[-1].view(1, 1), st).logits[0, -1])
            toks.append(logits[-1].argmax())
    return torch.stack(toks).cpu(), torch.stack(logits).cpu()


def _check_greedy(toks, r, what, exact):
    n_eq = int((toks == r["tokens"]).cumprod(0).sum())
    if n_eq < N_DECODE:
        top2 = r["step_logits"][n_eq].topk(2).values
        margin = float(top2[0] - top2[1])
        print(f"{what}: greedy diverged at step {n_eq}, HF top-2 margin there {margin:.3f}")
        assert not exact and margin <= TIE_MARGIN, f"{what}: diverged at step {n_eq} (margin {margin:.3f})"
    return n_eq


def test_greedy_decode_bitexact_with_fla_step(model, hf_ref):
    """With the GDN decode step swapped (via the registry) for FLA's fused recurrent kernel -- what HF uses -- the
    whole prefill + 64-step greedy decode is bit-identical to HF."""
    from oops.model import use
    with use(gdn_decode="fla"):
        for r in hf_ref:
            toks, logits = _greedy(model, r["ids"])
            _close(logits, r["step_logits"], f"fla-step decode T0={r['ids'].shape[1]}", atol_max=1e-3, atol_mean=1e-4)
            _check_greedy(toks, r, "fla-step", exact=True)


def test_greedy_decode_reference(model, hf_ref):
    """Reference torch GDN step: teacher-forced step logits within bf16 tolerance; argmax flips only at bf16 ties;
    free-running greedy identical for 64 steps (or diverging only at a tie)."""
    full = 0
    for r in hf_ref:
        st = model.new_state(1, r["ids"].shape[1] + N_DECODE)
        with torch.no_grad():  # teacher-forced on HF's tokens
            lg = [model(r["ids"].cuda(), st, logits="last").logits[0, -1]]
            lg += [model(t.view(1, 1).cuda(), st).logits[0, -1] for t in r["tokens"][:-1]]
        lg = torch.stack(lg).cpu()
        _close(lg, r["step_logits"], f"ref-step decode (teacher-forced) T0={r['ids'].shape[1]}", max_frac_over=0.0)
        top2 = r["step_logits"].topk(2, -1).values
        flips = lg.argmax(-1) != r["tokens"]
        assert bool(((top2[:, 0] - top2[:, 1])[flips] <= TIE_MARGIN).all()), "argmax flip at a non-tie"
        toks, _ = _greedy(model, r["ids"])
        full += _check_greedy(toks, r, f"ref-step T0={r['ids'].shape[1]}", exact=False) == N_DECODE
    assert full >= len(hf_ref) - 1


def test_greedy_decode_ragged_batch(model, hf_ref):
    """3 prompts of different length in one batch: rows prefilled one at a time, then batched decode
    (per-row positions / KV lengths / masks)."""
    from oops.model import use
    rs = hf_ref[:3]
    L = max(r["ids"].shape[1] for r in rs) + N_DECODE
    st = model.new_state(len(rs), L)
    with torch.no_grad(), use(gdn_decode="fla"):
        first = [model(r["ids"].cuda(), st, rows=[i], logits="last").logits[0, -1] for i, r in enumerate(rs)]
        tok = torch.stack(first).argmax(-1)
        out, lg = [tok], [torch.stack(first)]
        for _ in range(N_DECODE - 1):
            l = model(tok[:, None], st, logits="last").logits[:, -1]
            tok = l.argmax(-1)
            out.append(tok), lg.append(l)
    out, lg = torch.stack(out, 1).cpu(), torch.stack(lg, 1).cpu()
    assert st.lengths.tolist() == [r["ids"].shape[1] + N_DECODE - 1 for r in rs]
    for i, r in enumerate(rs):
        n = _check_greedy(out[i], r, f"ragged row {i}", exact=False)
        _close(lg[i, :n], r["step_logits"][:n], f"ragged row {i} decode")


def test_chunked_prefill_matches_oneshot(model, hf_ref):
    ids = hf_ref[3]["ids"].cuda()
    T = ids.shape[1]
    with torch.no_grad():
        a = model(ids, model.new_state(1, T)).logits[0]
        st = model.new_state(1, T)
        parts = [model(ids[:, s:e], st).logits[0] for s, e in [(0, 100), (100, 101), (101, 230), (230, T)]]
    _close(torch.cat(parts), a, "chunked vs one-shot", max_frac_over=0.05)


def test_mtp_head(model, hf_ref):
    """The MTP draft should predict the main model's token at i+2 most of the time (teacher-forced on greedy)."""
    acc = []
    for r in hf_ref:
        seq = torch.cat([r["ids"][0], r["tokens"]]).cuda()[None]
        st = model.new_state(1, seq.shape[1])
        with torch.no_grad():
            out = model(seq, st)
            main_next = out.logits[0].argmax(-1)                        # main prediction for i+1
            d = model.mtp(out.hidden[:, :-1], seq[:, 1:], st.extra["mtp"]).logits[0].argmax(-1)  # for i+2
        T0 = r["ids"].shape[1]
        acc.append((d[T0 - 1:] == main_next[T0:]).float().mean().item())  # over the generated region
    print("MTP draft acceptance (greedy, teacher-forced):", [f"{a:.2f}" for a in acc])
    assert sum(acc) / len(acc) > 0.5


def test_registry_override(model, hf_ref):
    from oops.model import register, use
    from oops.model.ref_ops import rmsnorm
    calls = []

    @register("rmsnorm", impl="spy", dtype=torch.bfloat16)
    def spy(x, w, eps, offset=0.0):
        calls.append(x.shape)
        return rmsnorm(x, w, eps, offset)

    ids = hf_ref[0]["ids"].cuda()
    with torch.no_grad():
        base = model(ids, model.new_state(1, 64)).logits
        with use(rmsnorm="spy"):
            alt = model(ids, model.new_state(1, 64)).logits
    assert len(calls) == 2 * 32 + 1 + 2 * 8 and torch.equal(base, alt)


def test_sliced_student(model, hf_ref):
    """Student = parent with layer 1 FFN pruned to 4096, layer 3 attention to 2 kv heads (8 q heads), layer 4 GDN
    to 8 k / 16 v heads, layer 5 mixer no-op. Loads by slicing; runs prefill + decode; weights match the slice."""
    import copy

    from oops.ir.archspec import OpSpec
    from oops.model import OopsModel
    spec = copy.deepcopy(model.spec)
    spec.layers[1].channel.hp["f"] = 4096
    spec.layers[3].mixer.hp.update(n_h=8, n_kv=2)
    spec.layers[4].mixer.hp.update(n_k=8, n_v=16)
    spec.layers[5].mixer = OpSpec("NoOp")
    spec.mtp_heads, spec.mtp_layer = 0, None
    ffn_idx = torch.randperm(9216)[:4096].sort().values
    stu = OopsModel.from_pretrained(MODEL, spec=spec, select={1: {"ffn": ffn_idx.tolist()}, 3: {"kv_heads": [1, 3]}})
    try:
        L = model.layers
        assert torch.equal(stu.layers[1].ffn.down, L[1].ffn.down[:, ffn_idx.cuda()])
        a, b = stu.layers[3].mixer, L[3].mixer
        assert torch.equal(a.k_proj, b.k_proj.view(4, 256, -1)[[1, 3]].reshape(512, -1))
        assert torch.equal(a.q_proj, b.q_proj.view(16, 512, -1)[[4, 5, 6, 7, 12, 13, 14, 15]].reshape(4096, -1))
        g, h = stu.layers[4].mixer, L[4].mixer
        assert torch.equal(g.A_log, h.A_log.view(16, 2)[:8].reshape(-1))
        assert torch.equal(g.conv_w[:1024], h.conv_w[:1024]) and torch.equal(g.conv_w[1024:2048], h.conv_w[2048:3072])
        assert stu.layers[5].mixer is None
        # per-layer overrides must not leak into other layers (spec slots are not aliased)
        assert stu.layers[0].ffn.f == 9216 and stu.layers[7].mixer.n_kv == 4 and stu.layers[6].mixer.n_v == 32
        ids = hf_ref[0]["ids"].cuda()
        toks = stu.generate(ids, 8)
        assert toks.shape == (1, 8)
    finally:
        del stu
        torch.cuda.empty_cache()
