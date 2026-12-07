"""MTP-k speculation on the fast path (oops.model.fast.FastModel.generate_spec).

Kernels: attention step for T up to 8 vs its torch reference; GDN rollback by replay bit-identical to stepping the
accepted tokens one by one with the snapshot kernel; Gumbel noise kernel == torch replica; Gumbel-max sampler
matches softmax (chi-square). Model: greedy MTP-k (k = 1..5, fixed and adaptive, reduced draft vocab) == plain
greedy; sampled MTP-k == plain sampling with the same seed (up to fp near-ties of the T-row verify).

Run with the GPU lock held:  .venv/bin/python scripts/run_locked.py -m pytest tests/test_spec_qwen35.py
"""
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
QCKPT = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"
N = 64

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(not MODEL.exists(), reason="Qwen3.5-4B-Base not downloaded")]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    " ".join(f"Item {i}: the {['red', 'green', 'blue'][i % 3]} box holds {i * 7 % 13} marbles." for i in range(40))
    + " Question: which box holds the most marbles? Answer:",
]


# ----------------------------------------------------------------------------- kernels
@pytest.mark.parametrize("T", [3, 5, 8])
@pytest.mark.parametrize("L", [0, 700, 5000])
@pytest.mark.parametrize("KVH", [4, 2])  # KVH 2 = 35B (G 8): T >= 5 takes the causal row-chunk split
def test_attn_step_wide(T, L, KVH):
    from oops.kernels import step as K
    from oops.model import fast  # noqa: F401
    from oops.model import registry as R
    from oops.ref.attn_gdn import rope_inv_freq
    g = torch.Generator(device="cuda").manual_seed(1000 * T + L)
    QH, D = 16, 256
    inv = rope_inv_freq(D, 0.25, 1e7)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).half()  # noqa: E731
    kc, vc = r(1, KVH, L + 16, D), r(1, KVH, L + 16, D)
    qg, k, v, qnw, knw = r(T, QH * 2 * D), r(T, KVH * D), r(T, KVH * D), r(D) * 0.3, r(D) * 0.3
    pos = torch.tensor([L], dtype=torch.int32, device="cuda")
    outs = {}
    for impl in ("triton", "ref"):
        kc2, vc2 = kc.clone(), vc.clone()
        out = torch.full((T, QH * D), float("nan"), device="cuda", dtype=torch.half)
        ws = K.AttnStepWorkspace(T, QH, D, K.attn_nsplit(L + 16))
        R._IMPLS["attn_step"][(impl, None)](qg, k, v, pos, kc2, vc2, qnw, knw, inv, out=out, ws=ws)
        outs[impl] = (out.float(), kc2[0, :, L:L + T].float(), vc2[0, :, L:L + T].float())
    for a, b in zip(outs["triton"], outs["ref"]):
        assert not a.isnan().any()
        assert (a - b).abs().max() < 1e-2 * max(1.0, b.abs().max().item())


def test_gdn_replay_bitexact():
    """Random verify widths / accept lengths: replay outputs of the accepted tokens and the folded state are
    bit-identical to the snapshot scheme (legacy kernel, accepted tokens stepped one at a time)."""
    from oops.kernels import step as K
    g = torch.Generator(device="cuda").manual_seed(7)
    HK, HV, DK, DV, KC, RS = 16, 32, 128, 128, 4, 12
    C = 2 * HK * DK + HV * DV
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    cw, alog, dtb, nw = (r(C, KC) * 0.5).half(), r(HV), r(HV), r(DV)
    ring0 = r(RS, C).half()
    S0 = r(HV, DK, DV) * 0.1
    # replay side
    S = S0.clone()
    ring = ring0.clone()
    pr = torch.zeros(K.PR_SLOTS, K.pr_width(HK, HV, DK, DV), device="cuda")
    pos = torch.tensor([3], dtype=torch.int32, device="cuda")
    rep = torch.zeros(1, dtype=torch.int32, device="cuda")
    ws = K.GdnStepWorkspace(HV, DV, T=8)
    # snapshot side
    Sr = torch.stack([S0.clone(), S0.clone()])
    ringr = ring0.clone()
    posr = pos.clone()
    cur = torch.zeros(1, dtype=torch.int32, device="cuda")
    wsr = K.GdnStepWorkspace(HV, DV)
    gen = torch.Generator().manual_seed(3)
    n_cmp = 0
    for cyc in range(60):
        T = int(torch.randint(1, 9, (1,), generator=gen))
        a = int(torch.randint(0, T, (1,), generator=gen))
        qkv, z, ab = r(T, C).half(), r(T, HV * DV).half(), r(T, 2 * HV).half()
        out = torch.empty(T, HV * DV, device="cuda", dtype=torch.half)
        K.gdn_step_replay(qkv, z, ab[:, HV:], ab[:, :HV], pos, rep, ring, pr, S, cw, alog, dtb, nw, out=out, ws=ws)
        for j in range(a + 1):  # snapshot scheme: the accepted tokens, one by one
            o1 = torch.empty(1, HV * DV, device="cuda", dtype=torch.half)
            K.gdn_step(qkv[j:j + 1], z[j:j + 1], ab[j:j + 1, HV:], ab[j:j + 1, :HV], posr, cur, ringr, Sr, cw, alog,
                       dtb, nw, out=o1, ws=wsr)
            posr += 1
            assert torch.equal(o1[0], out[j]), (cyc, T, a, j)
            n_cmp += 1
        pos += a + 1
        rep.fill_(a + 1)
    # fold the last accepted tokens: a T = 1 step stores the state at time pos
    qkv, z, ab = r(1, C).half(), r(1, HV * DV).half(), r(1, 2 * HV).half()
    K.gdn_step_replay(qkv, z, ab[:, HV:], ab[:, :HV], pos, rep, ring, pr, S, cw, alog, dtb, nw,
                      out=torch.empty(1, HV * DV, device="cuda", dtype=torch.half), ws=ws)
    assert int(pos) == int(posr)
    assert torch.equal(S, Sr[0]), (S - Sr[0]).abs().max()
    assert n_cmp > 100


def test_gumbel_kernel_matches_torch():
    from oops.kernels import step as K
    V, T = 5000, 3
    logits = torch.zeros(T, V, device="cuda", dtype=torch.half)
    pos = torch.tensor([12345], dtype=torch.int32, device="cuda")
    seed = torch.tensor([77], dtype=torch.int32, device="cuda")
    invt = torch.ones(1, device="cuda")
    ws = K.ArgmaxWorkspace(T, V, "cuda")
    K.sample_partial(logits, ws, pos, 1, seed, invt, None, True)
    ar = torch.arange(V, device="cuda")
    for row in range(T):
        g = K.gumbel_torch(77, torch.full_like(ar, 12345 + 1 + row), ar)
        best = int(ws.pv[row].argmax())
        assert int(ws.pi[row, best]) == int(g.argmax())
        assert abs(float(ws.pv[row].max()) - float(g.max())) < 1e-5


def test_gumbel_sampler_is_exact():
    """Gumbel-max over independent positions reproduces softmax(logits / temperature) (chi-square)."""
    from scipy.stats import chisquare

    from oops.kernels import step as K
    V, n, temp = 40, 8, 0.7
    gl = torch.Generator(device="cuda").manual_seed(0)
    base = torch.randn(V, device="cuda", generator=gl) * 1.5
    logits = base.half()[None].expand(n, V).contiguous()
    seed = torch.tensor([5], dtype=torch.int32, device="cuda")
    invt = torch.tensor([1.0 / temp], device="cuda")
    ws = K.ArgmaxWorkspace(n, V, "cuda")
    pos = torch.zeros(1, dtype=torch.int32, device="cuda")
    counts = torch.zeros(V, dtype=torch.long)
    reps = 4000
    for i in range(reps):
        pos.fill_(i * n)
        K.sample_partial(logits, ws, pos, 0, seed, invt, None, True)
        idx = ws.pi[torch.arange(n), ws.pv.argmax(1)].cpu()
        counts += torch.bincount(idx, minlength=V)
    p = torch.softmax(base.half().float() / temp, 0).cpu().double()
    exp = p * counts.sum()
    keep = exp > 5
    obs = torch.cat([counts[keep].double(), counts[~keep].double().sum()[None]])
    ex = torch.cat([exp[keep], exp[~keep].sum()[None]])
    ex = ex * (obs.sum() / ex.sum())
    stat, pval = chisquare(obs.numpy(), ex.numpy())
    print(f"chi2 {stat:.1f} p {pval:.3f} over {int(counts.sum())} samples")
    assert pval > 1e-3


# ----------------------------------------------------------------------------- whole model
@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def fm():
    from oops.model.fast import FastModel
    m = FastModel.from_pretrained(MODEL, precision="int4", max_len=4096, qckpt=QCKPT if QCKPT.exists() else None,
                                  draft_rank=RANK if RANK.exists() else None)
    yield m
    del m
    torch.cuda.empty_cache()


def _first_div(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


@pytest.mark.parametrize("p", range(len(PROMPTS)))
def test_spec_k_greedy_exact(fm, tok, p):
    ids = tok(PROMPTS[p]).input_ids
    plain = fm.generate_spec(ids, N, k=0)
    for k, kw in ((1, {}), (2, {}), (3, {}), (5, {}), ("auto", {}), (5, dict(pmin=0.3)), ("auto", dict(ngram=4))):
        spec = fm.generate_spec(ids, N, k=k, **kw)
        st = fm.last_stats
        print(f"prompt {p} k={k} {kw}: cycles {st['cycles']} tok/cycle {(st['gen']) / st['cycles']:.2f} "
              f"p_at {[round(x, 2) for x in st['p_at'][:5]]}")
        div = _first_div(plain, spec)
        assert div is None or div > N // 2, (k, kw, div)  # T-row GEMVs round differently: near-ties only, late


def test_spec_sampled_matches_plain_sampling(fm, tok, monkeypatch):
    """Gumbel coupling only (the 11-05 default "spec" = exact speculative sampling is not seed-coupled to plain)."""
    monkeypatch.setenv("OOPS_SAMPLING", "gumbel")
    ids = tok(PROMPTS[1]).input_ids
    n_same, n_tot = 0, 0
    for seed in range(4):
        plain = fm.generate_spec(ids, N, k=0, temperature=1.0, seed=seed)
        spec = fm.generate_spec(ids, N, k=3, temperature=1.0, seed=seed)
        st = fm.last_stats
        print(f"seed {seed}: accept/cycle {st['accepted'] / st['cycles']:.2f}")
        div = _first_div(plain, spec)
        n_same += div is None or div > N // 2
        n_tot += 1
        other = fm.generate_spec(ids, N, k=0, temperature=1.0, seed=seed + 100)
        assert other != plain  # the seed matters
    assert n_same >= n_tot - 1


def test_gdn_replay2_selfconsistent():
    """gdn_replay2 (the default "gdn_replay"): over random verify widths / accept lengths, the verify outputs of
    the accepted tokens and the folded state are bit-identical to stepping the same tokens with T = 1 through
    the same kernel (so MTP-k == plain greedy), and close to the legacy gdn_step_replay."""
    from oops.kernels import step as K
    g = torch.Generator(device="cuda").manual_seed(11)
    HK, HV, DK, DV, KC, RS = 16, 32, 128, 128, 4, 12
    C = 2 * HK * DK + HV * DV
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    cw, alog, dtb, nw = (r(C, KC) * 0.5).half(), r(HV), r(HV), r(DV)
    ring0 = r(RS, C).half()
    S0 = r(HV, DK, DV) * 0.1
    sides = []
    for _ in range(3):  # 0: replay2 verify, 1: replay2 T=1 steps, 2: legacy verify
        sides.append(dict(S=S0.clone(), ring=ring0.clone(), pr=torch.zeros(K.PR_SLOTS, K.pr_width(HK, HV, DK, DV), device="cuda"),
                          pos=torch.tensor([3], dtype=torch.int32, device="cuda"),
                          rep=torch.zeros(1, dtype=torch.int32, device="cuda"), ws=K.GdnStepWorkspace(HV, DV, T=8)))
    gen = torch.Generator().manual_seed(5)
    n_cmp = 0
    for cyc in range(40):
        T = int(torch.randint(1, 9, (1,), generator=gen))
        a = int(torch.randint(0, T, (1,), generator=gen))
        qkv, z, ab = r(T, C).half(), r(T, HV * DV).half(), r(T, 2 * HV).half()
        outs = []
        for si, fn in ((0, K.gdn_replay2), (2, K.gdn_step_replay)):
            d = sides[si]
            out = torch.empty(T, HV * DV, device="cuda", dtype=torch.half)
            fn(qkv, z, ab[:, HV:], ab[:, :HV], d["pos"], d["rep"], d["ring"], d["pr"], d["S"], cw, alog, dtb, nw,
               out=out, ws=d["ws"])
            d["pos"] += a + 1
            d["rep"].fill_(a + 1)
            outs.append(out)
        d = sides[1]
        for j in range(a + 1):
            o1 = torch.empty(1, HV * DV, device="cuda", dtype=torch.half)
            K.gdn_replay2(qkv[j:j + 1], z[j:j + 1], ab[j:j + 1, HV:], ab[j:j + 1, :HV], d["pos"], d["rep"], d["ring"],
                          d["pr"], d["S"], cw, alog, dtb, nw, out=o1, ws=d["ws"])
            d["pos"] += 1
            d["rep"].fill_(1)
            assert torch.equal(o1[0], outs[0][j]), (cyc, T, a, j)
            n_cmp += 1
        err = (outs[0][:a + 1].float() - outs[1][:a + 1].float()).abs().max() / outs[1].float().abs().max()
        assert err < 5e-3, (cyc, err)
    for d in sides:
        K.gdn_replay2(*[x[:1] for x in (r(1, C).half(), r(1, HV * DV).half())], *(lambda ab: (ab[:, HV:], ab[:, :HV]))(r(1, 2 * HV).half()),
                      d["pos"], d["rep"], d["ring"], d["pr"], d["S"], cw, alog, dtb, nw,
                      out=torch.empty(1, HV * DV, device="cuda", dtype=torch.half), ws=d["ws"])
    assert torch.equal(sides[0]["S"], sides[1]["S"])
    assert (sides[0]["S"] - sides[2]["S"]).abs().max() < 1e-4 * sides[2]["S"].abs().max()
    assert n_cmp > 60
