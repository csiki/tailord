"""Exact speculative sampling on the fast path (oops.kernels.step "exact speculative sampling",
FastModel.generate_spec(sampling="spec" | "spec1"); design: docs/spec_sampling.md).

Kernel-level (tiny VRAM, no model; `pytest --noconftest tests/test_spec_sampling.py`):
  * the whole drafter + verifier chain (3 drafts, T = 4) on synthetic logits, 20k+ trials captured in one CUDA graph:
    the emitted token at every reached position is distributed as the target softmax (chi-square vs the analytic
    distribution and vs plain Gumbel-max sampling), at temperature 1 and 0.7, for "spec" (draft q) and "spec1"
    (one-hot drafts); the measured acceptance rate equals sum_v min(p, q) (resp. p(argmax q));
  * determinism given the seed; q bookkeeping (qbuf / qd) equals torch's softmax.
Model-level (OOPS_TEST_MODEL=1, Qwen3.5-4B int4, ~4 GB, run with the GPU lock / conftest):
  * greedy decoding is bitwise unchanged by the mode; sampled runs are deterministic per seed; auto-k, n-gram,
    pmin and the id-prefix head run on the new verifier.
"""
import os
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
QCKPT = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


# ----------------------------------------------------------------------------- synthetic chain
class Chain:
    """Drafter (3 draft steps over a ranked 'head' of Nd ids) + verifier (T = 4 rows) on fixed logits, one trial
    = one CUDA graph replay; the seed buffer selects the noise."""

    def __init__(self, mode: str, temp: float, V: int = 20000, Nd: int = 5000, k: int = 3, scale: float = 2.5,
                 seed0: int = 0, prefix_head: bool = False):
        from oops.kernels import step as K
        self.K, self.mode, self.k, self.T = K, mode, k, k + 1
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(seed0)
        self.logits = (torch.randn(self.T, V, device=dev, generator=g) * scale).half()
        if prefix_head:
            self.idmap, ids = None, torch.arange(Nd, device=dev)
        else:
            top = self.logits.float().max(0).values.topk(Nd).indices  # the heavy ids, like the ranked head
            ids = top[torch.randperm(Nd, device=dev, generator=g)]
            self.idmap = ids.to(torch.int32).contiguous()
        self.ids = ids
        self.dl = [None] + [(self.logits[i - 1, ids].float() + 0.6 * torch.randn(Nd, device=dev, generator=g)).half()
                            for i in range(1, k + 1)]
        self.V, self.Nd = V, Nd
        z = lambda *sh, dt=torch.int32: torch.zeros(*sh, dtype=dt, device=dev)  # noqa: E731
        self.tok, self.mtok = z(8, dt=torch.long), z(8, dt=torch.long)
        self.acc, self.pos, self.mpos, self.rep, self.nv, self.stop, self.nout = (z(1) for _ in range(7))
        self.seed = z(1)
        self.stats = z(40, dt=torch.long)
        self.outbuf = z(64, dt=torch.long)
        self.pmin = torch.zeros(1, device=dev)
        self.invt = torch.tensor([1.0 / temp], device=dev)
        self.am = K.ArgmaxWorkspace(self.T, V, dev)
        self.am_d = K.ArgmaxWorkspace(1, Nd, dev)
        self.logits_d = torch.zeros(1, Nd, dtype=torch.half, device=dev)
        self.qd = torch.ones(8, device=dev)
        self.qbuf = torch.zeros(8, Nd, device=dev)
        self.slotmap = None
        if self.idmap is not None:
            self.slotmap = torch.full((V,), -1, dtype=torch.int32, device=dev)
            self.slotmap[ids] = torch.arange(Nd, dtype=torch.int32, device=dev)
        self.plain = K.ArgmaxWorkspace(self.T, V, dev)
        for _ in range(2):
            self.trial()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.trial()

    def trial(self):
        K, T = self.K, self.T
        self.pos.fill_(1000)
        self.mpos.fill_(1000)
        self.nout.zero_()
        self.acc.zero_()
        self.stop.zero_()
        self.stats.zero_()
        self.tok[:1].fill_(7)
        spec_q = self.mode == "spec"
        for i in range(1, self.k + 1):
            self.logits_d.copy_(self.dl[i])
            K.sample_partial(self.logits_d, self.am_d, self.mpos, 2, self.seed, self.invt, self.idmap, spec_q,
                             conf=True, salt=K.SALT_D if spec_q else 0)
            K.draft_finalize(self.am_d, self.idmap, self.tok, i, self.mpos, self.pos, self.rep, self.acc, i == self.k,
                             self.nv, None, None, self.logits_d, self.invt, spec_q)
            if spec_q:
                K.draft_q(self.logits_d, self.am_d, self.invt, self.qbuf, self.qd, i)
        self.pos.fill_(1000)
        K.spec_stats(self.logits, self.am, self.invt)
        K.spec_residual(self.logits, self.am, self.pos, 1, self.seed, self.invt, self.tok, self.nv,
                        self.qbuf if spec_q else None, self.slotmap, 0 if self.slotmap is not None else self.Nd, T)
        K.verify_spec(self.logits, self.am, self.invt, self.seed, self.tok, self.qd, self.mtok, self.acc, self.pos,
                      self.mpos, self.outbuf, self.nout, self.stats, self.nv, self.stop, T)
        # plain Gumbel-max sampling of the same rows (the reference sampler), independent noise stream
        K.sample_partial(self.logits, self.plain, self.pos, 1, self.seed, self.invt, None, True)

    def run(self, n: int, start: int = 0):
        """n trials -> (emitted tokens [n, T], accepted [n], plain samples [n, T])."""
        res = torch.zeros(n, self.T, dtype=torch.long, device="cuda")
        acc = torch.zeros(n, dtype=torch.int32, device="cuda")
        plain = torch.zeros(n, self.T, dtype=torch.long, device="cuda")
        rows = torch.arange(self.T, device="cuda")
        for s in range(n):
            self.seed.fill_(start + s)
            self.graph.replay()
            res[s] = self.mtok[:self.T]
            acc[s] = self.acc[0]
            plain[s] = self.plain.pi[rows, self.plain.pv.argmax(1)]
        torch.cuda.synchronize()
        return res.cpu(), acc.cpu(), plain.cpu()

    def p(self, j: int) -> torch.Tensor:
        return torch.softmax(self.logits[j].float() * self.invt, 0).cpu().double()

    def q(self, i: int) -> torch.Tensor:
        return torch.softmax(self.dl[i].float() * self.invt, 0).cpu().double()


def chi2_vs(counts: torch.Tensor, p: torch.Tensor) -> float:
    """Chi-square p-value of counts vs the distribution p (categories with expected < 5 pooled)."""
    from scipy.stats import chisquare
    n = counts.sum()
    exp = p * n
    keep = exp >= 5
    obs = torch.cat([counts[keep].double(), counts[~keep].double().sum()[None]])
    ex = torch.cat([exp[keep], exp[~keep].sum()[None]])
    ex = ex * (obs.sum() / ex.sum())
    return float(chisquare(obs.numpy(), ex.numpy()).pvalue)


def chi2_two(a: torch.Tensor, b: torch.Tensor, p: torch.Tensor) -> float:
    """Two-sample chi-square (contingency) of two count vectors, pooled on the expected mass of p."""
    from scipy.stats import chi2_contingency
    keep = p * min(a.sum(), b.sum()) >= 5
    ta = torch.cat([a[keep].double(), a[~keep].double().sum()[None]])
    tb = torch.cat([b[keep].double(), b[~keep].double().sum()[None]])
    return float(chi2_contingency(torch.stack([ta, tb]).numpy()).pvalue)


@pytest.mark.parametrize("temp", [1.0, 0.7])
@pytest.mark.parametrize("mode", ["spec", "spec1"])
def test_chain_output_distribution(mode, temp):
    """Emitted token at every reached position ~ target softmax; acceptance rate = sum min(p, q) / p(argmax q)."""
    c = Chain(mode, temp, scale=3.5 if mode == "spec1" else 2.5)  # one-hot drafts need peaked rows to reach depth
    n = 24000
    res, acc, plain = c.run(n)
    V, T = c.V, c.T
    assert (res >= 0).all() and (res < V).all()
    for j in range(T):
        reached = acc >= j
        ys = res[reached, j]
        counts = torch.bincount(ys, minlength=V)
        pv = chi2_vs(counts, c.p(j))
        pl = torch.bincount(plain[reached, j], minlength=V)
        p2 = chi2_two(counts, pl, c.p(j))
        print(f"{mode} T={temp} row {j}: n {int(reached.sum())} chi2 p {pv:.3f} (vs plain sampling {p2:.3f})")
        assert int(reached.sum()) >= (1000 if j < 2 else 200), (j, int(reached.sum()))
        assert pv > 1e-3, (mode, temp, j, pv)
        assert p2 > 1e-3, (mode, temp, j, p2)
    # acceptance at draft position 1 against the theory
    p0 = c.p(0)
    q1 = torch.zeros(V, dtype=torch.double)
    if mode == "spec":
        q1[c.ids.cpu()] = c.q(1)
        th = float(torch.minimum(p0, q1).sum())
    else:
        th = float(p0[c.ids.cpu()[int(c.dl[1].float().argmax())]])
    rate = float((acc >= 1).double().mean())
    print(f"{mode} T={temp}: P(accept d1) measured {rate:.4f} theory {th:.4f}")
    assert abs(rate - th) < 0.02, (rate, th)


def test_prefix_head_and_q_bookkeeping():
    """Id-prefix draft head (no slot map); qbuf / qd equal torch's tempered softmax at the drafted slot."""
    c = Chain("spec", 0.7, prefix_head=True)
    res, acc, plain = c.run(6000)
    counts = torch.bincount(res[:, 0], minlength=c.V)
    assert chi2_vs(counts, c.p(0)) > 1e-3
    c.seed.fill_(11)
    c.graph.replay()
    torch.cuda.synchronize()
    for i in range(1, c.k + 1):
        q = c.q(i).float()
        assert torch.allclose(c.qbuf[i].cpu(), q, atol=1e-6, rtol=1e-4)
        slot = int(c.tok[i])  # prefix head: slot == id
        assert abs(float(c.qd[i]) - float(q[slot])) < 1e-6


def test_deterministic_given_seed():
    c = Chain("spec", 1.0)
    a = c.run(64, start=500)
    b = c.run(64, start=500)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    d = c.run(64, start=600)
    assert not torch.equal(a[0], d[0])


def test_invalid_drafts_are_resampled():
    """Rows >= nv (cut-off / short n-gram override) ignore the stale draft: the emitted token is a plain sample."""
    c = Chain("spec", 1.0)
    K = c.K
    n, V = 8000, c.V
    res = torch.zeros(n, c.T, dtype=torch.long, device="cuda")
    acc = torch.zeros(n, dtype=torch.int32, device="cuda")
    for s in range(n):
        c.seed.fill_(s)
        c.graph.replay()  # drafts + verify (nv = 3)
        c.nv.fill_(1)      # now re-verify with only draft 1 valid
        c.nout.zero_()
        c.pos.fill_(1000)
        c.tok[:1].fill_(7)
        K.spec_stats(c.logits, c.am, c.invt)
        K.spec_residual(c.logits, c.am, c.pos, 1, c.seed, c.invt, c.tok, c.nv, c.qbuf, c.slotmap, 0, c.T)
        K.verify_spec(c.logits, c.am, c.invt, c.seed, c.tok, c.qd, c.mtok, c.acc, c.pos, c.mpos, c.outbuf, c.nout,
                      c.stats, c.nv, c.stop, c.T)
        res[s] = c.mtok[:c.T]
        acc[s] = c.acc[0]
    res, acc = res.cpu(), acc.cpu()
    assert int(acc.max()) <= 1
    reached = acc >= 1
    counts = torch.bincount(res[reached, 1], minlength=V)
    pv = chi2_vs(counts, c.p(1))
    print(f"row 1 with its draft invalid: n {int(reached.sum())} chi2 p {pv:.3f}")
    assert pv > 1e-3


# ----------------------------------------------------------------------------- whole model (opt-in)
needs_model = pytest.mark.skipif(not (os.environ.get("OOPS_TEST_MODEL") and MODEL.exists()),
                                 reason="set OOPS_TEST_MODEL=1 (Qwen3.5-4B, ~4 GB VRAM, GPU lock)")
PROMPTS = ["The capital of France is",
           "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"]
N = 96


@pytest.fixture(scope="module")
def fm():
    from oops.model.fast import FastModel
    m = FastModel.from_pretrained(MODEL, precision="int4", max_len=4096, qckpt=QCKPT if QCKPT.exists() else None,
                                  draft_rank=RANK if RANK.exists() else None)
    yield m
    del m
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


@needs_model
def test_model_greedy_untouched(fm, tok):
    ids = tok(PROMPTS[1]).input_ids
    ref = fm.generate_spec(ids, N, k=3)
    for mode in ("spec", "spec1"):
        out = fm.generate_spec(ids, N, k=3, sampling=mode)
        assert out == ref
    assert fm.spec_graph(3, 3, False, "spec") is fm.spec_graph(3, 3, False, "gumbel")  # same graph object
    os.environ["OOPS_SAMPLING"] = "spec"
    try:
        assert fm.generate_spec(ids, N, k="auto") == fm.generate_spec(ids, N, k="auto")
    finally:
        del os.environ["OOPS_SAMPLING"]


@needs_model
@pytest.mark.parametrize("mode", ["spec", "spec1"])
def test_model_sampled_deterministic_and_valid(fm, tok, mode):
    V = fm.spec.vocab
    for p, prompt in enumerate(PROMPTS):
        ids = tok(prompt).input_ids
        a = fm.generate_spec(ids, N, k=3, temperature=1.0, seed=p, sampling=mode)
        st = fm.last_stats
        b = fm.generate_spec(ids, N, k=3, temperature=1.0, seed=p, sampling=mode)
        assert a == b and all(0 <= t < V for t in a) and len(a) >= N // 2
        assert st["sampling"] == mode
        g = fm.generate_spec(ids, N, k=3, temperature=1.0, seed=p)
        print(f"{mode} prompt {p}: p_at {[round(x, 2) for x in st['p_at'][:3]]} tok/cycle "
              f"{st['gen'] / st['cycles']:.2f}; gumbel p_at {[round(x, 2) for x in fm.last_stats['p_at'][:3]]}")
        assert g != a  # a different coupling: different samples
        print(repr(tok.decode(a[:48])))


@needs_model
def test_model_paths(fm, tok):
    """auto-k, n-gram override, pmin cut-off, temperature 0.7 and the id-prefix head on the new verifier."""
    ids = tok(PROMPTS[1]).input_ids
    V = fm.spec.vocab
    for kw in (dict(k="auto"), dict(k="auto", ngram=4), dict(k=5, pmin=0.3), dict(k=2, temperature=0.7)):
        kw = dict(dict(temperature=1.0, seed=3, sampling="spec"), **kw)
        out = fm.generate_spec(ids, N, **kw)
        assert all(0 <= t < V for t in out) and out == fm.generate_spec(ids, N, **kw), kw
    fm.set_draft_head(None, draft_vocab=98304)
    try:
        out = fm.generate_spec(ids, N, k=3, temperature=1.0, seed=1, sampling="spec")
        assert all(0 <= t < V for t in out)
    finally:
        fm.set_draft_head(RANK if RANK.exists() else None)
