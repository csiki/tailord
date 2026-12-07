"""CPU-only tests for oops.perf.expert_cache (expert residency simulator)."""
import numpy as np
import pytest

from oops.perf.expert_cache import (CachePolicy, Machine, MoEModel, SyntheticRouting, expert_slots, flash_next,
                                    pair_frequency, prefill_tok_s, qwen38_27b, read_strata_trace, simulate,
                                    static_coverage, touched_fraction, write_strata_trace)


@pytest.fixture(scope="module")
def small():
    g = SyntheticRouting(n_layers=8, n_experts=64, top_k=4, topic_tokens=128, seed=0)
    return g, g.generate(256, seed=1), g.generate(512, seed=2)


def _model(eb=1e6, L=8, E=64, k=4):
    return MoEModel("toy", L, E, k, eb, 1e8, 1e9)


def test_routing_shape_and_distinct(small):
    _, prof, ev = small
    assert ev.shape == (512, 8, 4)
    assert all(len(set(ev[t, l])) == 4 for t in range(0, 512, 37) for l in range(8))
    assert pair_frequency(ev, 64).sum() == 512 * 8 * 4


def test_trace_roundtrip(tmp_path, small):
    _, _, ev = small
    p = tmp_path / "routing.bin"
    write_strata_trace(p, ev[:50])
    back = read_strata_trace(p, n_layers=8, n_experts=64, top_k=4)
    assert np.array_equal(back, ev[:50])


def test_static_coverage_monotone(small):
    _, prof, ev = small
    c = static_coverage(prof, ev, 64, [0.1, 0.3, 0.6, 1.0])
    assert all(a <= b + 1e-12 for a, b in zip(c, c[1:])) and c[-1] == pytest.approx(1.0)


def test_all_resident_matches_roofline(small):
    _, prof, ev = small
    m, h = _model(), Machine(vram_bytes=1e12)
    r = simulate(m, h, ev, profile_routes=prof, rows_per_window=1, tokens_per_window=1.0)
    assert r.hit_rate == 1.0 and r.slots == m.n_pairs
    t = m.dense_bytes / (h.gpu_bw * h.eff_dense) + m.n_layers * (h.t_fixed + m.top_k * m.expert_bytes /
                                                                 (h.gpu_bw * h.eff_expert)) + h.t_draft
    assert r.window_ms == pytest.approx(t * 1e3, rel=1e-6)


def test_hit_rate_and_speed_grow_with_slots(small):
    _, prof, ev = small
    m, h = _model(), Machine()
    res = [simulate(m, h, ev, profile_routes=prof, slots=s, policy=CachePolicy(kind="static")) for s in (64, 192, 384)]
    assert res[0].hit_rate < res[1].hit_rate < res[2].hit_rate
    assert res[0].tok_s < res[1].tok_s < res[2].tok_s


def test_adaptive_beats_static_under_drift(small):
    g, prof, _ = small
    ev = SyntheticRouting(n_layers=8, n_experts=64, top_k=4, topic_tokens=10 ** 9, topic_sigma=1.5, seed=0).generate(
        1024, seed=5)
    m, h = _model(), Machine()
    st = simulate(m, h, ev, profile_routes=prof, slots=128, policy=CachePolicy(kind="static"), warmup_windows=32)
    ad = simulate(m, h, ev, profile_routes=prof, slots=128, policy=CachePolicy(kind="adaptive"), warmup_windows=32)
    assert ad.hit_rate > st.hit_rate


def test_slower_host_is_slower(small):
    _, prof, ev = small
    m = _model()
    fast = simulate(m, Machine(host_bw=80e9), ev, profile_routes=prof, slots=128, policy=CachePolicy(kind="static"))
    slow = simulate(m, Machine(host_bw=20e9), ev, profile_routes=prof, slots=128, policy=CachePolicy(kind="static"))
    assert slow.tok_s < fast.tok_s and slow.hit_rate == fast.hit_rate


def test_presets_and_dense_and_prefill(small):
    h = Machine.ours()
    assert 3.0e9 < h.pcie_bw < 3.6e9                      # gen3 x4 from constants.yaml (or the default)
    assert 12000 < expert_slots(flash_next("Q2_0", dense="int4"), h) < 16000
    d = simulate(qwen38_27b(), h, None)
    assert 100 < d.tok_s < 200
    _, _, ev = small
    assert 0 < touched_fraction(ev, 64, 64) < touched_fraction(ev, 64, 256) <= 1
    m = _model()
    slow = prefill_tok_s(m, Machine(pcie_bw=3.3e9), 4096, 1024, ev, slots=64)
    fast = prefill_tok_s(m, Machine(pcie_bw=25e9), 4096, 1024, ev, slots=64)
    assert slow < fast
