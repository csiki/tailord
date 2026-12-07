"""CPU-only tests for oops.spec.ngram (suffix drafter port of Strata's suffix_drafter_test.cpp + draft policy)."""
import random

from oops.spec.ngram import DraftPolicy, SuffixDrafter, replay_lookup


def test_repeat_proposes_continuation():
    d = SuffixDrafter()
    d.append(list(range(10, 21)))
    d.append([10, 11, 12])
    out = d.propose(5)
    assert out == [13, 14, 15, 16, 17] and d.last_match == 3


def test_no_match():
    d = SuffixDrafter()
    d.append([1, 2, 3, 4, 5, 6, 7])
    assert d.propose(4) == []


def test_longest_match_beats_recent():
    d = SuffixDrafter()
    d.append([7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3])
    assert d.propose(2) == [100, 101] and d.last_match == 5


def test_min_match():
    d = SuffixDrafter(min_match=4)
    d.append([1, 2, 3, 9, 5, 2, 3])
    assert d.propose(2) == []


def test_periodic():
    d = SuffixDrafter()
    d.append([1, 2, 3] * 3)
    out = d.propose(6)
    assert len(out) >= 3 and out[:3] == [1, 2, 3]


def test_lookup_chain():
    d = SuffixDrafter()
    hist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2]
    d.append(hist)
    assert d.propose_after([3, 4], 3) == [5, 6, 7] and d.last_match >= 4
    assert len(d) == len(hist)
    assert d.propose_after([99, 98, 97], 3) == []
    assert d.propose(3) == []
    assert d.propose_after([], 3) == d.propose(3)


def test_randomized_soundness():
    rng = random.Random(0)
    proposals = 0
    for _ in range(200):
        vocab, min_m = rng.randint(2, 7), rng.randint(3, 5)
        d = SuffixDrafter(min_m, rng.randint(4, 43))
        hist = []
        for _ in range(200):
            for _ in range(rng.randint(1, 3)):
                t = hist[-1 - rng.randrange(8)] if len(hist) > 8 and rng.random() < 1 / 3 else rng.randrange(vocab)
                hist.append(t)
                d.append(t)
            max_k = rng.randint(1, 8)
            extra = [rng.randrange(vocab) for _ in range(rng.randint(0, 3))]
            out = d.propose_after(extra, max_k) if extra and rng.random() < 0.5 else d.propose(max_k)
            assert len(out) <= max_k and len(d) == len(hist)
            if not out:
                continue
            proposals += 1
            assert d.last_match >= min_m
            seq = hist + extra
            assert any(seq[p + 1:p + 1 + len(out)] == out for p in range(len(seq) - 1))
    assert proposals > 1000


def test_policy_prefers_lookup_on_long_confident_matches():
    p = DraftPolicy()
    p.seed_costs({1: 3.0, 2: 3.4, 3: 3.8, 4: 4.2, 5: 4.6, 6: 5.0})
    for _ in range(50):                       # MTP-3 windows accept ~1.2 tokens: 2.2 per round
        p.observe(False, 4, 1)
    for _ in range(50):                       # long matches accept everything
        p.observe(True, 6, 5, match=30)
    pick = p.choose(t_mtp=4, lookup_k=5, match=30)
    assert pick.lookup and pick.t == 6
    for _ in range(200):                      # short matches never accept
        p.observe(True, 6, 0, match=3)
    assert not p.choose(t_mtp=4, lookup_k=5, match=3).lookup


def test_replay_lookup_copy_heavy_vs_novel():
    rng = random.Random(1)
    doc = [rng.randrange(1000) for _ in range(400)]
    copy = replay_lookup(doc + doc[100:300], 400, max_k=5)
    novel = replay_lookup(doc + [rng.randrange(1000) for _ in range(200)], 400, max_k=5)
    assert copy["tokens_per_round"] > 4.0          # a verbatim copy accepts the full width almost every round
    assert novel["tokens_per_round"] < 1.05
