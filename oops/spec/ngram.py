"""Suffix-match (prompt-lookup) drafter and a cost-aware MTP-vs-lookup draft policy. CPU only, no weights.

Port of Strata's `src/spec/suffix_drafter.cpp` and the core of `src/spec/draft_policy.cpp`
(third_party/ext/strata, commit c62d5e3, MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors), rewritten in
Python for our runtime. Behaviour kept: trigram index of the whole history (prompt + accepted tokens) with the WAYS = 4
most recent end positions per trigram; a proposal takes the longest backward match among those candidates (most
recent wins ties), proposes nothing below `min_match` (>= 3), and returns the tokens that followed that occurrence
(it may run into the current suffix, i.e. periodic text). `propose_after(extra)` = Strata's `--lookup-chain`: match
the history followed by the MTP head's draft, so the lookup continues where the MTP draft ends.

`DraftPolicy` chooses per verify round between the MTP window (depth t_mtp) and a lookup window of width k + 1, by
expected accepted tokens per millisecond: lookup acceptance is a per-token continuation probability q per match-length
bucket (<6, <12, <24, >=24 tokens; decayed counts with priors 0.75/0.88/0.93/0.96 worth 4 observations), the expected
tokens of a width-(k+1) window are 1 + q + ... + q^k, and window cost comes from measured round times (EMA) or a
shape prior. Lookup is chosen only when it beats the MTP rate by `margin`; an unmeasured width is probed a few times
when the match is confident (q >= 0.85). Strata measured code edits 6-11% faster with it, other text unchanged
(docs/HOW_IT_WORKS.md "Guess, then check").

Verification keeps greedy output exact; nothing here touches the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

WAYS = 4


class SuffixDrafter:
    def __init__(self, min_match: int = 3, max_match: int = 32):
        self.min_match = max(3, min_match)
        self.max_match = max(self.min_match, max_match)
        self.hist: list[int] = []
        self.index: dict[tuple[int, int, int], list[int]] = {}
        self.last_match = 0

    def reset(self) -> None:
        self.hist.clear()
        self.index.clear()
        self.last_match = 0

    def __len__(self) -> int:
        return len(self.hist)

    def append(self, tokens) -> None:
        """Add tokens to the history (the prompt, then every accepted token)."""
        if isinstance(tokens, int):
            tokens = (tokens,)
        h, idx = self.hist, self.index
        for t in tokens:
            h.append(int(t))
            end = len(h) - 1
            if end < 2:
                continue
            key = (h[end - 2], h[end - 1], h[end])
            pos = idx.get(key)
            if pos is None:
                idx[key] = [end]
            else:
                pos.insert(0, end)
                if len(pos) > WAYS:
                    pos.pop()

    def _propose(self, h: list[int], max_k: int) -> list[int]:
        self.last_match = 0
        n = len(h)
        if n < 4 or max_k <= 0:
            return []
        cur = n - 1
        cands = self.index.get((h[cur - 2], h[cur - 1], h[cur]))
        if not cands:
            return []
        best_end, best_len = 0, 0
        for p in cands:                                   # most recent first: ties keep the newer occurrence
            if p >= cur:
                continue
            ln = 0
            while ln < self.max_match and ln <= p and h[p - ln] == h[cur - ln]:
                ln += 1
            if ln > best_len:
                best_len, best_end = ln, p
        if best_len < self.min_match:
            return []
        self.last_match = best_len
        return h[best_end + 1: min(cur + 1, best_end + 1 + max_k)]

    def propose(self, max_k: int) -> list[int]:
        """Up to `max_k` proposed next tokens ([] = no match of at least min_match)."""
        return self._propose(self.hist, max_k)

    def propose_after(self, extra, max_k: int) -> list[int]:
        """As propose(), for the history followed by `extra` (e.g. the MTP draft); the index is not extended."""
        if not extra:
            return self.propose(max_k)
        return self._propose(self.hist + [int(t) for t in extra], max_k)


# ---------------------------------------------------------------------------------------------------------------
_SHAPE = [0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6]      # window cost by width, relative to T = 1 (prior)
_PRIOR_Q = [0.75, 0.88, 0.93, 0.96]
_PRIOR_N = 4.0


@dataclass
class Pick:
    t: int                 # verify width (rows) of the round
    lookup: bool = False   # True: draft = lookup proposal [:t-1]; False: MTP draft of depth t-1


@dataclass
class DraftPolicy:
    max_t: int = 8
    margin: float = 0.05
    cost_alpha: float = 0.1
    tok_alpha: float = 0.05
    decay: float = 0.97
    probes: int = 3
    cost: list = field(default_factory=lambda: [0.0] * 9)
    cost_n: list = field(default_factory=lambda: [0.0] * 9)
    tried: list = field(default_factory=lambda: [0.0] * 9)
    mtp_tok: list = field(default_factory=lambda: [0.0] * 9)
    mtp_n: list = field(default_factory=lambda: [0.0] * 9)
    ok: list = field(default_factory=lambda: [0.0] * 4)
    bad: list = field(default_factory=lambda: [0.0] * 4)

    @staticmethod
    def bucket(match: int) -> int:
        return 0 if match < 6 else 1 if match < 12 else 2 if match < 24 else 3

    def seed_costs(self, ms_by_width: dict[int, float], weight: float = 1.0) -> None:
        """Measured round times (e.g. from bench_fast verify widths) as a starting point."""
        for t, ms in ms_by_width.items():
            if 1 <= t <= 8 and ms > 0 and self.cost_n[t] == 0:
                self.cost[t], self.cost_n[t] = ms, weight

    def lookup_rate(self, match: int) -> float:
        b = self.bucket(match)
        return (self.ok[b] + _PRIOR_N * _PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + _PRIOR_N)

    def cost_ms(self, t: int) -> float:
        t = min(max(t, 1), 8)
        if self.cost_n[t] > 0:
            return self.cost[t]
        num = den = 0.0
        for u in range(1, 9):
            if self.cost_n[u] > 0:
                w = min(self.cost_n[u], 20.0)
                num += w * self.cost[u] * _SHAPE[t] / _SHAPE[u]
                den += w
        return num / den if den > 0 else _SHAPE[t]

    def mtp_tokens(self, t: int) -> float:
        return self.mtp_tok[t] if self.mtp_n[t] > 0 else 1.0 + 0.7 * (t - 1)

    def choose(self, t_mtp: int, lookup_k: int, match: int) -> Pick:
        p = Pick(t=min(max(t_mtp, 1), self.max_t))
        if lookup_k <= 0:
            return p
        base = self.mtp_tokens(p.t) / self.cost_ms(p.t)
        q = self.lookup_rate(match)
        e, qi, best, best_t = 1.0, 1.0, 0.0, 0
        kmax = min(lookup_k, self.max_t - 1)
        for k in range(1, kmax + 1):
            qi *= q
            e += qi
            r = e / self.cost_ms(k + 1)
            if r > best:
                best, best_t = r, k + 1
        t_full = kmax + 1
        if best_t > 0 and best > base * (1.0 + self.margin):
            return Pick(t=best_t, lookup=True)
        if t_full > p.t and self.cost_n[t_full] + self.tried[t_full] < self.probes and q >= 0.85:
            return Pick(t=t_full, lookup=True)         # measure a width a guessed cost would otherwise never try
        return p

    def observe(self, lookup: bool, t: int, accepted: int, match: int = 0, round_ms: float = 0.0) -> None:
        """After a round: `accepted` = accepted draft tokens (0..t-1), `round_ms` its measured time (0 = unknown)."""
        t = min(max(t, 1), 8)
        if round_ms > 0:
            a = max(self.cost_alpha, 1.0 / (self.cost_n[t] + 1.0))
            self.cost[t] = (1 - a) * self.cost[t] + a * round_ms if self.cost_n[t] > 0 else round_ms
            self.cost_n[t] += 1.0
        if lookup:
            self.tried[t] += 1.0
            b = self.bucket(match)
            self.ok[b] = self.decay * self.ok[b] + accepted
            self.bad[b] = self.decay * self.bad[b] + (1.0 if accepted < t - 1 else 0.0)
        else:
            got = accepted + 1.0
            self.mtp_tok[t] = (1 - self.tok_alpha) * self.mtp_tok[t] + self.tok_alpha * got if self.mtp_n[t] else got
            self.mtp_n[t] += 1.0


# ---------------------------------------------------------------------------------------------------------------
def replay_lookup(tokens, prompt_len: int, max_k: int = 5, min_match: int = 3) -> dict:
    """Teacher-forced lookup-only speculation over tokens[prompt_len:] (the reference continuation).

    Each round: propose up to max_k from the history; accepted = leading matches with the reference; the round emits
    accepted + 1 tokens (a round without a proposal is a plain 1-token step). Returns per-round statistics."""
    d = SuffixDrafter(min_match=min_match)
    d.append(tokens[:prompt_len])
    i, n = prompt_len, len(tokens)
    rounds = with_prop = acc_sum = prop_sum = 0
    by_bucket = [[0, 0, 0] for _ in range(4)]          # rounds, accepted, proposed
    while i < n:
        prop = d.propose(max_k)
        acc = 0
        while acc < len(prop) and i + acc < n and prop[acc] == tokens[i + acc]:
            acc += 1
        step = min(acc + 1, n - i)
        rounds += 1
        if prop:
            with_prop += 1
            acc_sum += acc
            prop_sum += len(prop)
            b = by_bucket[DraftPolicy.bucket(d.last_match)]
            b[0] += 1
            b[1] += acc
            b[2] += len(prop)
        d.append(tokens[i:i + step])
        i += step
    gen = n - prompt_len
    return dict(tokens=gen, rounds=rounds, rounds_with_proposal=with_prop, accepted=acc_sum, proposed=prop_sum,
                tokens_per_round=gen / max(rounds, 1), proposal_rate=with_prop / max(rounds, 1),
                accept_per_proposed=acc_sum / max(prop_sum, 1), by_bucket=by_bucket)
