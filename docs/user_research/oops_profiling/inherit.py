"""Optional constraint: the child must be derivable from a parent checkpoint (default Qwen3-Next-80B-A3B),
with an estimated distillation "heal" cost in tokens. All token costs are ASSUMED orders of magnitude
from Minitron / Puzzle (prune+distill ~40x fewer tokens than scratch) and Jet-Nemotron PostNAS.
"""
from models import QWEN3_NEXT_80B

PARENT = QWEN3_NEXT_80B
HEAL_BUDGET = 100e9          # tokens; children above this are rejected when the constraint is on

BASE = 15e9                  # QAT to target bit-width + short logit-distillation heal (always paid)


def heal_tokens(g, p=PARENT):
    """Return estimated heal tokens, or None if g cannot be derived from p."""
    if g.vocab != p.vocab:                       # shared tokenizer needed for logit distillation
        return None
    if g.d > p.d or g.hq > p.hq or g.hkv > p.hkv or g.hd > p.hd:
        return None
    if g.hk > p.hk or g.hv > p.hv or g.dk > p.dk:
        return None
    if g.n_full > p.n_full or g.L > p.L:
        return None
    if g.E == 0 or g.E > p.E or g.f > p.f or g.fs > p.fs:
        return None
    t = BASE
    t += 40e9 * (1 - g.d / p.d)                               # hidden-width pruning
    t += 30e9 * (1 - g.L / p.L)                               # layer dropping
    if g.r != p.r:                                            # attention -> DeltaNet conversion (PostNAS-style)
        conv = max(0, g.n_lin - p.n_lin * g.L / p.L)
        t += 60e9 * conv / max(1, g.L)
    t += 20e9 * (1 - g.E / p.E)                               # expert pruning / merging
    t += 5e9 * abs(g.K - p.K) / p.K                           # router top-K change
    if g.f < p.f:
        t += 40e9 * (1 - g.f / p.f)                           # expert width pruning
    t += 10e9 * (1 - g.hq * g.hd / (p.hq * p.hd)) + 10e9 * (1 - g.hkv / p.hkv)
    t += 10e9 * (1 - (g.hv * g.dk) / (p.hv * p.dk))           # DeltaNet head / state pruning
    if g.mtp > 1:
        t += 3e9 * (g.mtp - 1)                                # Qwen3-Next ships 1 MTP module; train extra
    if g.wbits <= 3:
        t += 10e9                                             # 3-bit QAT needs longer recovery
    return t


def derivable(g, budget=None):
    t = heal_tokens(g)
    return t is not None and t <= (budget or HEAL_BUDGET)
