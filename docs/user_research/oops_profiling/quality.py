"""Expressivity model: architecture genome -> dense-equivalent non-embedding params (N_eq).

N_eq is "how big a well-trained dense transformer this architecture matches", at a fixed large
training budget (D tokens). It is a RELATIVE ranking tool, not a benchmark predictor.

Terms (source -> status):
  MoE efficiency leverage  EL = (1/act_ratio)^a * g(granularity)     Ling scaling laws; `a` FITTED to
                           Qwen anchors (30B-A3B ~ Qwen3-14B dense, Qwen3-Next-80B >= Qwen3-32B)
  hybrid linear/full mix   no penalty up to 3:1 (Qwen3-Next, Kimi Linear), -2.5%/extra linear layer
                           beyond (ASSUMED; MiniMax M2 regression shows the risk)
  linear-attention state   (state/state_ref)^0.1 on linear-mixer params        Zoology/MQAR trend, ASSUMED slope
  shape                    loss*(1+0.0089*ln^2(R/R*)), R=d/L, R*=64            Kaplan (40x range ~3%)
  quantisation             4-bit QAT 0.96, 8-bit 0.995, 3-bit 0.88, 2-bit 0.72  Dettmers k-bit laws, ASSUMED
  vocab                    32k 0.97, 64k 0.99, >=100k 1.0                      ASSUMED (small effect)
  loss                     Chinchilla fit E + A/N^0.34 + B/D^0.28, D = 15T
Long-context ability is NOT folded into N_eq; it is a hard constraint (>= MIN_GLOBAL global layers).
"""
import math
from arch import counts, kv_layers, Genome

E_, A_, ALPHA, B_, BETA = 1.69, 406.4, 0.34, 410.7, 0.28
D_TOK = 15e12
MIN_GLOBAL = 6
# v2: quantisation anchored on QTIP (Tseng et al. 2024) Llama-2 13B/70B WikiText-2 ppl, converted to
# effective-parameter multipliers with the Llama-2 size slope: vq 4b 0.95, 3b 0.86-0.91, 2b 0.47-0.54.
Q_VQ = {2: 0.50, 3: 0.87, 4: 0.955, 8: 0.995, 16: 1.0}
Q_INT = {2: 0.84, 3: 0.93, 4: 0.97, 5: 0.975, 8: 0.995, 16: 1.0}  # QAT, anchored on ParetoQ (Liu et al. 2025)
Q_LUT = {2: 0.85, 3: 0.94, 4: 0.975, 8: 0.995, 16: 1.0}   # non-uniform LUT (SqueezeLLM/any4): between int and VQ, ASSUMED
ENG_KAPPA, ENG_P0 = 0.3, 5e9
# Engram (DeepSeek/PKU 2026): ~5-6B Engram params replacing MoE params at 27B gave +3-5 pts (MMLU/BBH/HumanEval).
# ASSUMED: dense-equivalent value = 0.3 * P0 * sqrt(P/P0), P0 = 5B (conservative, sqrt diminishing beyond tested range)


def engram_eq(P, backbone):
    x = min(P / backbone, 1.0)                       # tested up to ~0.9 (Engram-40B)
    return 0.18 * math.log2(1 + x / 0.25) * backbone   # applied to backbone dense-equivalent below


PREGATE_Q = 0.99       # Pre-gated MoE (Hwang et al. ISCA'24): small accuracy cost, ASSUMED 1%
LOOP_GAIN = 2.0        # benchmark-equivalent multiplier for 3 extra passes over the whole model.
                       # Ouro (ByteDance'25) claims 2.6B x4 loops ~ 8B (3x); discounted to 2x because the gain
                       # is in knowledge manipulation/reasoning, not storage (both ~2 bits/param).
R_MIN = 0.02           # validity clamp on MoE activation ratio
N_ACT_FULL = 2e9       # ASSUMED: full leverage only with >= 2B active non-embedding params
EL_EXP = 0.74          # overwritten by fit_el() below


def loss_of(N):
    return E_ + A_ / N ** ALPHA + B_ / D_TOK ** BETA


def n_of(L):
    red = L - E_ - B_ / D_TOK ** BETA
    return (A_ / red) ** (1 / ALPHA)


def leverage(g, a=None):
    a = EL_EXP if a is None else a
    if g.E == 0:
        return 1.0
    c = counts(g)
    r = c["ffn_active"] / c["ffn_total"]
    r_v = max(r, R_MIN)                 # no extrapolation below sparsest trained model (Qwen3-Next ~2%)
    G = 4 * g.d / g.f
    gg = math.exp(-0.1 * math.log(G / 12) ** 2)
    el = min((1 / r_v) ** a * gg, 1 / r)
    # MoE advantage grows with compute (Krajewski'24, Ling'25): shrink leverage for small active paths
    s = min(1.0, (c["active_nonemb"] / N_ACT_FULL) ** 0.35)
    return 1 + (el - 1) * s


def n_eq(g, a=None, detail=False):
    c = counts(g)
    from arch import mixer_params
    attn_p, lin_p = mixer_params(g)
    s_ref = 32 * 128 * 128
    s = g.hv * g.dk * g.dk
    lin_q = 1.0
    mixer = g.n_full * attn_p + g.n_lin * lin_p * lin_q + g.core_mp * 1e6
    ffn = c["ffn_active"] * leverage(g, a)
    ffn = min(ffn, c["ffn_total"])
    N = mixer + ffn
    m_mix = 1.0 if g.r <= 3 else max(0.5, 1 - 0.025 * (g.r - 3))
    q = (Q_VQ if g.vq else Q_LUT if g.lut else Q_INT)[g.wbits]
    if g.attn_bits and g.attn_bits > g.wbits:
        q = min(1.0, q + 0.01)
    q *= 0.99 if g.head_bits == 4 else 1.0
    q *= 0.997 if g.kv_bits == 8 else 1.0
    v = 0.97 if g.vocab <= 32000 else 0.99 if g.vocab <= 65536 else 1.0
    hdq = {64: 0.80, 96: 0.91, 128: 1.0, 192: 1.03, 256: 1.04}.get(g.dk, 1.0)
    fr = g.r / (g.r + 1)
    N *= (1 - (1 - hdq) * fr) if g.n_lin else 1.0
    N *= 0.99 if getattr(g, "state_bf16", False) else 1.0          # ASSUMED small cost (MiniMax low-precision state warning)
    N *= m_mix * q * v * (PREGATE_Q if g.pregate else 1.0)
    if g.engram_B:
        N += engram_eq(g.engram_B * 1e9, c["total_nonemb"]) * N / max(c["total_nonemb"], 1)
    R = g.d / g.L
    L = loss_of(N) * (1 + 0.0089 * math.log(R / 64) ** 2)
    Nf = n_of(L)
    if detail:
        return dict(N_eq=Nf, loss=L, mixer=mixer, ffn_eff=ffn, EL=leverage(g, a), m_mix=m_mix, q=q, R=R)
    return Nf


CORE_DEPTH_EXP = 0.5   # ASSUMED: one core iteration = sqrt(P_core / 12 d^2) layers of depth (thin layer)


def n_bench(g):
    """Benchmark-equivalent capacity: knowledge capacity N_eq times the reasoning-depth gain of looping
    (Saunshi'25: reasoning tracks effective depth; Ouro'25: looping adds manipulation, not storage)."""
    n = n_eq(g)
    x = (g.loops - 1) * g.n_core / g.n_units if g.loops > 1 else 0.0   # extra depth / L from looping
    if g.core_mp:
        per_iter = min(1.0, g.core_mp * 1e6 / (12 * g.d * g.d))
        x += g.unit_passes * g.core_iters * per_iter / g.L
    if x <= 0:
        return n
    return n * (1 + (LOOP_GAIN - 1) * math.log(1 + x) / math.log(4))


def long_context_ok(g):
    ng, _ = kv_layers(g)
    return ng >= MIN_GLOBAL


def fit_el():
    from models import QWEN3_30B_A3B, QWEN3_NEXT_80B
    anchors = [(QWEN3_30B_A3B.copy(wbits=16), 13.2e9), (QWEN3_NEXT_80B.copy(wbits=16), 31.2e9)]
    best = None
    for i in range(400, 1000):
        a = i / 1000
        err = sum(math.log(n_eq(g, a) / t) ** 2 for g, t in anchors)
        if best is None or err < best[0]:
            best = (err, a)
    return best[1], [(g.name, n_eq(g, best[1]) / 1e9, t / 1e9) for g, t in anchors]


EL_EXP, _ANCHOR_FIT = fit_el()

if __name__ == "__main__":
    print(f"fitted EL exponent a = {EL_EXP:.3f}")
    for n, p, t in _ANCHOR_FIT:
        print(f"  {n:22s} predicted dense-equiv {p:5.1f}B   anchor {t:5.1f}B")
    from models import REFERENCES
    print("\nreference models (bf16 / as-shipped):")
    for g in REFERENCES:
        d = n_eq(g, detail=True)
        print(f"  {g.name:22s} N_eq {d['N_eq']/1e9:6.2f}B  EL {d['EL']:5.2f}  loss {d['loss']:.4f}")
