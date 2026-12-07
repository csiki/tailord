"""Architecture genome -> decode op graph, parameter counts, memory footprint.

Genome is a Qwen3-Next-style hybrid: repeating units of
  r x [linear-attention (Gated DeltaNet) -> FFN] + 1 x [full/sliding attention -> FFN]
FFN is fine-grained MoE (E experts, top-K, expert width f, shared expert fs) or dense (E=0).
"""
from dataclasses import dataclass, field, asdict
import math

CHARS_PER_TOKEN = {32000: 3.6, 65536: 3.9, 100352: 4.1, 151936: 4.2, 201088: 4.25}  # ASSUMED (English+code mix)


def wbytes(bits, vq=False, lut=False):
    """Bytes per weight. Integer formats include group-128 scales/zeros; vq = QTIP-style trellis /
    vector codes (no per-group scales, codebooks/state tiny) -> exactly `bits` + ~0.02."""
    if vq and bits < 16:
        return (bits + 0.02) / 8
    if lut and bits < 16:          # non-uniform per-row codebook (SqueezeLLM / any4 style): no group scales
        return (bits + 0.05) / 8
    # 5 = llama.cpp Q4_K_M mixed (~4.9 bpw avg)
    return {2: 2.25, 3: 3.25, 4: 4.25, 5: 4.9, 8: 8.06, 16: 16.0}[bits] / 8


@dataclass
class Genome:
    name: str = "custom"
    d: int = 2048
    n_units: int = 12
    r: int = 3                 # linear layers per full-attention layer
    # full attention
    hq: int = 16
    hkv: int = 2
    hd: int = 256
    attn_gate: bool = True     # Qwen3-Next output gate
    window: int = 0            # >0 -> sliding window on the 'attention' layers that are local
    alt_local: bool = False    # gpt-oss style: alternate local/global among attention layers
    # linear attention (Gated DeltaNet)
    hk: int = 16
    hv: int = 32
    dk: int = 128
    # FFN
    E: int = 512
    K: int = 10
    f: int = 512
    fs: int = 512
    f_dense: int = 0           # used when E == 0
    # numerics
    wbits: int = 4
    attn_bits: int = 0         # 0 -> same as wbits (gpt-oss keeps attention in bf16)
    head_bits: int = 8
    kv_bits: int = 16
    vocab: int = 151936
    # decoding
    mtp: int = 0               # draft depth (MTP modules)
    draft_vocab: int = 0       # 0 = full vocab draft head, else frequency-ranked subset (FR-Spec style)
    ctx: int = 8192            # context length at which tok/s is evaluated
    ctx_max: int = 32768       # KV sized for this
    batch: int = 1             # independent sequences decoded together
    tied_input_on_cpu: bool = True  # input embedding table kept in host RAM (1 row/token)
    # ---- v2 primitives
    vq: bool = False           # QTIP-style compute-heavy weight decoding (trades CUDA ops for bytes)
    loops: int = 1             # recurrent passes over the looped core (Ouro-style shared weights)
    loop_frac: float = 1.0     # fraction of units forming the looped core (prelude/coda unlooped)
    pregate: bool = False      # predict layer l+1 experts from layer l -> expert weights prefetchable
    reg_state: bool = False    # keep recurrent state in the persistent kernel's register file
    core_mp: int = 0           # resident recurrent core, M params (4-bit, on-chip forever), runs on CUDA cores
    core_iters: int = 1        # core iterations after every unit (overlaps next layer's weight prefetch)
    lut: bool = False          # non-uniform LUT weights (decode = table lookup, ~1 extra op/weight)
    engram_B: float = 0.0      # Engram hashed n-gram memory table in HOST RAM, billions of params (fp8)
    state_bf16: bool = False   # DeltaNet state stored in bf16 (halves on-chip footprint)

    @property
    def n_core(self):
        return max(1, min(self.n_units, round(self.loop_frac * self.n_units))) if self.loops > 1 else 0

    @property
    def unit_passes(self):
        """total unit executions per token (unique units + extra loop passes)."""
        return self.n_units + (self.loops - 1) * self.n_core

    @property
    def L(self):
        return self.n_units * (self.r + 1)

    @property
    def n_lin(self):
        return self.n_units * self.r

    @property
    def n_full(self):
        return self.n_units

    def copy(self, **kw):
        g = Genome(**asdict(self))
        for k, v in kw.items():
            setattr(g, k, v)
        return g


# ---------------------------------------------------------------- params
def mixer_params(g):
    attn = g.d * (g.hq * g.hd * (2 if g.attn_gate else 1) + 2 * g.hkv * g.hd) + g.hq * g.hd * g.d
    dv = g.dk
    lin = g.d * (2 * g.hk * g.dk + 2 * g.hv * dv + 2 * g.hv) + g.hv * dv * g.d + 4 * (2 * g.hk * g.dk + g.hv * dv)
    return attn, lin


def ffn_params(g):
    """(total, active) FFN params per layer."""
    if g.E == 0:
        p = 3 * g.d * g.f_dense
        return p, p
    tot = g.E * 3 * g.d * g.f + 3 * g.d * g.fs + g.d * g.E
    act = g.K * 3 * g.d * g.f + 3 * g.d * g.fs + g.d * g.E
    return tot, act


def mtp_params(g):
    return 12 * g.d * g.d if g.mtp else 0


def counts(g):
    attn, lin = mixer_params(g)
    ft, fa = ffn_params(g)
    mix = g.n_full * attn + g.n_lin * lin
    return dict(
        mixer=mix,
        ffn_total=g.L * ft,
        ffn_active=g.L * fa,
        total_nonemb=mix + g.L * ft,
        active_nonemb=mix + g.L * fa,
        head=g.d * g.vocab,
        mtp=mtp_params(g) * g.mtp,
    )


def kv_layers(g):
    """(n_global, n_local) attention layers."""
    if g.alt_local and g.window:
        n_loc = g.n_full // 2
        return g.n_full - n_loc, n_loc
    return g.n_full, 0


def state_bytes(g):
    return g.unit_passes * g.r * g.hv * g.dk * g.dk * (2 if g.state_bf16 else 4)


def memory(g, gpu):
    c = counts(g)
    w = (c["mixer"] * wbytes(g.attn_bits or g.wbits, g.vq and not g.attn_bits, g.lut and not g.attn_bits)
         + c["ffn_total"] * wbytes(g.wbits, g.vq, g.lut)
         + c["head"] * wbytes(g.head_bits) + c["mtp"] * wbytes(g.wbits, g.vq, g.lut)
         + engram_proj_params(g) * wbytes(g.wbits, g.vq, g.lut))
    if g.draft_vocab:
        w += g.d * g.draft_vocab * wbytes(g.head_bits)
    if not g.tied_input_on_cpu:
        w += g.d * g.vocab * 2
    ng, nl = kv_layers(g)
    kvb = g.kv_bits / 8
    passes = g.unit_passes / g.n_units                 # loops need their own KV per pass
    kv = (ng * min(g.ctx_max, g.ctx_max) + nl * min(g.window or g.ctx_max, g.ctx_max)) * 2 * g.hkv * g.hd * kvb * passes
    kv *= g.batch
    total = w + kv + state_bytes(g) * g.batch
    return dict(weights=w, kv=kv, state=state_bytes(g), total=total, fits=total <= gpu.usable_vram)


ENG_DIM = 1024               # retrieved memory width per Engram layer (2 n-gram orders x 8 heads x 64)
ENG_LAYERS = 2


def engram_proj_params(g):
    return ENG_LAYERS * 2 * ENG_DIM * g.d if g.engram_B else 0


REG_STATE_BYTES = 8 * 2**20   # ASSUMED usable register file for persistent state (of 21 MB)


CORE_CUDA_EFF = 0.5          # ASSUMED: CUDA-core efficiency when sharing SMs with streaming warps
ONCHIP_TOTAL = 16 * 2**20    # ASSUMED: smem + persisting L2 + registers usable for state + core weights


def core_bytes(g):
    return g.core_mp * 1e6 * 0.5


def state_resident(g, gpu):
    cap = gpu.resident_state_bytes + (REG_STATE_BYTES if g.reg_state else 0)
    return 0 < state_bytes(g) * g.batch <= cap


# ---------------------------------------------------------------- op graph
@dataclass
class Op:
    name: str
    w: float          # weight bytes streamed from DRAM
    s: float          # other DRAM bytes (KV, state, ...)
    flops: float      # work
    unit: str         # 'tc' tensor cores, 'cuda' CUDA cores
    ntiles: int
    layer: int = -1
    after: tuple = None   # explicit op indices to wait for (default: previous op)
    no_pf: bool = False   # weights not prefetchable before deps are met (routed experts w/o pre-gating)
    dep: str = "all"      # "all": wait for every tile of previous op (cross-SM counter)
                          # "local": tile i waits only for the matching slice of the previous op,
                          #          placed on the same SM (no cross-SM sync if all deps local)


def _tiles(nbytes, gpu, min_tile=48 * 1024, max_tiles=None):
    max_tiles = max_tiles or 2 * gpu.n_sm
    if nbytes <= 0:
        return 1
    return int(max(1, min(max_tiles, math.ceil(nbytes / min_tile))))


def expected_union_b(E, K, n, b):
    """n correlated tokens per sequence (MTP), b independent sequences."""
    n_eff = b * (1 + 0.7 * (n - 1))
    return E * (1 - (1 - K / E) ** n_eff) if n_eff > 1 else K


def expected_union(E, K, n):
    """Distinct experts touched by n consecutive tokens (top-K of E). Consecutive tokens are
    correlated, so use n_eff = 1 + 0.7 (n - 1)  [ASSUMED, measure from routing traces]."""
    if n <= 1:
        return K
    n_eff = 1 + 0.7 * (n - 1)
    return E * (1 - (1 - K / E) ** n_eff)


VQ_DECODE_BASE, VQ_DECODE_PER_BIT = 20.0, 5.0   # CUDA flop-eq/weight = 20 + 5*bits; FITTED exactly to
                                                 # QTIP RTX 3090 Llama-2-7B batch-1 (2/3/4-bit: 127/119/109)
VQ_DECODE = None           # override (flop-eq/weight) for experiments


def gemv_cost(params, bits, n_tok, gpu, vq=False, lut=False):
    """flops + unit for a weight pass over n_tok tokens. n_tok>1 uses mma (padded to n=8).
    VQ: decode on CUDA cores once per pass, then FMA/mma; expressed in CUDA flop-equivalents."""
    if vq:
        mm = 2.0 * params * (max(8, n_tok) if n_tok > 1 else 1)
        ratio = gpu.cuda_flops / gpu.tc_flops_fp32acc if n_tok > 1 else 1.0
        dec = VQ_DECODE if VQ_DECODE is not None else VQ_DECODE_BASE + VQ_DECODE_PER_BIT * bits
        return dec * params + mm * ratio + 2.0 * params, "cuda"
    if n_tok <= 1:
        # CUDA-core GEMV: 1 FMA + ~1 dequant op per weight -> 4 flop-equivalents/weight (+1 for LUT decode)
        return (5.0 if lut else 4.0) * params, "cuda"
    return 2.0 * params * max(8, n_tok), "tc"


def layer_ops(g, gpu, kind, li, n_tok=1, local=False):
    B = g.batch
    seq_tok = n_tok
    n_tok = n_tok * B
    ops = []
    wb = wbytes(g.wbits, g.vq, g.lut)
    vq, lut = g.vq, g.lut
    if kind in ("attn", "lin"):
        wb = wbytes(g.attn_bits or g.wbits, g.vq and not g.attn_bits, g.lut and not g.attn_bits)
        vq, lut = g.vq and not g.attn_bits, g.lut and not g.attn_bits
    d = g.d
    if kind == "attn":
        p_qkv = d * (g.hq * g.hd * (2 if g.attn_gate else 1) + 2 * g.hkv * g.hd)
        fl, u = gemv_cost(p_qkv, g.wbits, n_tok, gpu, vq, lut)
        ops.append(Op("qkv", p_qkv * wb, 0, fl, u, _tiles(p_qkv * wb, gpu), li))
        kvlen = min(g.ctx, g.window) if (local and g.window) else g.ctx
        kvb = 2 * g.hkv * g.hd * kvlen * g.kv_bits / 8
        chunks = max(1, min(round(gpu.n_sm / g.hkv), math.ceil(kvlen / 256)))
        ops.append(Op("attn", 0, kvb * B, 4 * g.hq * g.hd * kvlen * max(8, n_tok), "tc", g.hkv * chunks * min(B, 4), li))
        if chunks > 1:
            ops.append(Op("attn_red", 0, 0, 0, "cuda", g.hq, li))
        p_o = g.hq * g.hd * d
        fl, u = gemv_cost(p_o, g.wbits, n_tok, gpu, vq, lut)
        ops.append(Op("o_proj", p_o * wb, 0, fl, u, _tiles(p_o * wb, gpu), li))
    elif kind == "lin":
        dv = g.dk
        p_in = d * (2 * g.hk * g.dk + 2 * g.hv * dv + 2 * g.hv)
        fl, u = gemv_cost(p_in, g.wbits, n_tok, gpu, vq, lut)
        ops.append(Op("lin_in", p_in * wb, 0, fl, u, _tiles(p_in * wb, gpu), li))
        sb = g.hv * g.dk * dv * (2 if g.state_bf16 else 4)
        resident = state_resident(g, gpu)
        s = 0 if resident else 2 * sb * B      # read + write fp32 state once per step per sequence
        ops.append(Op("lin_rec", 0, s, 6 * g.hv * g.dk * dv * n_tok, "cuda",
                      min(gpu.n_sm, g.hv * max(1, dv // 32)), li))
        p_out = g.hv * dv * d
        fl, u = gemv_cost(p_out, g.wbits, n_tok, gpu, vq, lut)
        ops.append(Op("lin_out", p_out * wb, 0, fl, u, _tiles(p_out * wb, gpu), li))
    elif kind == "ffn":
        if g.E == 0:
            p_up = 2 * d * g.f_dense
            fl, u = gemv_cost(p_up, g.wbits, n_tok, gpu, vq, lut)
            ops.append(Op("ffn_up", p_up * wb, 0, fl, u, _tiles(p_up * wb, gpu), li))
            p_dn = g.f_dense * d
            fl, u = gemv_cost(p_dn, g.wbits, n_tok, gpu, vq, lut)
            ops.append(Op("ffn_down", p_dn * wb, 0, fl, u, _tiles(p_dn * wb, gpu), li))
        else:
            nu = expected_union_b(g.E, g.K, seq_tok, B)
            p_r = d * g.E + 2 * d * g.fs
            fl, u = gemv_cost(p_r, g.wbits, n_tok, gpu, vq, lut)
            ops.append(Op("router_shared_up", p_r * wb, 0, fl, u, _tiles(p_r * wb, gpu), li))
            p_up = nu * 2 * d * g.f
            fl, u = gemv_cost(p_up, g.wbits, n_tok, gpu, vq, lut)
            ops.append(Op("exp_up", p_up * wb, 0, fl, u, _tiles(p_up * wb, gpu), li, no_pf=not g.pregate))
            p_dn = nu * g.f * d + g.fs * d
            fl, u = gemv_cost(p_dn, g.wbits, n_tok, gpu, vq, lut)
            ops.append(Op("exp_down", p_dn * wb, 0, fl, u, _tiles(p_dn * wb, gpu), li))
    return ops


def layer_kinds(g):
    """Ordered (kind, is_local) per layer: r linear then one attention per unit."""
    kinds = []
    ai = 0
    for _ in range(g.n_units):
        kinds += [("lin", False)] * g.r
        local = bool(g.alt_local and g.window and ai % 2 == 0)
        kinds.append(("attn", local))
        ai += 1
    return kinds


def head_ops(g, gpu, vocab=None, n_tok=1):
    V = vocab or g.vocab
    p = g.d * V
    hb = wbytes(g.head_bits)
    fl, u = gemv_cost(p, g.head_bits, n_tok, gpu)
    return [Op("lm_head", p * hb, 0, fl, u, _tiles(p * hb, gpu), 10**6),
            Op("sample", 0, 0, 0, "cuda", 1, 10**6)]


def mtp_ops(g, gpu):
    p = mtp_params(g)
    wb = wbytes(g.wbits, g.vq, g.lut)
    fl, u = gemv_cost(p, g.wbits, g.batch, gpu, g.vq, g.lut)
    blk = [Op("mtp_blk", p * wb, 0, fl, u, _tiles(p * wb, gpu), 2 * 10**6)]
    return blk + head_ops(g, gpu, vocab=g.draft_vocab or g.vocab, n_tok=g.batch)


def forward_ops(g, gpu, n_tok=1, units=None):
    """Full decode step (or `units` repeating units only, for steady-state sims)."""
    ops = []
    li = 0
    kinds = layer_kinds(g)
    if g.loops > 1:          # prelude | core x loops | coda  (Huginn/Ouro style shared-weight core)
        per = g.r + 1
        pre = (g.n_units - g.n_core) // 2
        a, b = pre * per, (pre + g.n_core) * per
        kinds = kinds[:a] + kinds[a:b] * g.loops + kinds[b:]
    if units is not None:
        kinds = kinds[: units * (g.r + 1)]
    for kind, local in kinds:
        ops += layer_ops(g, gpu, kind, li, n_tok, local)
        ops += layer_ops(g, gpu, "ffn", li, n_tok)
        if g.engram_B and li in (1, len(kinds) // 2):
            pe = 2 * ENG_DIM * g.d
            wbe = wbytes(g.wbits, g.vq, g.lut)
            ops.append(Op("engram_hash", 0, 0, 64 * ENG_DIM * n_tok * g.batch, "cuda", 8, li))
            fl, u = gemv_cost(pe, g.wbits, n_tok * g.batch, gpu, g.vq, g.lut)
            ops.append(Op("engram_proj", pe * wbe, 0, fl, u, _tiles(pe * wbe, gpu), li))
        if kind == "attn" and g.core_mp:
            fl = 2.0 * g.core_mp * 1e6 * n_tok * g.batch / CORE_CUDA_EFF / 2   # two half-blocks per iteration
            for _ in range(g.core_iters):
                ops.append(Op("core_up", 0, 0, fl, "cuda", gpu.n_sm, li))
                ops.append(Op("core_dn", 0, 0, fl, "cuda", gpu.n_sm, li))
        li += 1
    if units is None:
        ops += head_ops(g, gpu, n_tok=n_tok * g.batch)
    return ops


def acceptance(g):
    """Expected tokens emitted per verify step with MTP depth m. [ASSUMED from DeepSeek-V3:
    85-90% acceptance of the 1st MTP token; decay 0.92 per extra depth; -3% for subset head]."""
    a1 = 0.85 * (0.97 if g.draft_vocab else 1.0)
    e, p = 1.0, 1.0
    for i in range(g.mtp):
        p *= a1 * (0.92 ** i)
        e += p
    return e
