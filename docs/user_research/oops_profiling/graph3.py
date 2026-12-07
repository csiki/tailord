"""Genome -> decode-step DAG for sim3, with true data dependencies (so independent work can overlap).

Splits that create real concurrency:
  router  ||  shared-expert up      (both only need the layer input)
  routed experts  ||  shared-expert down
  parallel=True: mixer || FFN (PaLM-style block: both read the layer input)
  resident core iterations: CUDA-only work, overlaps the next layer's weight prefetch
"""
import math
from arch import (ENG_DIM, layer_kinds, wbytes, expected_union_b, state_resident, mtp_params, acceptance,
                  CHARS_PER_TOKEN, VQ_DECODE_BASE, VQ_DECODE_PER_BIT)


ROLLBACK = True
ROLLBACK_TOK = 3.0      # accepted tokens whose recurrence is recomputed (set per scenario)


TILE = 32 * 1024          # bytes of weights per task (megakernel knob, tuned by profiling/mk_opt.py)
TILE_CAP = 4 * 84         # max tasks per op


def _tiles(nbytes, tile=None, cap=None):
    tile = tile or TILE
    cap = cap or TILE_CAP
    return int(max(1, min(cap, math.ceil(nbytes / tile)))) if nbytes > 0 else 84


def gemm(name, params, g, n_tok, deps, bits=None, vq=None, local=False, nopf=False):
    bits = bits or g.wbits
    vq = g.vq if vq is None else vq
    lut = g.lut and not vq and bits == g.wbits
    w = params * wbytes(bits, vq, lut)
    dec = (VQ_DECODE_BASE + VQ_DECODE_PER_BIT * bits) if vq else (3.0 if lut else 2.0)
    if n_tok <= 1:
        ft, fc = 0.0, params * (dec + 2.0)
    else:
        ft, fc = 2.0 * params * max(8, n_tok), params * dec
    return dict(name=name, w=w, s=0.0, ft=ft, fc=fc, ntiles=_tiles(w), deps=deps, local=local, nopf=nopf)


def build(g, gpu, n_tok=None, parallel=False, lag=False):
    n_tok = (g.mtp + 1 if n_tok is None else n_tok) * g.batch
    seq = n_tok // g.batch
    ops = []

    def add(o):
        ops.append(o)
        return len(ops) - 1

    kinds = layer_kinds(g)
    if g.loops > 1:
        per = g.r + 1
        pre = (g.n_units - g.n_core) // 2
        a, b = pre * per, (pre + g.n_core) * per
        kinds = kinds[:a] + kinds[a:b] * g.loops + kinds[b:]
    x = []                                   # op ids producing the current layer input
    pending_core = []                        # lagged core outputs, joined at the next unit's attention layer
    d = g.d
    for li, (kind, local) in enumerate(kinds):
        mixer_in = x + (pending_core if (lag and kind == "attn") else [])
        if lag and kind == "attn":
            pending_core = []
        if kind == "attn":
            p_qkv = d * (g.hq * g.hd * (2 if g.attn_gate else 1) + 2 * g.hkv * g.hd)
            q = add(gemm("qkv", p_qkv, g, n_tok, mixer_in))
            kvlen = min(g.ctx, g.window) if (local and g.window) else g.ctx
            kvb = 2 * g.hkv * g.hd * kvlen * g.kv_bits / 8 * g.batch
            chunks = max(1, min(round(gpu.n_sm / g.hkv), math.ceil(kvlen / 256)))
            at = add(dict(name="attn", w=0, s=kvb, ft=4 * g.hq * g.hd * kvlen * max(8, n_tok), fc=0,
                          ntiles=g.hkv * chunks, deps=[q], local=False))
            red = add(dict(name="attn_red", w=0, s=0, ft=0, fc=g.hq * g.hd * 8 * n_tok, ntiles=g.hq,
                           deps=[at], local=True))
            last = add(gemm("o_proj", g.hq * g.hd * d, g, n_tok, [red]))
        else:
            dv = g.dk
            li_ = add(gemm("lin_in", d * (2 * g.hk * g.dk + 2 * g.hv * dv + 2 * g.hv), g, n_tok, mixer_in))
            sb = g.hv * g.dk * dv * (2 if g.state_bf16 else 4)
            s = 0 if state_resident(g, gpu) else 2 * sb * g.batch
            rec = add(dict(name="lin_rec", w=0, s=s, ft=0, fc=6 * g.hv * g.dk * dv * n_tok,
                           ntiles=min(gpu.n_sm, g.hv * max(1, dv // 32)), deps=[li_], local=False))
            last = add(gemm("lin_out", g.hv * dv * d, g, n_tok, [rec]))
            if n_tok > 1 and ROLLBACK:
                # off the critical path within this step; must finish before the next step's lin_rec
                add(dict(name="lin_rollback", w=0, s=s, ft=0, fc=6 * g.hv * g.dk * dv * ROLLBACK_TOK,
                         ntiles=min(gpu.n_sm, g.hv * max(1, dv // 32)), deps=[rec], local=False))
        ffn_in = x if parallel else [last]
        if g.E == 0:
            u = add(gemm("ffn_up", 2 * d * g.f_dense, g, n_tok, ffn_in))
            dn = add(gemm("ffn_down", g.f_dense * d, g, n_tok, [u], local=True))
            outs = [dn]
        else:
            nu = expected_union_b(g.E, g.K, seq, g.batch)
            rt = add(gemm("router", d * g.E, g, n_tok, ffn_in))
            outs = []
            if g.fs:
                su = add(gemm("shared_up", 2 * d * g.fs, g, n_tok, ffn_in))
                outs.append(add(gemm("shared_dn", g.fs * d, g, n_tok, [su], local=True)))
            eu = add(gemm("exp_up", nu * 2 * d * g.f, g, n_tok, [rt], nopf=not g.pregate))
            outs.append(add(gemm("exp_down", nu * g.f * d, g, n_tok, [eu], local=True)))
        x = outs + ([last] if parallel else [])
        if g.engram_B and li in (1, len(kinds) // 2):
            # rows prefetched from host RAM over PCIe a step ahead (keys = known tokens): off the critical path
            hsh = add(dict(name="engram_hash", w=0, s=0, ft=0, fc=64 * ENG_DIM * n_tok, ntiles=8, deps=[], local=False))
            x = x + [add(gemm("engram_proj", 2 * ENG_DIM * d, g, n_tok, x + [hsh]))]
        if kind == "attn" and g.core_mp:
            fl = 2.0 * g.core_mp * 1e6 * n_tok / 2
            c = list(x)
            for _ in range(g.core_iters):
                cu = add(dict(name="core_up", w=0, s=0, ft=0, fc=fl, ntiles=gpu.n_sm, deps=c, local=False))
                cd = add(dict(name="core_dn", w=0, s=0, ft=0, fc=fl, ntiles=gpu.n_sm, deps=[cu], local=False))
                c = [cd]
            if lag:
                pending_core = c          # consumed one unit later: off the critical path
            else:
                x = c
    hp = g.d * g.vocab
    h = add(gemm("lm_head", hp, g, n_tok, x + pending_core, bits=g.head_bits, vq=False))
    add(dict(name="sample", w=0, s=0, ft=0, fc=g.vocab * n_tok * 4, ntiles=84, deps=[h], local=False))
    return ops


def build_draft(g, gpu):
    ops = []
    p = 12 * g.d * g.d
    ops.append(gemm("mtp_blk", p, g, g.batch, []))
    V = g.draft_vocab or g.vocab
    ops.append(gemm("draft_head", g.d * V, g, g.batch, [0], bits=g.head_bits, vq=False))
    ops.append(dict(name="sample", w=0, s=0, ft=0, fc=V * 4, ntiles=84, deps=[1], local=False))
    return ops


def tok_per_s3(g, gpu, K=3, parallel=False, attn_eff=0.8, lag=False):
    from sim3 import simulate3
    v = simulate3(build(g, gpu, parallel=parallel, lag=lag), gpu, K=K, attn_eff=attn_eff)
    td = simulate3(build_draft(g, gpu), gpu, K=K, attn_eff=attn_eff)["time"] if g.mtp else 0.0
    t_tok = (g.mtp * td + v["time"]) / (acceptance(g) * g.batch)
    return CHARS_PER_TOKEN[g.vocab] / 4.2 / t_tok, v
