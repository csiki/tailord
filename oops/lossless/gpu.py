"""GPU decoder for the lossless bf16 format (oops.lossless.codec): one Triton program per group of L*S values, L lanes
in lock-step, S steps; each step = 64-bit window gather + LUT gather + coalesced bf16 store."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .codec import K1, _views


@triton.jit
def _huff_dec_kernel(words_ptr, lens_ptr, goff_ptr, lut_ptr, sm_ptr, out_ptr, N,
                     L: tl.constexpr, S: tl.constexpr, LMAX: tl.constexpr):
    g = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, L)
    ll = tl.load(lens_ptr + g * L + lanes).to(tl.int32) & 0xFFFF
    start = tl.cumsum(ll, 0) - ll
    pos = tl.load(goff_ptr + g) + start.to(tl.int64)
    idx = g * (L * S) + lanes
    for s in range(S):
        m = idx < N
        wi = pos >> 5
        o = (pos & 31).to(tl.uint64)
        w0 = tl.load(words_ptr + wi, mask=m, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
        w1 = tl.load(words_ptr + wi + 1, mask=m, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
        win = (w0 << 32) | w1
        peek = ((win >> (64 - LMAX - o)) & ((1 << LMAX) - 1)).to(tl.int32)
        e = tl.load(lut_ptr + peek, mask=m, other=0).to(tl.int32) & 0xFFFF
        pos += (e >> 8).to(tl.int64)
        smv = tl.load(sm_ptr + idx, mask=m, other=0).to(tl.int32)
        v = ((smv & 0x80) << 8) | ((e & 0xFF) << 7) | (smv & 0x7F)
        tl.store(out_ptr + idx, v.to(tl.int16), mask=m)
        idx += L


@triton.jit
def _huff_dec_refill_kernel(words_ptr, lens_ptr, goff_ptr, lut_ptr, sm_ptr, out_ptr, N,
                            L: tl.constexpr, S: tl.constexpr, LMAX: tl.constexpr):
    """Same output as _huff_dec_kernel; each lane keeps a 64-bit left-aligned bit buffer and loads one more word only
    when < LMAX bits remain (~1 load per 12 steps instead of 2 per step: far less L1 traffic)."""
    g = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, L)
    ll = tl.load(lens_ptr + g * L + lanes).to(tl.int32) & 0xFFFF
    start = tl.cumsum(ll, 0) - ll
    pos = tl.load(goff_ptr + g) + start.to(tl.int64)
    idx = g * (L * S) + lanes
    m = idx < N
    wi = pos >> 5
    o = (pos & 31).to(tl.uint64)
    w0 = tl.load(words_ptr + wi, mask=m, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
    w1 = tl.load(words_ptr + wi + 1, mask=m, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
    buf = ((w0 << 32) | w1) << o
    nb = 64 - (pos & 31).to(tl.int32)
    wp = wi + 2
    for s in range(S):
        m = idx < N
        peek = (buf >> (64 - LMAX)).to(tl.int32)
        e = tl.load(lut_ptr + peek, mask=m, other=0).to(tl.int32) & 0xFFFF
        ln = e >> 8
        buf = buf << ln.to(tl.uint64)
        nb -= ln
        need = m & (nb < LMAX)
        w = tl.load(words_ptr + wp, mask=need, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
        buf = tl.where(need, buf | (w << (32 - nb).to(tl.uint64)), buf)
        nb = tl.where(need, nb + 32, nb)
        wp = tl.where(need, wp + 1, wp)
        smv = tl.load(sm_ptr + idx, mask=m, other=0).to(tl.int32)
        v = ((smv & 0x80) << 8) | ((e & 0xFF) << 7) | (smv & 0x7F)
        tl.store(out_ptr + idx, v.to(tl.int16), mask=m)
        idx += L


@triton.jit
def _huff_dec_2l_kernel(words_ptr, lens_ptr, goff_ptr, lut_ptr, lut1_ptr, sm_ptr, out_ptr, N,
                        L: tl.constexpr, S: tl.constexpr, LMAX: tl.constexpr, K1: tl.constexpr):
    """refill kernel + two-level table: a 2^K1-entry first table (512 B: <= 4 L1 lines per warp gather) resolves
    codes of <= K1 bits (~99% of values); only lanes with a longer code do the masked 2^LMAX lookup."""
    g = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, L)
    ll = tl.load(lens_ptr + g * L + lanes).to(tl.int32) & 0xFFFF
    start = tl.cumsum(ll, 0) - ll
    pos = tl.load(goff_ptr + g) + start.to(tl.int64)
    idx = g * (L * S) + lanes
    m = idx < N
    wi = pos >> 5
    o = (pos & 31).to(tl.uint64)
    w0 = tl.load(words_ptr + wi, mask=m, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
    w1 = tl.load(words_ptr + wi + 1, mask=m, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
    buf = ((w0 << 32) | w1) << o
    nb = 64 - (pos & 31).to(tl.int32)
    wp = wi + 2
    for s in range(S):
        m = idx < N
        e = tl.load(lut1_ptr + (buf >> (64 - K1)).to(tl.int32), mask=m, other=0).to(tl.int32) & 0xFFFF
        lng = m & (e == 0)
        e2 = tl.load(lut_ptr + (buf >> (64 - LMAX)).to(tl.int32), mask=lng, other=0).to(tl.int32) & 0xFFFF
        e = tl.where(lng, e2, e)
        ln = e >> 8
        buf = buf << ln.to(tl.uint64)
        nb -= ln
        need = m & (nb < LMAX)
        w = tl.load(words_ptr + wp, mask=need, other=0).to(tl.uint32, bitcast=True).to(tl.uint64)
        buf = tl.where(need, buf | (w << (32 - nb).to(tl.uint64)), buf)
        nb = tl.where(need, nb + 32, nb)
        wp = tl.where(need, wp + 1, wp)
        smv = tl.load(sm_ptr + idx, mask=m, other=0).to(tl.int32)
        v = ((smv & 0x80) << 8) | ((e & 0xFF) << 7) | (smv & 0x7F)
        tl.store(out_ptr + idx, v.to(tl.int16), mask=m)
        idx += L


def decode_segment(buf: torch.Tensor, meta: dict, out: torch.Tensor, num_warps: int = 4, kernel: str = "2l"):
    """buf: uint8 CUDA tensor holding the segment (segment start = buf[0], 256-B aligned); out: bf16/int16 CUDA [N]
    (flat, contiguous). Launches on the current stream."""
    v = _views(buf, meta)
    o16 = out.view(torch.int16)
    N = meta["N"]
    if N == 0:
        return out
    if kernel == "2l":
        _huff_dec_2l_kernel[(meta["ng"],)](v["words"], v["lens"], v["goff"], v["lut"], v["lut1"], v["sm"], o16, N,
                                           L=meta["L"], S=meta["S"], LMAX=meta["LMAX"], K1=K1, num_warps=num_warps)
        return out
    k = _huff_dec_refill_kernel if kernel == "refill" else _huff_dec_kernel
    k[(meta["ng"],)](v["words"], v["lens"], v["goff"], v["lut"], v["sm"], o16, N,
                     L=meta["L"], S=meta["S"], LMAX=meta["LMAX"], num_warps=num_warps)
    return out


def decode_unit(gz: torch.Tensor, segs: list[dict], out_flat: torch.Tensor):
    """Decode all segments of a unit (GPU copy of its file in gz) into out_flat back to back (segment order)."""
    o = 0
    for m in segs:
        decode_segment(gz[m["offset"]:m["offset"] + m["size"]], m, out_flat[o:o + m["N"]])
        o += m["N"]
    return o
