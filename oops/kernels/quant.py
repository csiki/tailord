"""Weight quantization + packing for the decode GEMV kernels (`oops.kernels.gemv`).

All weights follow the torch.nn.Linear convention: W is [N, K] (out_features x in_features),
y = x @ W.T. Rows (N) are independent; K is the reduction dim and is always contiguous.

Formats (`QWeight.fmt`)
-----------------------
fp16   data  fp16 [N, K]
int8   data  int8 [N, K] in *block-interleaved* K order (below), symmetric per output channel:
       W ~= q * scale[n]; scale fp16 [N].
int4   data  int32 [N, K/8] (block-interleaved), group size G (multiple of 128; default 128) along
       K, symmetric or asymmetric:
           W[n, k] ~= (q[n, k] - zero[n, g]) * scale[n, g],  g = k // G,  q in [0, 15].
       scale fp16 [N, K/G]; zero fp16 [N, K/G] (integer-valued; 8.0 for symmetric).
       Stored as one fp16x2 pair per group, `sz` = fp16 [N, K/G, 2] = (scale, -zero*scale),
       so the kernel dequantizes with a single FMA: w = q * s + b.

       **Interleaved nibble order (Marlin-style).** Each int32 word holds 8 word-local
       elements e0..e7 (e_{2p+h} = pair p, half h; which K indices they are is set by the block
       interleave below) in nibbles (nibble i = bits 4i..4i+3) in the order

           nibble:  0   1   2   3   4   5   6   7
           element: e0  e2  e4  e6  e1  e3  e5  e7

       i.e. element e_j sits at nibble PERM4[j] with PERM4 = [0, 4, 1, 5, 2, 6, 3, 7].
       Then for the 16-bit halves of the word, (w >> 4t) & 0x000F000F holds (e_{2t}, e_{2t+1})
       in the (low, high) halves, and one `lop3` ((w>>4t) & 0x000F000F | 0x64006400) turns them
       into the fp16x2 pair (1024 + e_{2t}, 1024 + e_{2t+1}). For odd t the 4-bit shift is folded
       into the mask 0x00F000F0 (value 1024 + 16 q, fixed by an fma with 1/16 and -64), as
       Marlin does, so 8 weights cost 1 shift + 4 lop3 + 4 f16x2 sub/fma. See `gemv._ptx_dq_int4`.

       **Block interleave (int8, int4, int3, int2).** A word holds P = 2 (int8) / 4 (int4) /
       8 (int2, int3 lo plane) f16x2 "pairs". Within each block of BW consecutive words (BW = 16,
       or 8 for P = 8, so that a block of 2*P*BW elements is one 128-group for the quantized
       formats), word j's pair p holds the logical elements 2*(BW*p + j) + {0, 1}. So for a fixed pair index p, consecutive words
       read *consecutive* x pairs: the kernels load the matching activations with 16-byte vector
       loads (x32[blk*BW*P + BW*p + j]) instead of strided 4-byte loads. The order inside a word
       is then the nibble/byte order above applied to the word-local elements (2p + h).
       (`interleave_k` / `deinterleave_k` convert.)

int2   data  int32 [N, K/16] (block-interleaved), group G, asymmetric/symmetric like int4, q in [0, 3].
       Element e_j sits at 2-bit slot PERM2[j] (slot i = bits 2i..2i+1),
       PERM2 = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15], so that
       (w >> 2t) & 0x00030003 holds (e_{2t}, e_{2t+1}) for t = 0..7.
int3   data  int32 [N, K/16 + K/32] = [lo plane | hi plane] per row, group G as for int4, q in [0, 7].
       lo plane: the int2 packing (PERM2) of the low 2 bits of q (K/16 words).
       hi plane: word m holds bit 2 of the 32 elements 32m..32m+31; element 32m + 16h + j sits at
       bit 2*PERM2[j] + h, so (hi >> (2t + h)) & 0x00010001 is the pair (e_{2t}, e_{2t+1}) of
       half h, aligned with the lo-plane word 2m + h. Dequant = 2 shifts + 2 lop3 + 1 sub per pair.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

PERM4 = [0, 4, 1, 5, 2, 6, 3, 7]
PERM2 = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
BITS = {"fp16": 16, "int8": 8, "int4": 4, "int3": 3, "int2": 2}


@dataclass
class QWeight:
    fmt: str
    N: int
    K: int
    data: torch.Tensor
    scale: torch.Tensor | None = None  # int8: [N]
    sz: torch.Tensor | None = None  # int2/3/4: [N, K/G, 2] fp16 (scale, -zero*scale)
    group: int = 0
    sym: bool = True
    meta: dict = field(default_factory=dict)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.data, self.scale, self.sz) if t is not None)

    def dequant(self) -> torch.Tensor:
        """Exact fp32 dequantization of what the kernel computes with (reference path)."""
        return dequantize(self)


# ----------------------------------------------------------------------------- RTN quantizers
def rtn_int8(w: torch.Tensor):
    """Symmetric per-output-channel int8. Returns (q int8 [N,K], scale fp16 [N])."""
    w = w.float()
    s = (w.abs().amax(1) / 127.0).clamp_min(1e-8).half()
    q = torch.clamp(torch.round(w / s.float()[:, None]), -127, 127).to(torch.int8)
    return q, s


def rtn_group(w: torch.Tensor, bits: int, group: int = 128, sym: bool = False):
    """Round-to-nearest group quantization along K. Returns (q uint8 [N,K] in [0, 2^b-1],
    scale fp16 [N,K/G], zero fp16 [N,K/G] integer-valued)."""
    N, K = w.shape
    assert K % group == 0, (K, group)
    qmax = (1 << bits) - 1
    wg = w.float().reshape(N, K // group, group)
    if sym:
        mid = float(1 << (bits - 1))  # zero point 2^(b-1); range [-mid, mid-1]
        s = wg.abs().amax(-1) / max(mid - 0.5, 1.0)
        s = s.clamp_min(1e-8).half()
        s = torch.where(s == 0, torch.full_like(s, 1e-7), s)
        z = torch.full_like(s, mid)
    else:
        lo, hi = wg.amin(-1), wg.amax(-1)
        s = ((hi - lo) / qmax).clamp_min(1e-8).half()
        s = torch.where(s == 0, torch.full_like(s, 1e-7), s)  # 1e-8 underflows to 0 in fp16 (all-zero group -> NaN)
        z = torch.clamp(torch.round(-lo / s.float()), 0, qmax).half()
    q = torch.clamp(torch.round(wg / s.float()[..., None] + z.float()[..., None]), 0, qmax)
    return q.to(torch.uint8).reshape(N, K), s, z


# ----------------------------------------------------------------------------- packing
def _pack_slots(q: torch.Tensor, bits: int, perm: list[int]) -> torch.Tensor:
    """q uint8 [N, K] -> int32 [N, K/len(perm)]; element j of each word goes to slot perm[j]."""
    N, K = q.shape
    per = len(perm)
    qq = q.to(torch.int64).reshape(N, K // per, per)
    word = torch.zeros(N, K // per, dtype=torch.int64, device=q.device)
    for j, slot in enumerate(perm):
        word |= qq[..., j] << (bits * slot)
    return (word - ((word >> 31) << 32)).to(torch.int32)  # reinterpret as signed int32


def _unpack_slots(p: torch.Tensor, bits: int, perm: list[int]) -> torch.Tensor:
    N, W = p.shape
    w = p.to(torch.int64) & 0xFFFFFFFF
    mask = (1 << bits) - 1
    out = torch.stack([(w >> (bits * slot)) & mask for slot in perm], -1)
    return out.reshape(N, W * len(perm)).to(torch.uint8)


def pack_int4(q):
    return _pack_slots(q, 4, PERM4)


def unpack_int4(p):
    return _unpack_slots(p, 4, PERM4)


def pack_int2(q):
    return _pack_slots(q, 2, PERM2)


def unpack_int2(p):
    return _unpack_slots(p, 2, PERM2)


def pack_int3(q):
    """q in [0,7], [N,K] -> int32 [N, K/16 + K/32] (lo plane | hi plane); see module docstring."""
    N, K = q.shape
    assert K % 32 == 0
    lo = pack_int2(q & 3)
    hi = (q >> 2).to(torch.int64).reshape(N, K // 32, 2, 16)
    hw = torch.zeros(N, K // 32, dtype=torch.int64, device=q.device)
    for h in range(2):
        for j, slot in enumerate(PERM2):
            hw |= hi[:, :, h, j] << (2 * slot + h)
    hw = (hw - ((hw >> 31) << 32)).to(torch.int32)
    return torch.cat([lo, hw], 1).contiguous()


def unpack_int3(p, K: int | None = None):
    N, W = p.shape
    K = K or W * 32 // 3
    lo = unpack_int2(p[:, : K // 16]).to(torch.int64)
    hw = p[:, K // 16:].to(torch.int64) & 0xFFFFFFFF
    hi = torch.stack([torch.stack([(hw >> (2 * slot + h)) & 1 for slot in PERM2], -1) for h in range(2)], -2)
    return (lo | (hi.reshape(N, K) << 2)).to(torch.uint8)


def block_words(P: int) -> int:
    """Words per interleave block: 16 (int8, int4), 8 (int2/int3: one 128-element group)."""
    return 8 if P == 8 else 16


def interleave_k(q: torch.Tensor, P: int) -> torch.Tensor:
    """Logical K order -> physical (block-interleaved) order for words of P f16x2 pairs."""
    N, K = q.shape
    BW = block_words(P)
    assert K % (2 * P * BW) == 0, (K, P)
    return q.reshape(N, K // (2 * P * BW), P, BW, 2).permute(0, 1, 3, 2, 4).reshape(N, K)


def deinterleave_k(q: torch.Tensor, P: int) -> torch.Tensor:
    N, K = q.shape
    BW = block_words(P)
    return q.reshape(N, K // (2 * P * BW), BW, P, 2).permute(0, 1, 3, 2, 4).reshape(N, K)


# ----------------------------------------------------------------------------- top level
def quantize(w: torch.Tensor, fmt: str, group: int = 128, sym: bool = False) -> QWeight:
    """RTN-quantize an [N, K] weight into a kernel-ready QWeight."""
    N, K = w.shape
    if fmt == "fp16":
        return QWeight("fp16", N, K, w.half().contiguous())
    if fmt == "int8":
        q, s = rtn_int8(w)
        return QWeight("int8", N, K, interleave_k(q, 2).contiguous(), scale=s.contiguous())
    bits = {"int4": 4, "int3": 3, "int2": 2}[fmt]
    q, s, z = rtn_group(w, bits, group, sym)
    assert group % 128 == 0, "the block interleave needs group % 128 == 0"
    q = interleave_k(q, 4 if fmt == "int4" else 8)
    data = {"int4": pack_int4, "int3": pack_int3, "int2": pack_int2}[fmt](q).contiguous()
    b = (-(z.float() * s.float())).half()
    sz = torch.stack([s, b], -1).contiguous()
    return QWeight(fmt, N, K, data, sz=sz, group=group, sym=sym)


def unpack_q(qw: QWeight) -> torch.Tensor:
    """Integer codes in logical K order, uint8 [N, K]."""
    if qw.fmt == "int4":
        return deinterleave_k(unpack_int4(qw.data), 4)
    return deinterleave_k({"int3": unpack_int3, "int2": unpack_int2}[qw.fmt](qw.data), 8)


def dequantize(qw: QWeight) -> torch.Tensor:
    """fp32 [N, K] weight exactly as the kernels see it (q*s + b with fp16 s, b)."""
    if qw.fmt == "fp16":
        return qw.data.float()
    if qw.fmt == "int8":
        return deinterleave_k(qw.data, 2).float() * qw.scale.float()[:, None]
    q = unpack_q(qw).float().reshape(qw.N, qw.K // qw.group, qw.group)
    s, b = qw.sz[..., 0].float(), qw.sz[..., 1].float()
    return (q * s[..., None] + b[..., None]).reshape(qw.N, qw.K)


def hiplane_int4(qw: QWeight) -> QWeight:
    """X3 emulation (plan/THROUGHPUT_NEXT.md): the int4 weight as seen when only the high 2-bit plane of every code is
    read: q -> (q & 0b1100), and the group offset b += 1.5 * s so each weight sits at the centre of its 4-code bin.
    Same layout and dtype as qw (codes stay int4), so every int4 kernel can run it."""
    assert qw.fmt == "int4" and qw.data.dtype == torch.int32, (qw.fmt, qw.data.dtype)
    data = qw.data & torch.tensor(-858993460, dtype=torch.int32, device=qw.data.device)  # 0xCCCCCCCC
    sz = qw.sz.clone()
    sz[..., 1] = (sz[..., 1].float() + 1.5 * sz[..., 0].float()).half()
    return QWeight("int4", qw.N, qw.K, data, sz=sz, group=qw.group, sym=qw.sym, meta=dict(qw.meta, hiplane=True))

