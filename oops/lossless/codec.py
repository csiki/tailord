"""Lossless bf16 codec: format, CPU encoder/decoder, on-disk store. Design and measurements: docs/lossless_stream.md.

A *segment* = one flat bf16 tensor (or a row range of one) of N values. Each value v (uint16) is split into
    exp = (v >> 7) & 0xFF                      -> canonical Huffman code (per-segment codebook, lengths <= LMAX)
    sm  = ((v >> 8) & 0x80) | (v & 0x7F)       -> stored raw (1 byte; its entropy is ~7.97 bits)
Groups of G = L*S values; in group g, lane j owns values g*G + s*L + j (s < S). The lanes' Huffman bit streams are
concatenated MSB-first in uint32 words; a group starts at a word boundary. Segment parts (each 256-B aligned):
    lut   int16 [2^LMAX]  decode table: sym | len << 8
    lut1  int16 [2^K1]    first-level table (K1 = 8): lut[i << (LMAX-K1)] if that code has len <= K1, else 0
    goff  int64 [ng + 1]  bit offset of each group's stream
    lens  int16 [ng * L]  bits of each lane's stream (uint16)
    sm    uint8 [N]
    words int32 [nw + 2]  (2 words of tail padding: the decoder always reads a 64-bit window)
A *unit* = what one streaming step moves (a 27B block's big tensors in _big_map order, a head chunk, a 35B expert
stack): its segments are concatenated in one file, so a unit = one memcpy + one H2D + one decode launch per segment.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import mmap
import os
import warnings
from pathlib import Path

import numpy as np
import torch

FORMAT = "oops-ll-huff-1"
L_DEF, S_DEF, LMAX_DEF, K1 = 128, 128, 12, 8
ALIGN = 256
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        src = Path(__file__).with_name("csrc") / "huff.cpp"
        _EXT = load(name="oops_lossless_huff", sources=[str(src)], extra_cflags=["-O3", "-march=native", "-fopenmp"],
                    extra_ldflags=["-fopenmp"], verbose=False)
    return _EXT


def _threads(t=None):
    return int(t or os.environ.get("OOPS_LL_THREADS", 8))


# ------------------------------------------------------------------------------------------------ codebook
def huff_lengths(h: np.ndarray, lmax: int = LMAX_DEF) -> np.ndarray:
    """Huffman code lengths for histogram h [256]; length-limited to lmax by halving the counts (nonzero stay >= 1)."""
    h = np.asarray(h, dtype=np.int64).copy()
    sy = np.nonzero(h)[0]
    L = np.zeros(256, np.int64)
    if len(sy) == 1:
        L[sy[0]] = 1
        return L
    while True:
        L[:] = 0
        pq = [(int(h[s]), int(s), [int(s)]) for s in sy]
        heapq.heapify(pq)
        k = 256
        while len(pq) > 1:
            a, _, sa = heapq.heappop(pq)
            b, _, sb = heapq.heappop(pq)
            for s in sa:
                L[s] += 1
            for s in sb:
                L[s] += 1
            heapq.heappush(pq, (a + b, k, sa + sb))
            k += 1
        if L.max() <= lmax:
            return L
        h[sy] = np.maximum(1, h[sy] >> 1)


def canonical(L: np.ndarray, lmax: int = LMAX_DEF):
    """canonical codes [256] int32, decode LUT [2^lmax] int16 (sym | len << 8)."""
    codes = np.zeros(256, np.int64)
    lut = np.zeros(1 << lmax, np.int16)
    order = sorted((int(L[s]), s) for s in range(256) if L[s] > 0)
    code, prev = 0, order[0][0]
    for ln, s in order:
        code <<= ln - prev
        prev = ln
        codes[s] = code
        lo, hi = code << (lmax - ln), (code + 1) << (lmax - ln)
        lut[lo:hi] = s | (ln << 8)
        code += 1
    assert code <= (1 << prev), "Kraft violated"
    return codes.astype(np.int32), lut


def exp_hist(x16: torch.Tensor) -> np.ndarray:
    e = ((x16.view(torch.int16).to(torch.int32) >> 7) & 0xFF)
    return torch.bincount(e, minlength=256).numpy()


# ------------------------------------------------------------------------------------------------ encode / decode
def _al(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def encode(x: torch.Tensor, L: int = L_DEF, S: int = S_DEF, lmax: int = LMAX_DEF, threads=None, sha=True):
    """x: bf16 tensor (any shape, CPU, may be a read-only mapping). Returns (meta dict, list of (offset, np array))
    with offsets relative to the segment start; meta["size"] = total bytes."""
    x16 = x.reshape(-1).view(torch.int16)
    if not x16.is_contiguous():
        x16 = x16.contiguous()
    N = x16.numel()
    th = _threads(threads)
    hist = exp_hist(x16)
    Ls = huff_lengths(hist, lmax)
    codes, lut = canonical(Ls, lmax)
    lens_t = torch.from_numpy(Ls.astype(np.uint8))
    ll, gbits = ext().enc_sizes(x16, lens_t, L, S, th)
    ng = gbits.numel()
    goff = torch.zeros(ng + 1, dtype=torch.int64)
    goff[1:] = gbits.cumsum(0)
    nw = int(goff[-1]) // 32
    words = torch.zeros(nw + 2, dtype=torch.int32)
    sm = torch.empty(N, dtype=torch.uint8)
    ext().enc_write(x16, torch.from_numpy(codes), lens_t, L, S, goff, words, sm, th)
    lens16 = ll.to(torch.int16)      # values <= S*lmax < 2^15
    parts, off = {}, 0
    lut1 = lut[::1 << (lmax - K1)].copy()
    lut1[(lut1.astype(np.int32) >> 8) > K1] = 0
    for nm, arr in (("lut", lut), ("lut1", lut1), ("goff", goff.numpy()), ("lens", lens16.numpy()), ("sm", sm.numpy()),
                    ("words", words.numpy())):
        parts[nm] = (off, arr)
        off = _al(off + arr.nbytes)
    meta = dict(N=N, L=L, S=S, LMAX=lmax, ng=ng, nw=nw, size=off,
                parts={k: [o, int(a.nbytes)] for k, (o, a) in parts.items()},
                bits_exp=float(goff[-1]) / max(N, 1), ratio=off / max(2 * N, 1))
    if sha:
        meta["sha256"] = hashlib.sha256(x16.numpy().view(np.uint8).data).hexdigest()
    return meta, [parts[k] for k in ("lut", "lut1", "goff", "lens", "sm", "words")]


def _views(buf: torch.Tensor, meta: dict):
    """typed views of a segment's parts inside a uint8 tensor `buf` (segment start = buf[0])."""
    P = meta["parts"]
    dts = dict(lut=torch.int16, lut1=torch.int16, goff=torch.int64, lens=torch.int16, sm=torch.uint8, words=torch.int32)
    return {k: buf[o:o + n].view(dts[k]) for k, (o, n) in P.items()}


def decode_cpu(buf: torch.Tensor, meta: dict, out: torch.Tensor | None = None, threads=None) -> torch.Tensor:
    """CPU decode of one segment held in uint8 tensor buf -> bf16 [N]."""
    v = _views(buf, meta)
    if out is None:
        out = torch.empty(meta["N"], dtype=torch.bfloat16)
    ext().decode(v["words"], v["lens"], v["goff"], v["lut"], v["sm"], meta["L"], meta["S"], meta["LMAX"],
                 out.view(torch.int16), _threads(threads))
    return out


def sha256_of(t: torch.Tensor) -> str:
    return hashlib.sha256(t.reshape(-1).contiguous().view(torch.uint8).numpy().data).hexdigest()


# ------------------------------------------------------------------------------------------------ store
class StoreWriter:
    """Writes units (files) of concatenated segments + index.json (written after each unit: resumable)."""

    def __init__(self, root, model: str, extra: dict | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ip = self.root / "index.json"
        self.index = json.loads(self.ip.read_text()) if self.ip.exists() else \
            dict(format=FORMAT, model=model, units={}, **(extra or {}))

    def has(self, unit: str) -> bool:
        u = self.index["units"].get(unit)
        return u is not None and (self.root / u["file"]).exists() and \
            (self.root / u["file"]).stat().st_size == u["size"]

    def write_unit(self, unit: str, tensors: list[tuple[str, torch.Tensor]], verify=True, threads=None):
        fn = unit + ".bin"
        tmp = self.root / (fn + ".tmp")
        segs, off = [], 0
        with open(tmp, "wb") as f:
            for name, t in tensors:
                meta, parts = encode(t, threads=threads)
                for o, arr in parts:
                    f.seek(off + o)
                    arr.tofile(f)
                meta.update(name=name, shape=list(t.shape), offset=off)
                segs.append(meta)
                off += meta["size"]
            f.truncate(off)
        if verify:  # CPU round trip from the written file, by hash
            buf = _map(tmp)
            for m in segs:
                y = decode_cpu(buf[m["offset"]:m["offset"] + m["size"]], m, threads=threads)
                h = sha256_of(y)
                assert h == m["sha256"], f"round trip mismatch {unit}/{m['name']}"
            del buf
        os.replace(tmp, self.root / fn)
        raw = sum(2 * m["N"] for m in segs)
        self.index["units"][unit] = dict(file=fn, size=off, raw=raw, segments=segs)
        tmpi = self.ip.with_suffix(".json.tmp")
        tmpi.write_text(json.dumps(self.index))
        os.replace(tmpi, self.ip)
        return off, raw


def _map(path) -> torch.Tensor:
    """read-only mapping of a file as a uint8 tensor (page cache, no private copy)."""
    n = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.frombuffer(mm, dtype=torch.uint8, count=n)


class Store:
    """Read side: units as read-only uint8 mappings + their segment metadata."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text())
        assert self.index["format"] == FORMAT, self.index["format"]
        self.units = self.index["units"]
        self._maps: dict[str, torch.Tensor] = {}

    def __contains__(self, unit):
        return unit in self.units

    def data(self, unit: str) -> torch.Tensor:
        if unit not in self._maps:
            self._maps[unit] = _map(self.root / self.units[unit]["file"])
        return self._maps[unit]

    def segments(self, unit: str) -> list[dict]:
        return self.units[unit]["segments"]

    def max_unit_bytes(self, units=None) -> int:
        return max(self.units[u]["size"] for u in (units or self.units))

    def decode_unit_cpu(self, unit: str, threads=None) -> list[torch.Tensor]:
        buf = self.data(unit)
        return [decode_cpu(buf[m["offset"]:m["offset"] + m["size"]], m, threads=threads).view(m["shape"])
                for m in self.segments(unit)]

