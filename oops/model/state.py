"""Explicit inference state: one object per layer, batched over sequences (rows).

    KVCache   softmax-attention layer: k, v [B, n_kv, max_len, d_h] (bf16), filled up to `ModelState.lengths`
    GDNState  Gated DeltaNet layer:    conv [B, conv_dim, K-1] (activation dtype), ssm [B, n_v, d_k, d_v] (fp32)
    None      stateless layer (no-op mixer)

`ModelState.lengths[b]` = tokens already consumed by row b (shared by all layers of the main model; the MTP
head has its own `ModelState`). Every forward call appends the same number T of tokens to each selected row;
rows may start at different lengths (ragged batches: prefill rows one at a time with `rows=[i]`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


def host_start(start):
    """Host copy of a Ctx start tensor without a device sync when the model attached one (OopsModel._ctx sets
    start.oops_host); otherwise one .tolist() sync."""
    h = getattr(start, "oops_host", None)
    return list(h) if h is not None else start.tolist()


@dataclass
class KVCache:
    k: torch.Tensor
    v: torch.Tensor

    @classmethod
    def alloc(cls, B, n_kv, max_len, d_h, dtype, device):
        z = lambda: torch.zeros(B, n_kv, max_len, d_h, dtype=dtype, device=device)  # noqa: E731
        return cls(z(), z())

    def write(self, k, v, start: torch.Tensor, rows):
        """k, v: [B', T, n_kv, d_h] for state rows `rows` (slice or LongTensor), written at start[b] .. +T-1."""
        T = k.shape[1]
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        sh = host_start(start)
        if all(x == sh[0] for x in sh):
            s = sh[0]
            self.k[rows, :, s:s + T] = k
            self.v[rows, :, s:s + T] = v
        else:
            idx = range(self.k.shape[0])[rows] if isinstance(rows, slice) else rows.tolist()
            for i, (r, s) in enumerate(zip(idx, sh)):
                self.k[r, :, s:s + T] = k[i]
                self.v[r, :, s:s + T] = v[i]

    def nbytes(self):
        return self.k.nbytes + self.v.nbytes


def quant_kv_rows(x: torch.Tensor):
    """x [..., D] (fp16 values) -> (int8 q [..., D], fp16 scale [...]): per-row absmax / 127, scale rounded to fp16,
    q = clamp(rint(x / s), +-127). Same numerics as oops.kernels.attn_decode._quant_row (the decode writer)."""
    xf = x.float()
    s = (xf.abs().amax(-1) / 127.0).clamp_min(1e-8).half()
    q = torch.round(xf / s.float()[..., None]).clamp_(-127, 127).to(torch.int8)
    return q, s


class QKVCache:
    """int8 KV cache with per-(row, kv head, token) fp16 absmax scales, layout as the fast path's int8 caches:
    kq / vq int8 [B, n_kv, max_len, d_h], ks / vs fp16 [B, n_kv, max_len]. `write` quantizes (quant_kv_rows);
    `k` / `v` are fp16 dequantized copies of the filled prefix (what the reference attention reads), so prefill
    attention sees exactly the values decode will read from the cache."""

    def __init__(self, kq, vq, ks, vs):
        self.kq, self.vq, self.ks, self.vs = kq, vq, ks, vs
        self.n = 0  # filled prefix (max over rows)

    def write(self, k, v, start: torch.Tensor, rows):
        T = k.shape[1]
        kq, ks = quant_kv_rows(k.transpose(1, 2))
        vq, vs = quant_kv_rows(v.transpose(1, 2))
        sh = host_start(start)
        if all(x == sh[0] for x in sh):
            s = sh[0]
            self.kq[rows, :, s:s + T], self.ks[rows, :, s:s + T] = kq, ks
            self.vq[rows, :, s:s + T], self.vs[rows, :, s:s + T] = vq, vs
            self.n = max(self.n, s + T)
        else:
            idx = range(self.kq.shape[0])[rows] if isinstance(rows, slice) else rows.tolist()
            for i, (r, s) in enumerate(zip(idx, sh)):
                self.kq[r, :, s:s + T], self.ks[r, :, s:s + T] = kq[i], ks[i]
                self.vq[r, :, s:s + T], self.vs[r, :, s:s + T] = vq[i], vs[i]
                self.n = max(self.n, s + T)

    @staticmethod
    def _deq(q, s, n):
        return (q[:, :, :n].half() * s[:, :, :n, None]).contiguous()

    @property
    def k(self):
        return self._deq(self.kq, self.ks, self.n)

    @property
    def v(self):
        return self._deq(self.vq, self.vs, self.n)

    def nbytes(self):
        return sum(t.nbytes for t in (self.kq, self.vq, self.ks, self.vs))


@dataclass
class GDNState:
    conv: torch.Tensor
    ssm: torch.Tensor

    @classmethod
    def alloc(cls, B, conv_dim, K, n_v, d_k, d_v, dtype, device, state_dtype=torch.float32):
        return cls(torch.zeros(B, conv_dim, K - 1, dtype=dtype, device=device),
                   torch.zeros(B, n_v, d_k, d_v, dtype=state_dtype, device=device))

    def nbytes(self):
        return self.conv.nbytes + self.ssm.nbytes


@dataclass
class ModelState:
    layers: list            # KVCache | GDNState | None per layer
    lengths: torch.Tensor   # [B] long, on the model device
    max_len: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def batch(self) -> int:
        return self.lengths.shape[0]

    def nbytes(self) -> int:
        return sum(s.nbytes() for s in self.layers if s is not None)

    def reset(self, rows=None):
        rows = slice(None) if rows is None else rows
        self.lengths[rows] = 0
        for s in self.layers:
            if s is None:
                continue
            for t in vars(s).values():
                t[rows] = 0
