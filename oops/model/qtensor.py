"""QTensor: a quantized weight that the reference ops accept in place of a dense [out, in] (or stacked
[n, out, in]) tensor. It lets the reference runner hold a 35B-class model in its kernel-native quantized form
(~19 GB int4) and dequantize each matrix on use, so prefill / scoring / the "reference at the same quantization"
run on the 24 GB card without a dense copy.

    w = QTensor(qw, (N, K))                        # dense-equivalent [N, K]
    w = QTensor(qw, (E, Ne, K))                    # stacked experts: qw is [(E*Ne), K]; w[e] -> QTensor [Ne, K]
    F.linear(x, w.dense(x.dtype))                  # what oops.model.ref_ops.linear does

Row slicing is free (row-wise quantization): `w.rows(r0, n)` is a view of the same packed data, so the reference
params can alias the fused FastModel weights ([qkv|z|b|a], [q|k|v], stacked experts) without a copy.
"""
from __future__ import annotations

import torch

from oops.kernels.quant import QWeight, dequantize


def _row_view(qw: QWeight, r0: int, n: int) -> QWeight:
    return QWeight(qw.fmt, n, qw.K, qw.data[r0:r0 + n],
                   scale=None if qw.scale is None else qw.scale[r0:r0 + n],
                   sz=None if qw.sz is None else qw.sz[r0:r0 + n], group=qw.group, sym=qw.sym)


class QTensor:
    def __init__(self, qw: QWeight, shape: tuple, dtype: torch.dtype = torch.float16, extra: QWeight | None = None):
        """extra: for a stacked [E+1, Ne, K] tensor whose last expert (index E, e.g. the shared expert) has its own
        QWeight [Ne, K] in another format; qw then holds experts 0 .. E-1 ([E*Ne, K])."""
        n = 1
        for s in shape[:-1]:
            n *= s
        if extra is not None:
            assert len(shape) == 3 and extra.N == shape[1] and extra.K == shape[-1], (shape, extra.N, extra.K)
            n -= shape[1]
        assert n == qw.N and shape[-1] == qw.K, (shape, qw.N, qw.K)
        self.qw, self.shape, self.dtype, self.extra = qw, tuple(shape), dtype, extra

    # tensor-like surface used by the reference code
    @property
    def device(self):
        return self.qw.data.device

    @property
    def ndim(self):
        return len(self.shape)

    def size(self, i=None):
        return self.shape if i is None else self.shape[i]

    def rows(self, r0: int, n: int) -> "QTensor":
        assert self.ndim == 2
        return QTensor(_row_view(self.qw, r0, n), (n, self.shape[1]), self.dtype)

    def __getitem__(self, e) -> "QTensor":
        """Expert e of a stacked [E, Ne, K] tensor (int index only)."""
        assert self.ndim == 3 and isinstance(e, int), (self.shape, e)
        Ne = self.shape[1]
        if self.extra is not None and e == self.shape[0] - 1:
            return QTensor(self.extra, self.shape[1:], self.dtype)
        return QTensor(_row_view(self.qw, e * Ne, Ne), self.shape[1:], self.dtype)

    def dense(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        w = dequantize(self.qw)
        if self.extra is not None:
            w = torch.cat([w, dequantize(self.extra)], 0)
        return w.to(dtype or self.dtype).view(self.shape)

    def nbytes(self) -> int:
        return self.qw.nbytes() + (self.extra.nbytes() if self.extra is not None else 0)

    def __repr__(self):
        return f"QTensor({self.qw.fmt}, {self.shape})"


def dense(w, dtype=None) -> torch.Tensor:
    """w if it is a tensor, else its dequantized dense form."""
    return w.dense(dtype) if isinstance(w, QTensor) else w
