"""fp32 torch references for the decode GEMV kernels (`oops.kernels.gemv`)."""
from __future__ import annotations

import torch

from oops.kernels.quant import QWeight


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def gemv_ref(x, qw: QWeight, *, bias=None, residual=None, gate_qw: QWeight | None = None,
             norm_w=None, eps: float = 1e-6) -> torch.Tensor:
    """y = epilogue(x' @ W.T) in fp32, where
    x' = rmsnorm(x, norm_w) if norm_w is given else x,
    gated: y = silu(x' @ Wg.T) * (x' @ W.T)   (W = up, Wg = gate)
    then + bias (on the non-gated GEMV, before the gate) and + residual. Returns fp32 [B, N]."""
    xf = rmsnorm(x, norm_w, eps) if norm_w is not None else x.float()
    y = xf @ qw.dequant().T
    if bias is not None:
        y = y + bias.float()
    if gate_qw is not None:
        g = xf @ gate_qw.dequant().T
        y = torch.nn.functional.silu(g) * y
    if residual is not None:
        y = y + residual.float()
    return y
