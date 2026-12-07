"""The synthetic 16-layer MLP chain used to validate and benchmark the megakernel (doc 03 §7 week 1).

Per layer (B = 1):  x' = RMSNorm(x) * g;  h = silu(x' Wg^T) * (x' Wu^T);  x = x + h Wd^T.

Baselines with the stand-alone kernels of `oops.kernels.gemv` (2 kernels/layer: the RMSNorm and
SwiGLU are fused into the up/gate GEMV, the residual into the down GEMV), eager or in a CUDA graph,
and an unfused 5-op variant (torch RMSNorm / silu*mul / add between three plain GEMVs).
"""
from __future__ import annotations

import torch

from ..kernels.gemv import gemv
from ..kernels.quant import quantize


def make_layers(fmt: str, H: int, I: int, n_layers: int, seed: int = 0, device="cuda") -> list[dict]:
    g = torch.Generator(device=device).manual_seed(seed)
    layers = []
    for _ in range(n_layers):
        def w(n, k):
            return torch.randn(n, k, device=device, generator=g) * (1.0 / k ** 0.5)
        layers.append({
            "norm": (torch.rand(H, device=device, generator=g) * 0.5 + 0.75).half(),
            "up": quantize(w(I, H), fmt), "gate": quantize(w(I, H), fmt), "down": quantize(w(H, I), fmt),
        })
    return layers


def chain_bytes(layers) -> int:
    return sum(q.nbytes() for L in layers for q in (L["up"], L["gate"], L["down"]))


def reference(layers, x: torch.Tensor, eps: float = 1e-6, round_fp16: bool = True) -> torch.Tensor:
    """fp32 math on the exactly-dequantized weights; activations rounded to fp16 at the same points
    as the kernels store them (round_fp16)."""
    r = (lambda t: t.half().float()) if round_fp16 else (lambda t: t)
    x = x.float()
    for L in layers:
        xn = x * torch.rsqrt(x.pow(2).mean() + eps) * L["norm"].float()
        u = xn @ L["up"].dequant().T
        gt = xn @ L["gate"].dequant().T
        h = r(torch.nn.functional.silu(gt) * u)
        x = r(x + h @ L["down"].dequant().T)
    return x


class GemvChain:
    """Stand-alone kernels; `fused` = 2 gemv launches/layer, else 5 ops/layer (3 gemv + torch)."""

    def __init__(self, layers, x: torch.Tensor, fused: bool = True, eps: float = 1e-6):
        self.layers, self.x, self.fused, self.eps = layers, x, fused, eps
        H, I = x.numel(), layers[0]["up"].N
        dev = x.device
        n = len(layers)
        self.h = [torch.empty(1, I, dtype=torch.float16, device=dev) for _ in range(n)]
        self.xs = [torch.empty(1, H, dtype=torch.float16, device=dev) for _ in range(n)]
        if not fused:
            self.u = [torch.empty(1, I, dtype=torch.float16, device=dev) for _ in range(n)]
            self.gt = [torch.empty(1, I, dtype=torch.float16, device=dev) for _ in range(n)]
            self.d = [torch.empty(1, H, dtype=torch.float16, device=dev) for _ in range(n)]

    def __call__(self):
        x = self.x.view(1, -1)
        for i, L in enumerate(self.layers):
            if self.fused:
                gemv(x, L["up"], gate=L["gate"], norm_w=L["norm"], eps=self.eps, out=self.h[i])
                gemv(self.h[i], L["down"], residual=x, out=self.xs[i])
            else:
                xf = x.float()
                xn = ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).half() * L["norm"])
                gemv(xn, L["up"], out=self.u[i])
                gemv(xn, L["gate"], out=self.gt[i])
                torch.mul(torch.nn.functional.silu(self.gt[i]), self.u[i], out=self.h[i])
                gemv(self.h[i], L["down"], out=self.d[i])
                torch.add(x, self.d[i], out=self.xs[i])
            x = self.xs[i]
        return self.xs[-1].view(-1)
