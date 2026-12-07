"""Check oops/model/fastpath.py: fla Triton conv vs HF reference conv (forward + grads), bf16, Qwen3.5 GDN shapes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from oops.model import fastpath  # noqa: E402

assert fastpath.patch_qwen35_conv()
from transformers.models.qwen3_5 import modeling_qwen3_5 as M  # noqa: E402

torch.manual_seed(0)
for D, T in ((6144, 2048), (8192, 512)):
    x = torch.randn(2, D, T, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(D, 4, device="cuda") * 0.3).requires_grad_(True)
    b = None
    outs = []
    for fn in (M._ref_causal_conv1d_fn, M.causal_conv1d_fn):
        x.grad = w.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = fn(x, w, b, activation="silu")
        g = torch.randn_like(y, dtype=torch.float32)
        (y.float() * g).sum().backward() if fn is M._ref_causal_conv1d_fn else None
        if fn is not M._ref_causal_conv1d_fn:
            torch.manual_seed(1)
        outs.append(y.float().detach())
    torch.manual_seed(1)
    rel = (outs[0] - outs[1]).norm() / outs[0].norm()
    # gradients with a shared upstream gradient
    gs = []
    up = torch.randn(2, D, T, device="cuda")
    for fn in (M._ref_causal_conv1d_fn, M.causal_conv1d_fn):
        x.grad = w.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = fn(x, w, b, activation="silu")
        (y.float() * up).sum().backward()
        gs.append((x.grad.float().clone(), w.grad.float().clone()))
    rx = (gs[0][0] - gs[1][0]).norm() / gs[0][0].norm()
    rw = (gs[0][1] - gs[1][1]).norm() / gs[0][1].norm()
    print(f"D {D} T {T}: fwd rel {rel:.2e}  dx rel {rx:.2e}  dw rel {rw:.2e}")
    assert rel < 2e-2 and rx < 2e-2 and rw < 2e-2
print("PASS")
