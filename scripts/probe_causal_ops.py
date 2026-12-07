#!/usr/bin/env python
"""11-10: prefix outputs depend on the total length T (first-1024-token nats/tok 0.3275 at T=1024 vs 0.3347 at 1025).
Hooks every block's mixer / ffn / norm, compares positions < 1024 between T=1024 and T=1025 (B=1)."""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
import torch
from oops.eval.tasks import BitsPerByte
from oops.model.eval_backend import OOpSModel
from oops.bench.gpu_wait import wait_gpu_free
D = "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
A = "AutorestCI/azure-sdk-for-python/azure-mgmt-network/azure/mgmt/network/v2016_12_01/operations/routes_operations.py"
wait_gpu_free(20.0)
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = False
m = OOpSModel("models/hf/Qwen3.6-35B-A3B", precision="int4", moe_fmt="int4",
              qckpt=os.path.abspath(f"{D}/runs/gptq_int4/qweights_head8_mtpq.pt"), loglik_token_budget=8192, max_rows=8)
ref = m.ref
ids = [m.doc_start] + m.tok(dict(BitsPerByte(source="ppl_code", max_chars=600_000).docs())[A])["input_ids"]
P = 1024
OUT = {}
def hook(name):
    def f(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        OUT[name] = o[0, :P].float().cpu()
        OUT[name + ".in"] = inp[0][0, :P].float().cpu()
    return f
for li, blk in enumerate(ref.layers):
    for nm in ("mixer", "ffn"):
        mod = getattr(blk, nm, None)
        if mod is not None: mod.register_forward_hook(hook(f"L{li:02d}.{nm}"))
res = {}
for T in (1024, 1025, 1088):
    OUT.clear()
    with torch.inference_mode():
        st = ref.new_state(1, T, mtp=False); ref(torch.tensor(ids[:T], device="cuda")[None], st, logits="none")
    res[T] = dict(OUT)
for T2 in (1025, 1088):
    print(f"--- T=1024 vs T={T2}, positions < {P}: rel diff of output (and of the module input)")
    n = 0
    for k in sorted(k for k in res[1024] if not k.endswith(".in")):
        a, b = res[1024][k], res[T2][k]
        r = ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6))
        ai, bi = res[1024][k + ".in"], res[T2][k + ".in"]
        ri = ((ai - bi).norm(dim=-1) / ai.norm(dim=-1).clamp(min=1e-6))
        print(f"{k:12s} out max {r.max():.2e} med {r.median():.2e} exact0 {(r == 0).float().mean():.2f} | in max {ri.max():.2e} exact0 {(ri == 0).float().mean():.2f}")
        n += 1
        if n >= 12: break
