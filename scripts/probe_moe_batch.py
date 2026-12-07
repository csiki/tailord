#!/usr/bin/env python
"""11-10: is the prefill MoE batch-dependent? Same layer-0 MoE input, run at B=1 and B=2 (identical rows)."""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OOPS_PREFILL", "fast")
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
t = dict(BitsPerByte(source="ppl_code", max_chars=600_000).docs())[A]
ids = [m.doc_start] + m.tok(t)["input_ids"]
x = torch.tensor(ids[:-1], device="cuda")[None]
IN = {}
for li in (0, 1, 20):
    ref.layers[li].ffn.register_forward_pre_hook(lambda mod, a, li=li: (IN.setdefault(li, a[0][0].detach().clone()), None)[1])
with torch.inference_mode():
    st = ref.new_state(1, x.shape[1], mtp=False); ref(x, st, logits="none"); del st
    for li, h in IN.items():
        f = ref.layers[li].ffn
        import inspect
        print("ffn forward sig", inspect.signature(f.forward), flush=True) if li == 0 else None
        o1 = f(h[None])
        o1 = o1[0] if isinstance(o1, tuple) else o1
        o2 = f(h[None].expand(2, -1, -1).contiguous())
        o2 = o2[0] if isinstance(o2, tuple) else o2
        o1b = f(h[None])
        o1b = o1b[0] if isinstance(o1b, tuple) else o1b
        for name, a, b in (("B1 vs B1 rerun", o1[0], o1b[0]), ("B1 vs B2 row0", o1[0], o2[0]), ("B2 row0 vs row1", o2[0], o2[1])):
            r = (a.float() - b.float()).norm(dim=-1) / a.float().norm(dim=-1).clamp(min=1e-6)
            print(f"L{li} {name:16s} max {r.max():.2e} med {r.median():.2e} n>1e-2 {(r > 1e-2).sum().item()}", flush=True)
        # halves: T split at 1280
        o3 = f(h[None, :1280]); o3 = o3[0] if isinstance(o3, tuple) else o3
        r = (o1[0, :1280].float() - o3[0].float()).norm(dim=-1) / o1[0, :1280].float().norm(dim=-1)
        print(f"L{li} B1 full vs B1 first-half T: max {r.max():.2e} n>1e-2 {(r > 1e-2).sum().item()}", flush=True)
