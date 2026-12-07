#!/usr/bin/env python
"""11-10: B=1 0.107 vs B>=2 0.217 bpb on routes_operations.py. Same math, different numerics at B=1:
(a) prefill in 2 chunks through the state, (b) right-padded by 64 pad tokens, (c) B=2 with a different 2nd row,
(d) B=4 copies. Plus per-layer max |residual| (fp16 overflow check)."""
import math, os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
import torch
from oops.eval.tasks import BitsPerByte
from oops.model.eval_backend import OOpSModel
from oops.model import registry as R
from oops.bench.gpu_wait import wait_gpu_free
D = "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
A = "AutorestCI/azure-sdk-for-python/azure-mgmt-network/azure/mgmt/network/v2016_12_01/operations/routes_operations.py"
wait_gpu_free(20.0)
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = False
m = OOpSModel("models/hf/Qwen3.6-35B-A3B", precision="int4", moe_fmt="int4",
              qckpt=os.path.abspath(f"{D}/runs/gptq_int4/qweights_head8_mtpq.pt"), loglik_token_budget=8192, max_rows=8)
ref = m.ref
docs = dict(BitsPerByte(source="ppl_code", max_chars=600_000).docs())
t = docs[A]; nb = len(t.encode())
ids = [m.doc_start] + m.tok(t)["input_ids"]
T = len(ids) - 1
x = torch.tensor(ids[:-1], device="cuda")
tt = torch.tensor(ids[1:], device="cuda")
other = [m.doc_start] + m.tok(docs["joemicro/Manufacturing/findform.py"])["input_ids"]
MX = {}
for li, blk in enumerate(ref.layers):
    blk.register_forward_hook(lambda mod, a, o, li=li: MX.__setitem__(li, max(MX.get(li, 0), (o[0] if isinstance(o, tuple) else o).float().abs().max().item())))
def bpb(h):
    lp = sum((R.call("lm_head", h[c:c + 256], ref.lm_head).log_softmax(-1).gather(-1, tt[c:c + 256, None])).sum().item()
             for c in range(0, T, 256))
    return -lp / math.log(2) / nb
with torch.inference_mode():
    st = ref.new_state(1, T + 64, mtp=False); h = ref(x[None], st, logits="none").hidden[0]; print("B1 plain", bpb(h), flush=True)
    print("max |block out| per layer B1:", [round(MX[i]) for i in sorted(MX)], flush=True); MX.clear()
    st = ref.new_state(1, T + 64, mtp=False)
    h1 = ref(x[None, :1280], st, logits="none").hidden[0]; h2 = ref(x[None, 1280:], st, logits="none").hidden[0]
    print("B1 2 chunks", bpb(torch.cat([h1, h2])), flush=True)
    st = ref.new_state(1, T + 64, mtp=False)
    xp = torch.cat([x, torch.full((64,), m.pad_id, device="cuda")])
    print("B1 padded+64", bpb(ref(xp[None], st, logits="none").hidden[0, :T]), flush=True)
    for B in (2, 4):
        st = ref.new_state(B, T, mtp=False); h = ref(x[None].expand(B, -1).contiguous(), st, logits="none").hidden[0]
        print(f"B{B} copies", bpb(h), flush=True)
    print("max |block out| per layer B4:", [round(MX[i]) for i in sorted(MX)], flush=True)
    xo = torch.full((2, T), m.pad_id, device="cuda"); xo[0] = x; L2 = min(T, len(other) - 1); xo[1, :L2] = torch.tensor(other[:L2], device="cuda")
    st = ref.new_state(2, T, mtp=False); print("B2 other 2nd row", bpb(ref(xo, st, logits="none").hidden[0]), flush=True)
    st = ref.new_state(2, T, mtp=False); xr = torch.stack([torch.tensor(other[:T] + [m.pad_id] * max(0, T - len(other[:T])), device="cuda"), x])
    print("B2 doc as row 1", None if xr.shape[1] != T else bpb(ref(xr, st, logits="none").hidden[1]), flush=True)
