#!/usr/bin/env python
"""11-10: B=1 single-shot scoring of routes_operations.py at T=2560 gives 0.107 bpb vs ~0.22 for any other numerics.
Score prefixes of two docs at lengths around multiples of 64/256 (B=1, one shot), mean nats/token over the first
1024 tokens (shared by all lengths) + whole prefix."""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
import torch
from oops.eval.tasks import BitsPerByte
from oops.model.eval_backend import OOpSModel
from oops.model import registry as R
from oops.bench.gpu_wait import wait_gpu_free
D = "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
wait_gpu_free(20.0)
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = False
m = OOpSModel("models/hf/Qwen3.6-35B-A3B", precision="int4", moe_fmt="int4",
              qckpt=os.path.abspath(f"{D}/runs/gptq_int4/qweights_head8_mtpq.pt"), loglik_token_budget=8192, max_rows=8)
ref = m.ref
docs = dict(BitsPerByte(source="ppl_code", max_chars=600_000).docs())
for name in ("AutorestCI/azure-sdk-for-python/azure-mgmt-network/azure/mgmt/network/v2016_12_01/operations/routes_operations.py",
             "xlevus/python-diana/docs/source/conf.py"):
    ids = [m.doc_start] + m.tok(docs[name])["input_ids"]
    print(name[-40:], len(ids), flush=True)
    for T in (1024, 1025, 1088, 1279, 1280, 1281, 2047, 2048, 2049, 2304, 2496, 2559, 2560):
        if T + 1 > len(ids): continue
        x = torch.tensor(ids[:T], device="cuda")[None]; tt = torch.tensor(ids[1:T + 1], device="cuda")
        with torch.inference_mode():
            st = ref.new_state(1, T, mtp=False); h = ref(x, st, logits="none").hidden[0]
            lp = torch.cat([R.call("lm_head", h[c:c + 256], ref.lm_head).log_softmax(-1).gather(-1, tt[c:c + 256, None])[:, 0] for c in range(0, T, 256)])
        print(f"  T={T:5d} T%64={T % 64:2d} T%256={T % 256:3d}  nats/tok first1024 {-lp[:1024].mean():.4f}  all {-lp.mean():.4f}", flush=True)
