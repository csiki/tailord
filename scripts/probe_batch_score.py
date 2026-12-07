#!/usr/bin/env python
"""11-10: does likelihood scoring depend on the batch? routes_operations.py (2560 tokens) scores 0.216 bpb in the
suite (batched) and 0.107 alone (native int4). Scores one doc alone / with its suite neighbours / as 3 copies, with
OOPS_PREFILL fast and ref. Output: data/measurements/served_k/probe_batch.json"""
import json, math, os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
import sys
mode = sys.argv[1] if len(sys.argv) > 1 else "fast"
os.environ["OOPS_PREFILL"] = mode
import torch
from oops.eval.tasks import BitsPerByte
from oops.eval.model import RollingRequest
from oops.model.eval_backend import OOpSModel
from oops.bench.gpu_wait import wait_gpu_free
D = "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
A = "AutorestCI/azure-sdk-for-python/azure-mgmt-network/azure/mgmt/network/v2016_12_01/operations/routes_operations.py"
wait_gpu_free(20.0)
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = False
m = OOpSModel("models/hf/Qwen3.6-35B-A3B", precision="int4", moe_fmt="int4",
              qckpt=os.path.abspath(f"{D}/runs/gptq_int4/qweights_head8_mtpq.pt"), loglik_token_budget=8192, max_rows=8)
docs = BitsPerByte(source="ppl_code", max_chars=600_000).docs()
tl = {d: len(m.tok(t)["input_ids"]) for d, t in docs}
order = sorted(tl, key=lambda d: -tl[d])
i = order.index(A)
nb = order[max(0, i - 2): i + 3]  # length neighbours (the suite batches by descending length, 3 rows of ~2.5k)
T = dict(docs)
bpb = lambda lp, d: -lp / math.log(2) / len(T[d].encode())
res = {"mode": mode, "neighbours": nb, "lens": [tl[d] for d in nb]}
(lp, _), = m.loglikelihood_rolling([RollingRequest(T[A])]); res["alone"] = bpb(lp, A)
out = m.loglikelihood_rolling([RollingRequest(T[d]) for d in nb]); res["with_neighbours"] = {d: bpb(o[0], d) for d, o in zip(nb, out)}
out = m.loglikelihood_rolling([RollingRequest(T[A])] * 3); res["copies3"] = [bpb(o[0], A) for o in out]
for d in nb:
    (lp, _), = m.loglikelihood_rolling([RollingRequest(T[d])]); res.setdefault("neighbours_alone", {})[d] = bpb(lp, d)
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open(f"data/measurements/served_k/probe_batch_{mode}.json", "w"), indent=1)
