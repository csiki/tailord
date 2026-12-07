#!/usr/bin/env python
"""11-10: why does the union drop (OOPS_MOE_TAU_U 0.10) improve lm_code bpb below the bf16 parent (0.306-0.312 vs 0.337
native)? Scores the 5 most-improved docs + 3 unchanged ones one at a time (batch 1) under several configs.
Output: data/measurements/served_k/probe_lmcode.json"""
import json, math, os, sys
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OOPS_PREFILL", "fast")
import torch
from oops.eval.tasks import BitsPerByte
from oops.eval.model import RollingRequest
from oops.model.eval_backend import OOpSModel
from oops.bench.gpu_wait import wait_gpu_free
D = "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
IDS = ["NeurodataWithoutBorders/api-python/examples/create_scripts/extensions/e-trajectorySeries2.py",
       "manimaul/MX-Cart/buildLin.py", "xlevus/python-diana/docs/source/conf.py",
       "AutorestCI/azure-sdk-for-python/azure-mgmt-network/azure/mgmt/network/v2016_12_01/operations/routes_operations.py",
       "austinbyers/esprima-ast-visitor/visitor_test.py"]
wait_gpu_free(20.0)
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = False
m = OOpSModel("models/hf/Qwen3.6-35B-A3B", precision="int4", moe_fmt="int4",
              qckpt=os.path.abspath(f"{D}/runs/gptq_int4/qweights_head8_mtpq.pt"), loglik_token_budget=8192, max_rows=8)
docs = dict(BitsPerByte(source="ppl_code", max_chars=600_000).docs())
nat = json.load(open(f"{D}/data/evals_v3t/parts/int4_now_lm_code.json"))["tasks"]["lm_code"]["items"]
cau = json.load(open(f"{D}/data/evals_v3t/parts/int4_tu0.10_causal_lm_code.json"))["tasks"]["lm_code"]["items"]
same = sorted((abs(cau[k][0] - nat[k][0]), k) for k in nat)[:3]
ids = IDS + [k for _, k in same]
CFG = [("native", {}), ("tau_u0.10", {"OOPS_MOE_TAU_U": "0.10"}), ("tau_u0.10_causal", {"OOPS_MOE_TAU_U": "0.10", "OOPS_MOE_TAU_CAUSAL": "1"}),
       ("tau_u0.10_G1", {"OOPS_MOE_TAU_U": "0.10", "OOPS_MOE_TAU_G": "1"}), ("tau0.10_per_token", {"OOPS_MOE_TAU": "0.10"}),
       ("tau_u0.01", {"OOPS_MOE_TAU_U": "0.01"}), ("tau_u1e-9", {"OOPS_MOE_TAU_U": "1e-9"})]
KEYS = ("OOPS_MOE_TAU_U", "OOPS_MOE_TAU", "OOPS_MOE_TAU_G", "OOPS_MOE_TAU_CAUSAL")
res = {}
for name, env in CFG:
    for k in KEYS: os.environ.pop(k, None)
    os.environ.update(env)
    for d in ids:
        t = docs[d]
        (lp, nt), = m.loglikelihood_rolling([RollingRequest(t)])
        res.setdefault(d, {})[name] = -lp / math.log(2) / len(t.encode())
    print(name, " ".join(f"{res[d][name]:.3f}" for d in ids), flush=True)
for d in ids: res[d]["suite_native"], res[d]["suite_causal"] = nat[d][0], cau[d][0]
json.dump(res, open("data/measurements/served_k/probe_lmcode.json", "w"), indent=1)
print("docs:", ids)
