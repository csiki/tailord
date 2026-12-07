#!/usr/bin/env python
"""11-10: batch-size dependence of likelihood scoring (routes_operations.py: 0.107 bpb at B=1, 0.217 at B=3 copies).
Per-token logprob diff B=1 vs B=2 (two identical rows) and the per-layer hidden-state divergence (forward hooks)."""
import math, os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OOPS_PREFILL", "fast")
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
t = dict(BitsPerByte(source="ppl_code", max_chars=600_000).docs())[A]
ids = [m.doc_start] + m.tok(t)["input_ids"]
x = torch.tensor(ids[:-1], device="cuda")[None]
ref = m.ref
print("ref type", type(ref).__name__, [n for n in dir(ref) if "layer" in n.lower()][:10], flush=True)
acts = {}
def run(B):
    st = ref.new_state(B, x.shape[1], mtp=False)
    with torch.inference_mode():
        h = ref(x.expand(B, -1).contiguous(), st, logits="none").hidden
        tt = torch.tensor(ids[1:], device="cuda")
        lp = []
        for c in range(0, h.shape[1], 256):
            lg = R.call("lm_head", h[0, c:c + 256], ref.lm_head)
            lp.append(lg.log_softmax(-1).gather(-1, tt[c:c + 256, None])[:, 0])
        lp = torch.cat(lp)
    return h[0].float(), lp
OUT = {}
def hook(name):
    def f(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(o) and o.dim() == 3:
            OUT[name] = o[0].float().cpu()
    return f
for li, blk in enumerate(ref.layers):
    for nm in ("mixer", "ffn"):
        mod = getattr(blk, nm, None)
        if mod is not None:
            mod.register_forward_hook(hook(f"L{li:02d}.{nm}.{type(mod).__name__}"))
h1, lp1 = run(1)
A1 = dict(OUT); OUT.clear()
h2, lp2 = run(2)
A2 = dict(OUT)
print("per-module rel diff (row 0, B=1 vs B=2): max over positions, median, first pos > 1e-2")
for k in sorted(A1):
    r = (A1[k] - A2[k]).norm(dim=-1) / A1[k].norm(dim=-1).clamp(min=1e-6)
    fp = int((r > 1e-2).nonzero()[0]) if (r > 1e-2).any() else -1
    print(f"{k:28s} max {r.max():.2e} med {r.median():.2e} first {fp}")
d = (lp1 - lp2)
print("sum lp B1 %.1f B2 %.1f  (bits/byte B1 %.4f B2 %.4f)" % (lp1.sum(), lp2.sum(), -lp1.sum().item()/math.log(2)/len(t.encode()), -lp2.sum().item()/math.log(2)/len(t.encode())))
rel = ((h1 - h2).norm(dim=-1) / h1.norm(dim=-1))
first = int((rel > 1e-2).nonzero()[0]) if (rel > 1e-2).any() else -1
print("final hidden rel diff: max %.3e median %.3e first pos >1e-2: %d of %d" % (rel.max(), rel.median(), first, len(rel)))
big = d.abs().topk(10)
for v, i in zip(big.values.tolist(), big.indices.tolist()):
    print("pos %5d lpB1 %.3f lpB2 %.3f tok %r" % (i, lp1[i], lp2[i], m.tok.decode([ids[i + 1]])))
# per-position cumulative diff in windows of 256
for a in range(0, len(d), 256):
    print("win %5d: B1 %.1f B2 %.1f" % (a, -lp1[a:a+256].sum(), -lp2[a:a+256].sum()))
