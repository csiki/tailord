"""Smoke test of every retrofit op (oops/model/retrofit.py) on Qwen3.5-0.8B: zero-shot CE vs parent, gradient flow,
save -> load_into round trip (identical logits), cached greedy generation. Quality-only GPU use (A6000 shared ok).

    CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 .venv/bin/python scripts/hwopt/q3_smoke_ops.py
"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from oops.model import retrofit as RF  # noqa: E402

PARENT = sys.argv[1] if len(sys.argv) > 1 else "models/hf/Qwen3.5-0.8B-Base"
CASES = [
    [dict(op="depth_drop", frac=0.25)],
    [dict(op="ffn_prune", keep=0.75)],
    [dict(op="dmodel_prune", keep=0.875)],
    [dict(op="gdn_heads", keep=0.5)],
    [dict(op="vocab_trim", V=98304)],
    [dict(op="loop", K=2, frac=1 / 3)],
    [dict(op="moe_fy", E=8, k=2)],
    [dict(op="depth_drop", frac=0.1), dict(op="dmodel_prune", keep=0.875), dict(op="gdn_heads", keep=0.5),
     dict(op="moe_fy", E=8, k=4), dict(op="loop", K=2, frac=0.5)],
]


def ce(model, ids):
    with torch.no_grad():
        lg = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1)).item()


def main():
    tok = AutoTokenizer.from_pretrained(PARENT)
    text = open(ROOT / "data/evals/datasets/ppl_fineweb_edu.jsonl").read().splitlines()
    ids = torch.tensor([tok(json.loads(l)["text"]).input_ids[:512] for l in text[:24] if len(tok(json.loads(l)["text"]).input_ids) >= 512][:8]).cuda()
    calib, test = ids[:4], ids[4:8]
    base = AutoModelForCausalLM.from_pretrained(PARENT, dtype=torch.bfloat16, device_map="cuda")
    base.eval()
    ce0 = ce(base, test)
    print(f"parent CE {ce0:.3f}  params {sum(p.numel() for p in base.parameters()) / 1e6:.0f}M", flush=True)
    prompt = tok("The capital of France is", return_tensors="pt").input_ids.cuda()
    res = []
    for ops in CASES:
        m = copy.deepcopy(base)
        spec = dict(parent=PARENT, ops=copy.deepcopy(ops))
        RF.apply(m, spec, calib)
        n = sum(p.numel() for p in {id(p): p for p in m.parameters()}.values())
        c = ce(m, test)
        # gradient flow
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
        out = m(input_ids=test[:1], use_cache=False).logits[:, :-1].float()
        loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), test[:1, 1:].reshape(-1)) + 0.01 * RF.aux_loss(m)
        loss.backward()
        gn = {k: float(p.grad.norm()) for k, p in m.named_parameters() if p.grad is not None and ("gate" in k.split(".")[-1] or "router" in k)}
        nograd = [k for k, p in m.named_parameters() if p.requires_grad and p.grad is None]
        m.zero_grad(set_to_none=True)
        m.eval()
        # round trip
        with tempfile.TemporaryDirectory() as td:
            RF.save(m, spec, Path(td))
            m2 = AutoModelForCausalLM.from_pretrained(PARENT, dtype=torch.bfloat16, device_map="cuda")
            RF.load_into(m2, Path(td))
            m2.eval()
            with torch.no_grad():
                d = (m(input_ids=test[:1]).logits.float() - m2(input_ids=test[:1]).logits.float()).abs().max().item()
            gen = m2.generate(prompt, max_new_tokens=8, do_sample=False)
            del m2
        name = "+".join(f"{o['op']}" for o in ops)
        r = dict(ops=name, params_M=n / 1e6, ce=c, dce=c - ce0, roundtrip_maxdiff=d, gen=tok.decode(gen[0, prompt.shape[1]:]),
                 gate_grads=len(gn), nograd=len(nograd), layers=len(RF._tm(m).layers))
        print(json.dumps(r), flush=True)
        res.append(r)
        del m
        torch.cuda.empty_cache()
    (ROOT / "data/hwopt/q3").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/hwopt/q3/smoke_ops.json").write_text(json.dumps(dict(parent=PARENT, ce0=ce0, cases=res), indent=1))


if __name__ == "__main__":
    main()
