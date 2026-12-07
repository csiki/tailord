"""MTP draft head for a retrofit checkpoint (plan/QUALITY_V3.md §5): body frozen, the Qwen3.5 MTP module (fc over
[norm(embed(x_{i+1})); norm(h_i)] -> one full-attention decoder layer -> norm -> shared lm_head, predicting x_{i+2})
trained by self-distillation to the body's own next-token distribution at i+1 (= what drafts must agree with).
Initialised from the parent's mtp.* weights when shapes match (no d_model prune), else from a body attention layer.

Acceptance proxy p1 = top-1 agreement of the MTP head with the body's argmax at i+1 on held-out text (greedy first
draft), per domain; `--calib` evaluates the untouched parent with its shipped head (bench_spec measured p1 ~ 0.92
greedy over 24 contexts) to map proxy -> measured acceptance.

    .venv/bin/python scripts/hwopt/q3_mtp.py --ckpt data/hwopt/q3/runs/<run>/ckpt_200M --tokens 20e6
    .venv/bin/python scripts/hwopt/q3_mtp.py --calib models/hf/Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/hwopt/q3/data"
DOMAINS = ("prose", "math", "code", "chat")


def load_mtp_weights(parent):
    from safetensors import safe_open
    out = {}
    for f in glob.glob(str(Path(parent) / "*.safetensors")):
        with safe_open(f, "pt") as g:
            for k in g.keys():
                if k.startswith("mtp."):
                    out[k[4:]] = g.get_tensor(k)
    return out


def _dense_mlp(gate_w, up_w, down_w, act):
    import torch.nn as nn

    class _MLP(nn.Module):                      # same attribute names / forward as the HF Qwen3.5 dense MLP
        def __init__(self):
            super().__init__()
            mk = lambda w: nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)  # noqa: E731
            self.gate_proj, self.up_proj, self.down_proj = mk(gate_w), mk(up_w), mk(down_w)
            self.act_fn = act

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    return _MLP()


def _slice_dmodel(w, spec, d_parent):
    """Parent MTP weights -> the retrofit's d_model: index every dim of size d_parent with the kept channels (as
    retrofit.op_dmodel_prune does to the body); fc [d, 2d]: rows + both column halves."""
    import torch
    ops = [o for o in (spec or {}).get("ops", []) if o["op"] == "dmodel_prune" and "chosen" in o]
    if not ops:
        return None
    idx = torch.as_tensor(ops[0]["chosen"])
    out = {}
    for k, v in w.items():
        if k == "fc.weight":
            out[k] = v[idx][:, torch.cat([idx, idx + d_parent])]
            continue
        for dim in range(v.dim()):
            if v.shape[dim] == d_parent:
                v = v.index_select(dim, idx)
        out[k] = v
    return out


def build(model, parent, spec=None):
    import torch
    import torch.nn as nn
    from oops.model import retrofit as RF
    tm = RF._tm(model)
    d = tm.config.hidden_size
    attn_layers = [l for l in tm.layers if getattr(l, "layer_type", getattr(l, "block_type", "")) == "full_attention"]
    src = attn_layers[-1]
    src = src.layer if hasattr(src, "layer") and not hasattr(src, "self_attn") else src
    block = copy.deepcopy(src)
    for p in block.parameters():
        p.data = p.data.clone()
    Norm = type(tm.norm)
    mk = lambda: copy.deepcopy(tm.norm)    # noqa: E731  (same RMSNorm class / eps / offset convention)
    head = nn.Module()
    head.norm_emb, head.norm_hidden, head.norm = mk(), mk(), mk()
    head.fc = nn.Linear(2 * d, d, bias=False, device=tm.norm.weight.device, dtype=tm.norm.weight.dtype)
    head.block = block
    w = load_mtp_weights(ROOT / parent if not Path(parent).is_absolute() else parent)
    init = "body_layer"
    if w and w["fc.weight"].shape != head.fc.weight.shape:
        ws = _slice_dmodel(w, spec, w["fc.weight"].shape[0])
        if ws is not None and ws["fc.weight"].shape == head.fc.weight.shape:
            w = ws
    if w and w["fc.weight"].shape == head.fc.weight.shape:
        with torch.no_grad():
            head.fc.weight.copy_(w["fc.weight"])
            head.norm_emb.weight.copy_(w["pre_fc_norm_embedding.weight"])
            head.norm_hidden.weight.copy_(w["pre_fc_norm_hidden.weight"])
            head.norm.weight.copy_(w["norm.weight"])
            sd = {k[len("layers.0."):]: v for k, v in w.items() if k.startswith("layers.0.")}
            # the MTP head keeps the PARENT's dense MLP whatever the body retrofit did to that layer (ffn prune, MoE-fy):
            # identical head architecture across runs -> comparable acceptance
            g = sd.get("mlp.gate_proj.weight")
            cur = getattr(head.block.mlp, "gate_proj", None)
            if g is not None and (cur is None or cur.weight.shape != g.shape or hasattr(head.block.mlp, "router")):
                import torch.nn.functional as F
                dev, dt = tm.norm.weight.device, tm.norm.weight.dtype
                head.block.mlp = _dense_mlp(g.to(dev, dt), sd["mlp.up_proj.weight"].to(dev, dt),
                                            sd["mlp.down_proj.weight"].to(dev, dt), getattr(cur and head.block.mlp, "act_fn", F.silu))
            miss = head.block.load_state_dict(sd, strict=False)
        init = f"parent_mtp (missing {len(miss.missing_keys)})"
    else:
        with torch.no_grad():
            eye = torch.zeros_like(head.fc.weight)
            eye[:, d:] = torch.eye(d, device=eye.device, dtype=eye.dtype)   # start as "use the hidden state"
            head.fc.weight.copy_(eye)
    assert Norm is type(head.norm)
    return head, init


def mtp_forward(model, head, h, next_ids):
    from oops.model import retrofit as RF
    tm = RF._tm(model)
    e = tm.embed_tokens(next_ids)
    import torch
    x = head.fc(torch.cat([head.norm_emb(e), head.norm_hidden(h)], -1))
    pos = torch.arange(x.shape[1], device=x.device)[None].expand(x.shape[0], -1)
    pe = tm.rotary_emb(x, pos)
    y = head.block(x, position_embeddings=pe, attention_mask=None, position_ids=pos)
    y = y[0] if isinstance(y, tuple) else y
    return head.norm(y)                                   # MTP hidden; logits = model.lm_head(.) per chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="retrofit checkpoint dir (variant.json + retrofit.json)")
    ap.add_argument("--calib", help="plain parent: evaluate its shipped MTP head only")
    ap.add_argument("--tokens", type=float, default=20e6)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--val-seqs", type=int, default=16)
    ap.add_argument("--data-offset", type=int, default=100000, help="sequences from the end of the healing data")
    a = ap.parse_args()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from oops.model import retrofit as RF
    dev = torch.device("cuda")
    if a.calib:
        parent = a.calib
        model = AutoModelForCausalLM.from_pretrained(ROOT / parent, dtype=torch.bfloat16, device_map={"": dev})
        out_dir = ROOT / "data/hwopt/q3/mtp_calib"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / (Path(parent).name + ".json")
    else:
        spec = json.loads((Path(a.ckpt) / "retrofit.json").read_text())
        parent = spec["parent"]
        model = AutoModelForCausalLM.from_pretrained(ROOT / parent, dtype=torch.bfloat16, device_map={"": dev})
        RF.load_into(model, Path(a.ckpt))
        out = Path(a.ckpt) / "mtp.json"
    model.eval().requires_grad_(False)
    head, init = build(model, parent, spec=None if a.calib else spec)
    head.to(dev)
    S = json.loads((DATA / "meta.json").read_text())["seq"]
    train = np.memmap(DATA / "train.bin", dtype=np.uint32, mode="r").reshape(-1, S)
    vals = {d: np.fromfile(DATA / f"val_{d}.bin", dtype=np.uint32).reshape(-1, S)[: a.val_seqs] for d in DOMAINS}

    def body(ids):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = RF._tm(model)(input_ids=ids, use_cache=False).last_hidden_state
        return h

    CH = 256

    def chunked(fn, y, h1):
        """fn(logits_mtp_chunk, logits_body_chunk) summed over position chunks (logits never all in memory)."""
        from torch.utils.checkpoint import checkpoint
        tot = 0.0
        for c in range(0, y.shape[1], CH):
            def f(yc, hc):
                return fn(model.lm_head(yc).float(), model.lm_head(hc).float())
            yc, hc = y[:, c:c + CH], h1[:, c:c + CH]
            tot = tot + (checkpoint(f, yc, hc, use_reentrant=False) if yc.requires_grad else f(yc, hc))
        return tot

    @torch.no_grad()
    def accept():
        res = {}
        for dname, v in vals.items():
            hit = n = 0
            for i in range(0, len(v), a.micro):
                ids = torch.from_numpy(v[i:i + a.micro, : a.seq].astype(np.int64)).to(dev)
                h = body(ids)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = mtp_forward(model, head, h[:, :-1], ids[:, 1:])            # predicts x_{i+2} from h_i, x_{i+1}
                    hit += int(chunked(lambda d, t: (d.argmax(-1) == t.argmax(-1)).sum(), y, h[:, 1:]))  # body's choice at i+1
                n += y.shape[0] * y.shape[1]
            res[dname] = hit / n
        res["mean"] = float(np.mean([res[d] for d in DOMAINS]))
        return res

    rec = dict(init=init, p1_init=accept())
    print(json.dumps(rec), flush=True)
    if not a.calib:
        params = [p for p in head.parameters()]
        for p in params:
            p.requires_grad_(True)
        head.float()
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        steps = int(a.tokens // (a.micro * a.seq))
        t0 = time.time()
        for s in range(steps):
            i0 = a.data_offset + s * a.micro
            ids = torch.from_numpy(np.asarray(train[i0 % len(train):i0 % len(train) + a.micro, : a.seq]).astype(np.int64)).to(dev)
            h = body(ids)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = mtp_forward(model, head, h[:, :-1], ids[:, 1:])
                loss = chunked(lambda d, t: F.kl_div(F.log_softmax(d, -1), F.log_softmax(t, -1), log_target=True,
                                                     reduction="sum"), y, h[:, 1:]) / (y.shape[0] * y.shape[1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, (s + 1) / 20) * (0.1 + 0.9 * (1 - s / steps))
            opt.step()
            if s % 50 == 0:
                print(json.dumps(dict(step=s, steps=steps, kl=float(loss), tok_s=(s + 1) * a.micro * a.seq / (time.time() - t0))), flush=True)
        head.to(torch.bfloat16)
        rec.update(p1_trained=accept(), tokens=steps * a.micro * a.seq, minutes=(time.time() - t0) / 60)
        torch.save(head.state_dict(), Path(a.ckpt) / "mtp_head.pt")
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
