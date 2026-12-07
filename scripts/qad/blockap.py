"""Block-AP (EfficientQAT-style) QAT of the int4 codes in the SAME kernel packing (g128 asymmetric, w = q*s + b).

Per decoder block i (sequentially), with inputs h_q from the already-quantized blocks 0..i-1 and the target y = the
bf16 block i applied to the bf16 path's input h_fp (self-distillation at block level):
    latent W (fp32, init = dequant(GPTQ) exactly, so round() reproduces the GPTQ codes at step 0),
    s = s0 (1 + u), b = b0 + s0 v  (fp16-rounded, straight-through),
    q = clamp(round_ste((W - b) / s), 0, 15),  w = q s + b,   loss = MSE(block_q(h_q), y)
Trained: W, u, v (norms frozen here; they are trained end-to-end afterwards by scripts/qad/train.py).
Output: codes / fp16 (s, b) per fast-path key -> qckpt (oops.model.qckpt.from_codes), byte-compatible with FastModel.

Resumable and time-bounded (gpu_lock, <= --budget-min per invocation): finished blocks are saved to
data/qad/blockap/<run>/block_<i>.pt; a resumed chunk rebuilds the h_q / h_fp caches by replaying blocks 0..i-1.
Exit 3 = more blocks to do, 0 = done (qckpt written).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/qad/blockap.py --run bap1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "data/qad"
HF = ROOT / "models/hf/Qwen3.5-4B-Base"
SRC = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8/qweights.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--pool", default="poolM")
    ap.add_argument("--skip-src", default="7", help="pool source ids excluded (7 = Dolly instructions)")
    ap.add_argument("--nseq", type=int, default=512)
    ap.add_argument("--nval", type=int, default=32)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr-w", type=float, default=2e-5)
    ap.add_argument("--lr-sb", type=float, default=1e-4)
    ap.add_argument("--budget-min", type=float, default=44)
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from oops.bench.gpu_lock import gpu_lock
    from oops.kernels.quant import QWeight, unpack_q
    from oops.model.qckpt import from_codes, from_dict, save_qckpt
    from oops.qad.student import _get, _hf_rows, _set

    rd = D / "blockap" / a.run
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    P = torch.load(D / f"{a.pool}.pt")
    skip = {int(x) for x in a.skip_src.split(",") if x}
    rows = [i for i in range(len(P["ids"])) if int(P["src"][i]) not in skip]
    g = torch.Generator().manual_seed(11)
    pick = [rows[j] for j in torch.randperm(len(rows), generator=g)[: a.nseq + a.nval].tolist()]
    X = P["ids"][pick].long()
    log = open(rd / "log.jsonl", "a")

    def ste_round(x):
        return x + (x.round() - x).detach()

    def ste_half(t):
        return t + (t.half().float() - t).detach()

    class QATLinear(nn.Module):
        def __init__(self, q, s0, b0, G=128):
            super().__init__()
            self.N, self.K, self.G = q.shape[0], q.shape[1], G
            self.register_buffer("s0", s0.float().contiguous())
            self.register_buffer("b0", b0.float().contiguous())
            self.u = nn.Parameter(torch.zeros_like(self.s0))
            self.v = nn.Parameter(torch.zeros_like(self.s0))
            w = q.float().view(self.N, -1, G) * self.s0[..., None] + self.b0[..., None]
            self.W = nn.Parameter(w.view(self.N, self.K).contiguous())

        def sbq(self):
            s = ste_half(self.s0 * (1 + self.u))[..., None]
            b = ste_half(self.b0 + self.s0 * self.v)[..., None]
            q = torch.clamp(ste_round((self.W.view(self.N, -1, self.G) - b) / s), 0, 15)
            return s, b, q

        def forward(self, x):
            s, b, q = self.sbq()
            return F.linear(x, (q * s + b).view(self.N, self.K).to(x.dtype))

        @torch.no_grad()
        def export(self):
            s, b, q = self.sbq()
            return q.view(self.N, self.K).to(torch.uint8), s[..., 0].half(), b[..., 0].half()

    t_start = time.time()
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        t_lock = time.time()
        import subprocess
        clk = subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=clocks.sm,clocks.max.sm,persistence_mode",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.bfloat16, device_map="cuda").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        lt = model.config.layer_types
        src = torch.load(a.src, map_location="cpu", weights_only=False)
        W = src["weights"]
        # capture the layer kwargs (rotary embeddings, masks) for a [mb, L] batch
        cap = {}

        class _Stop(Exception):
            pass

        i_att = lt.index("full_attention")

        def mk_hook(name, stop):
            def hook(mod, args, kwargs):
                cap[name] = {k: v for k, v in kwargs.items() if k in ("position_embeddings", "attention_mask", "position_ids")}
                if stop:
                    raise _Stop
            return hook

        hs = [model.model.layers[0].register_forward_pre_hook(mk_hook("gdn", False), with_kwargs=True),
              model.model.layers[i_att].register_forward_pre_hook(mk_hook("attn", True), with_kwargs=True)]
        try:
            with torch.no_grad():
                model.model(input_ids=X[: a.mb].cuda(), use_cache=False)
        except _Stop:
            pass
        for h_ in hs:
            h_.remove()
        print("layer kwargs:", {k: {kk: (type(vv).__name__ if not hasattr(vv, "shape") else tuple(vv.shape)) for kk, vv in v.items()}
                                for k, v in cap.items()}, flush=True)
        n_all, L, d = X.shape[0], X.shape[1], model.config.hidden_size
        pin = lambda: torch.empty(n_all, L, d, dtype=torch.bfloat16, pin_memory=True)  # noqa: E731
        h_fp, h_q, y = pin(), pin(), pin()
        with torch.no_grad():
            for i in range(0, n_all, a.mb):
                e = model.model.embed_tokens(X[i:i + a.mb].cuda())
                h_fp[i:i + a.mb].copy_(e.cpu())
                h_q[i:i + a.mb].copy_(e.cpu())

        def kwargs_for(i):
            return cap["attn"] if lt[i] == "full_attention" else cap["gdn"]

        def run_layer(layer, buf_in, buf_out, i):
            with torch.no_grad():
                for j in range(0, n_all, a.mb):
                    buf_out[j:j + a.mb].copy_(layer(buf_in[j:j + a.mb].cuda(non_blocking=True), **kwargs_for(i)).cpu())

        def build_q(i, layer_fp, export=None):
            lq = copy.deepcopy(layer_fp)
            kind = "gdn" if lt[i] == "linear_attention" else "attn"
            mods = {}
            for suf, names in _hf_rows(lq, kind):
                dct = W[f"layers.{i}.{suf}"]
                qw = QWeight(dct["fmt"], dct["N"], dct["K"], dct["data"].cuda(), sz=dct["sz"].cuda(), group=dct["group"], sym=dct["sym"])
                q = unpack_q(qw)
                r = 0
                for n in names:
                    nn_ = _get(lq, n).weight.shape[0]
                    if export is not None:  # replay a finished block from its exported codes / (s, b)
                        eq, es, eb = (t.cuda() for t in export[f"{suf}|{n}"])
                        m = QATLinear(eq, es, eb).cuda()
                    else:
                        m = QATLinear(q[r:r + nn_], qw.sz[r:r + nn_, :, 0], qw.sz[r:r + nn_, :, 1]).cuda()
                    _set(lq, n, m)
                    mods[(suf, n)] = m
                    r += nn_
            for p in lq.parameters():
                p.requires_grad_(False)
            for m in mods.values():
                for p in (m.W, m.u, m.v):
                    p.requires_grad_(True)
            return lq, mods

        done = sorted(int(p.stem.split("_")[1]) for p in rd.glob("block_*.pt"))
        nxt = (max(done) + 1) if done else 0
        for i in range(nxt):  # replay finished blocks to rebuild the caches
            layer = model.model.layers[i]
            lq, _ = build_q(i, layer, torch.load(rd / f"block_{i}.pt")["export"])
            lq.eval()
            run_layer(lq, h_q, y, i)
            h_q, y = y, h_q
            run_layer(layer, h_fp, y, i)
            h_fp, y = y, h_fp
            del lq
        print(f"ready in {time.time() - t_lock:.0f}s, resuming at block {nxt}; clock {clk}", flush=True)
        log.write(json.dumps(dict(event="chunk_start", block=nxt, clock_mode=clk, t=time.time())) + "\n")
        budget = a.budget_min * 60 - (time.time() - t_lock)
        tr = list(range(a.nseq))
        va = list(range(a.nseq, a.nseq + a.nval))
        for i in range(nxt, len(model.model.layers)):
            tb = time.time()
            layer = model.model.layers[i]
            run_layer(layer, h_fp, y, i)  # y = fp target of block i
            lq, mods = build_q(i, layer)
            lq.train()
            opt = torch.optim.Adam([dict(params=[m.W for m in mods.values()], lr=a.lr_w),
                                    dict(params=[p for m in mods.values() for p in (m.u, m.v)], lr=a.lr_sb)],
                                   betas=(0.9, 0.95))
            base = [gr["lr"] for gr in opt.param_groups]
            steps = a.epochs * (len(tr) // a.mb)

            def val():
                lq.eval()
                tot = 0.0
                with torch.no_grad():
                    for j in range(0, len(va), a.mb):
                        ids = va[j:j + a.mb]
                        o = lq(h_q[ids].cuda(), **kwargs_for(i)).float()
                        tot += float(F.mse_loss(o, y[ids].cuda().float())) * len(ids)
                lq.train()
                return tot / len(va)

            v0 = val()
            st = 0
            gperm = torch.Generator().manual_seed(100 + i)
            for ep in range(a.epochs):
                order = torch.randperm(len(tr), generator=gperm).tolist()
                for j in range(0, len(order) - a.mb + 1, a.mb):
                    ids = sorted(order[j:j + a.mb])
                    for gr, b0 in zip(opt.param_groups, base):
                        gr["lr"] = b0 * 0.5 * (1 + math.cos(math.pi * st / steps))
                    o = lq(h_q[ids].cuda(non_blocking=True), **kwargs_for(i)).float()
                    loss = F.mse_loss(o, y[ids].cuda(non_blocking=True).float())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    st += 1
            v1 = val()
            lq.eval()
            changed = 0
            out = {}
            for (suf, n), m in mods.items():
                q, s, b = m.export()
                out[(suf, n)] = (q.cpu(), s.cpu(), b.cpu())
            src_codes = {}
            for suf, names in _hf_rows(lq, "gdn" if lt[i] == "linear_attention" else "attn"):
                dct = W[f"layers.{i}.{suf}"]
                q0 = unpack_q(QWeight(dct["fmt"], dct["N"], dct["K"], dct["data"], sz=dct["sz"], group=dct["group"], sym=dct["sym"]))
                q1 = torch.cat([out[(suf, n)][0] for n in names])
                changed += int((q0 != q1).sum())
            torch.save(dict(export={f"{suf}|{n}": v for (suf, n), v in out.items()}), rd / f"block_{i}.tmp")
            os.replace(rd / f"block_{i}.tmp", rd / f"block_{i}.pt")
            h_fp, y = y, h_fp  # the fp target of block i is the fp-path input of block i+1
            run_layer(lq, h_q, y, i)  # next quantized-path input
            h_q, y = y, h_q
            rec = dict(block=i, val_mse_gptq=v0, val_mse=v1, rel=v1 / max(v0, 1e-12), codes_changed=changed, s=time.time() - tb)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            del lq, mods, opt
            torch.cuda.empty_cache()
            if time.time() - t_lock > budget - 2 * (time.time() - tb) and i + 1 < len(model.model.layers):
                print(f"budget: stop after block {i}", flush=True)
                sys.exit(3)
        # assemble the qckpt
        weights = {k: from_dict(v, "cpu") for k, v in W.items()}
        for i in range(len(model.model.layers)):
            ex = torch.load(rd / f"block_{i}.pt")["export"]
            kind = "gdn" if lt[i] == "linear_attention" else "attn"
            for suf, names in _hf_rows(None, kind):
                q = torch.cat([ex[f"{suf}|{n}"][0] for n in names])
                s = torch.cat([ex[f"{suf}|{n}"][1] for n in names])
                b = torch.cat([ex[f"{suf}|{n}"][2] for n in names])
                weights[f"layers.{i}.{suf}"] = from_codes(q, s, b)
        meta = dict(src.get("meta", {}), blockap=dict(run=a.run, args={k: str(v) for k, v in vars(a).items()}))
        meta.pop("log", None)
        out_p = rd / f"bap_{a.run}" / "qweights.pt"
        save_qckpt(out_p, weights, meta=meta)
        print(f"wrote {out_p}; wall {time.time() - t_start:.0f}s", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
