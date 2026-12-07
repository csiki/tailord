#!/usr/bin/env python
"""Q5 (plan/FINETUNE.md) MTP self-distillation, step 2: train the 35B MTP head on the served model's own outputs.

Emulates the engine's MTP-k draft chain (oops/model/fast.py program_spec) with teacher forcing:
  step 1, origin p:  in = fc([norm_e(E[x_{p+1}]) ; norm_h(h_p)])        h_p = main hidden (normed), KV at position p
  step i >= 2:       in = fc([norm_e(E[x_{p+i}]) ; norm_h(cn(r_{i-1}))])  r = MTP block residual output, cn = the
                     chain norm (engine: w_mtp_norm, initialised from the main final norm), query/KV position p+i-1
  attention of step i at origin p: step-1 keys of positions <= p, plus the chain's own keys of steps 2..i
  logits = lm_head(norm_out(r_i)) predict x_{p+i+1}; target = served main-model distribution at position p+i
Loss: soft cross-entropy to the main model's top-64 probabilities (= KL up to a constant), per chain step.
Trainable: fc, norms, attention (q/k/v/o, q/k norms), router (+ shared-expert gate row), shared expert, chain norm.
Frozen: routed experts (served int4 values), embed, lm_head (served head).
Metrics (held-out shard): per step a_T1 = sum_top64 min(p, q) (exact spec-sampling acceptance, lower bound) on T=1
samples; a_T0 = [argmax q == argmax p] on greedy samples; tok/cycle(k3) = 1 + a1 + a1 a2 + a1 a2 a3.

    .venv/bin/python scripts/mtp_sd/train.py --data data/mtp_sd/v1 --eval-only            # baseline metrics
    .venv/bin/python scripts/mtp_sd/train.py --data data/mtp_sd/v1 --out data/mtp_sd/run1 --epochs 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

BF = torch.bfloat16
TRAIN_KEYS = ["norm_emb", "norm_hidden", "fc", "norm_out", "norm1", "norm2", "q_proj", "k_proj", "v_proj", "o_proj",
              "q_norm", "k_norm", "router", "sh_gate", "sh_up", "sh_down", "chain_norm"]
QUANT_KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "sh_gate", "sh_up", "sh_down"]  # served quantized (mtp.in/out/moe)


def rms(x, w, eps, off=1.0):
    h = x.float()
    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * (off + w.float())


class MTP(torch.nn.Module):
    def __init__(self, init: dict, dev="cuda"):
        super().__init__()
        hp = init["hp"]
        self.hp = hp
        self.eps, self.H, self.KV, self.D = hp["eps"], hp["n_h"], hp["n_kv"], hp["d_h"]
        self.R, self.E, self.k = hp["rotary_dim"], hp["E"], hp["k"]
        E = self.E
        p = {k: init[k] for k in ["norm_emb", "norm_hidden", "fc", "norm_out", "norm1", "norm2", "q_proj", "k_proj",
                                  "v_proj", "o_proj", "q_norm", "k_norm", "router"]}
        p["sh_gate"], p["sh_up"], p["sh_down"] = init["gate"][E], init["up"][E], init["down"][E]
        p["chain_norm"] = init["final_norm"]
        self.P = torch.nn.ParameterDict({k: torch.nn.Parameter(v.float().to(dev)) for k, v in p.items()})
        self.eg = init["gate"][:E].to(dev, BF)  # frozen routed experts
        self.eu = init["up"][:E].to(dev, BF)
        self.ed = init["down"][:E].to(dev, BF)
        self.embed = init["embed"].to(dev)                # fp16
        self.lm = init["lm_head"].to(dev, BF)
        self.inv = init["inv_freq"].to(dev)

    def W(self, k):
        return self.P[k].to(BF)

    def rope(self, x, pos):  # x [n, h, D], pos [n]
        f = pos.float()[:, None] * self.inv[None]
        emb = torch.cat([f, f], -1)
        c, s = emb.cos()[:, None], emb.sin()[:, None]
        xr, xp = x[..., :self.R].float(), x[..., self.R:]
        x1, x2 = xr.chunk(2, -1)
        rot = torch.cat([-x2, x1], -1)
        return torch.cat([(xr * c + rot * s).to(x.dtype), xp], -1)

    def qkv(self, x, pos):
        n, D = x.shape[0], self.D
        qg = (x @ self.W("q_proj").T).view(n, self.H, 2 * D)
        q, g = qg[..., :D], qg[..., D:]
        k = (x @ self.W("k_proj").T).view(n, self.KV, D)
        v = (x @ self.W("v_proj").T).view(n, self.KV, D)
        q = rms(q, self.P["q_norm"], self.eps).to(BF)
        k = rms(k, self.P["k_norm"], self.eps).to(BF)
        return self.rope(q, pos), self.rope(k, pos), v, g.reshape(n, self.H * D)

    def attn(self, q, g, K1, V1, extra):
        """q [n, H, D] (origin p); keys K1/V1 [n, KV, D] positions 0..n-1 (mask j <= p); extra: list of (k, v)
        [n, KV, D] chain keys of the same origin."""
        n, H, D = q.shape
        G = H // self.KV
        qh = q.view(n, self.KV, G, D).permute(1, 2, 0, 3)                     # [KV, G, n, D]
        k1 = K1.permute(1, 0, 2)[:, None]                                       # [KV, 1, n, D]
        v1 = V1.permute(1, 0, 2)[:, None]
        s = (qh @ k1.transpose(-1, -2)).float() * D ** -0.5                     # [KV, G, n, n]
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, float("-inf"))
        ex = [(qh.float() * kk.permute(1, 0, 2)[:, None].float()).sum(-1, keepdim=True) * D ** -0.5
              for kk, _ in extra]                                               # [KV, G, n, 1]
        pr = torch.softmax(torch.cat([s] + ex, -1), -1)
        o = pr[..., :n].to(BF) @ v1
        for j, (_, vv) in enumerate(extra):
            o = o + pr[..., n + j:n + j + 1].to(BF) * vv.permute(1, 0, 2)[:, None]
        o = o.permute(2, 0, 1, 3).reshape(n, H * D)
        return (o * torch.sigmoid(g)) @ self.W("o_proj").T

    def moe(self, x):
        n = x.shape[0]
        R = self.W("router")
        lg = x @ R[:self.E].T
        pr = torch.softmax(lg.float(), -1)
        top, idx = pr.topk(self.k, -1)
        top = (top / top.sum(-1, keepdim=True)).to(BF)
        out = torch.zeros(n, x.shape[1], dtype=torch.float32, device=x.device)
        flat = idx.flatten()
        order = flat.argsort()
        cnt = torch.bincount(flat, minlength=self.E).tolist()
        tok = order // self.k
        gw = top.flatten()[order]
        o = 0
        for e, c in enumerate(cnt):
            if c == 0:
                continue
            t = tok[o:o + c]
            h = x[t]
            a = F.silu(h @ self.eg[e].T) * (h @ self.eu[e].T)
            out = out.index_add(0, t, ((a @ self.ed[e].T) * gw[o:o + c, None]).float())
            o += c
        sa = F.silu(x @ self.W("sh_gate").T) * (x @ self.W("sh_up").T)
        sh = (sa @ self.W("sh_down").T).float() * torch.sigmoid((x @ R[self.E:].T).float())
        return (out + sh).to(BF)

    def inp(self, tok, hid):
        e = rms(self.embed[tok], self.P["norm_emb"], self.eps)
        h = rms(hid, self.P["norm_hidden"], self.eps)
        return (torch.cat([e, h], -1).to(BF) @ self.W("fc").T)

    def forward(self, ids, hid, steps: int):
        """ids [n] tokens, hid [n, d] main hidden. Returns per step i (1..steps) the normed output [n, d] (origin p,
        valid for p + i <= n - 1) for the lm_head."""
        n = ids.shape[0]
        dev = ids.device
        pos = torch.arange(n, device=dev)
        outs, extra = [], []
        hidden = hid
        K1 = V1 = None
        for i in range(1, steps + 1):
            tok = ids[(pos + i).clamp(max=n - 1)]
            x = self.inp(tok, hidden)
            xn = rms(x, self.P["norm1"], self.eps).to(BF)
            q, k, v, g = self.qkv(xn, pos + i - 1)
            if i == 1:
                K1, V1 = k, v
                a = self.attn(q, g, K1, V1, [])
            else:
                extra = extra + [(k, v)]
                a = self.attn(q, g, K1, V1, extra)
            r = x + a
            r = r + self.moe(rms(r, self.P["norm2"], self.eps).to(BF))
            outs.append(rms(r, self.P["norm_out"], self.eps).to(BF))
            hidden = rms(r, self.P["chain_norm"], self.eps).to(BF)
        return outs


def _chunk_loss(lm, y, tv, ti, lse):
    """soft CE over full vocab + metrics for a chunk. y [c, d] bf16, tv/ti [c, K], lse [c]."""
    lg = (y @ lm.T).float()
    lq = torch.log_softmax(lg, -1)
    p = torch.exp(tv.float() - lse[:, None])                 # teacher top-K probs
    lqk = lq.gather(1, ti.long())
    loss = -(p * lqk).sum(-1)
    with torch.no_grad():
        a1 = torch.minimum(p, lqk.exp()).sum(-1)
        a0 = (lg.argmax(-1) == ti[:, 0].long()).float()
    return loss, a1, a0


def seq_loss(model, s, steps, dev, train=True, wgen=1.0, maxlen=2048):
    n = min(len(s["ids"]), maxlen)
    ids = s["ids"][:n].to(dev).long()
    hid = s["hid"][:n].to(dev, BF)
    tv, ti, lse = s["tv"][:n].to(dev), s["ti"][:n].to(dev), s["lse"][:n].to(dev)
    outs = model(ids, hid, steps)
    tot, cnt = 0.0, 0
    met = []
    w = torch.ones(n, device=dev)
    w[s["gen0"]:] = wgen
    for i, y in enumerate(outs, 1):
        m = n - i  # origins 0..n-1-i
        if m <= 0:
            met.append(None)
            continue
        ls, a1s, a0s = [], [], []
        for c0 in range(0, m, 512):
            c1 = min(m, c0 + 512)
            tgt = slice(c0 + i, c1 + i)
            if train:
                l, a1, a0 = checkpoint(_chunk_loss, model.lm, y[c0:c1], tv[tgt], ti[tgt], lse[tgt], use_reentrant=False)
            else:
                l, a1, a0 = _chunk_loss(model.lm, y[c0:c1], tv[tgt], ti[tgt], lse[tgt])
            ls.append(l), a1s.append(a1), a0s.append(a0)
        l, a1, a0 = torch.cat(ls), torch.cat(a1s), torch.cat(a0s)
        ww = w[:m]
        tot = tot + (l * ww).sum()
        cnt += float(ww.sum())
        g0 = s["gen0"]
        met.append(dict(loss=float(l.mean()), a1_gen=a1[g0:].detach().cpu(), a0_gen=a0[g0:].detach().cpu(),
                        a1_all=a1.detach().cpu(), a0_all=a0.detach().cpu()))
    return tot / max(cnt, 1), met


def load_shards(d: Path):
    fs = sorted(d.glob("shard_*.pt"))
    return fs


@torch.no_grad()
def evaluate(model, val, steps, dev):
    model.eval()
    acc = {t: [[] for _ in range(steps)] for t in ("T1", "T0")}
    accall = {t: [[] for _ in range(steps)] for t in ("T1", "T0")}
    losses = []
    for s in val:
        _, met = seq_loss(model, s, steps, dev, train=False)
        t = "T1" if s["temp"] > 0 else "T0"
        for i, m in enumerate(met):
            if m is None:
                continue
            key = "a1_gen" if t == "T1" else "a0_gen"
            acc[t][i].append(m[key])
            accall["T1"][i].append(m["a1_all"])
            accall["T0"][i].append(m["a0_all"])
            losses.append(m["loss"])
    r = {"loss": sum(losses) / len(losses)}
    for t in ("T1", "T0"):
        a = [float(torch.cat(x).mean()) if x else float("nan") for x in acc[t]]
        aa = [float(torch.cat(x).mean()) for x in accall[t]]
        r[f"{t}_gen"] = a
        r[f"{t}_all"] = aa
        r[f"{t}_tpc_k3"] = 1 + a[0] + a[0] * a[1] + a[0] * a[1] * a[2] if steps >= 3 else None
    model.train()
    return r


@torch.no_grad()
def apply_quant(model, fmt: str):
    """Replace the served-quantized trained weights with their RTN fmt (g128) dequantized values (in place)."""
    from oops.kernels.quant import dequantize, quantize
    for k in QUANT_KEYS:
        w = model.P[k].data
        model.P[k].data.copy_(dequantize(quantize(w.float().half().float(), fmt, group=128)).float().view_as(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/mtp_sd/v1")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=3, help="chain steps trained (k)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--wgen", type=float, default=2.0, help="loss weight of generated positions vs prompt positions")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-quant", default="", help="also eval with QUANT_KEYS RTN-quantized: int8 / int4")
    ap.add_argument("--init", type=Path, default=None, help="trained state (out/mtp_trained.pt) to start/eval from")
    ap.add_argument("--lock", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    init = torch.load(a.data / "mtp_init.pt", weights_only=False)
    model = MTP(init, dev)
    del init
    if a.init:
        sd = torch.load(a.init, weights_only=False)
        for k, v in sd["P"].items():
            model.P[k].data.copy_(v.to(dev))
    fs = load_shards(a.data)
    val = []
    for f in fs[::-1]:  # held-out: the last shard(s)
        val += torch.load(f, weights_only=False)
        if len(val) >= a.n_val:
            break
    nval_sh = len([1 for f in fs[::-1]][: max(1, math.ceil(a.n_val / 64))])
    val = val[:a.n_val]
    tr_files = fs[:len(fs) - nval_sh]
    print(f"{len(tr_files)} train shards, {len(val)} val samples "
          f"({sum(1 for s in val if s['temp'] > 0)} T=1)", flush=True)
    log = []
    r0 = evaluate(model, val, a.steps, dev)
    print("init", json.dumps(r0), flush=True)
    log.append(dict(step=0, **r0))
    if a.eval_quant:
        P0 = {k: v.detach().clone() for k, v in model.P.items()}
        for fmt in a.eval_quant.split(","):
            apply_quant(model, fmt)
            print(f"init+{fmt}", json.dumps(evaluate(model, val, a.steps, dev)), flush=True)
            for k, v in P0.items():
                model.P[k].data.copy_(v)
    if a.eval_only:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    train = []
    for f in tr_files:
        train += torch.load(f, weights_only=False)
    print(f"train samples {len(train)}, tokens {sum(len(s['ids']) for s in train)}", flush=True)
    opt = torch.optim.AdamW(model.P.values(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    total = int(a.epochs * len(train) / a.accum)
    warm = max(10, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = random.Random(0)
    step, t0, it = 0, time.time(), 0
    best = r0["T1_tpc_k3"] + r0["T0_tpc_k3"]
    order = []
    while step < total:
        if not order:
            order = list(range(len(train)))
            rng.shuffle(order)
        s = train[order.pop()]
        loss, _ = seq_loss(model, s, a.steps, dev, train=True, wgen=a.wgen)
        (loss / a.accum).backward()
        it += 1
        if it % a.accum:
            continue
        torch.nn.utils.clip_grad_norm_(model.P.values(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            print(f"step {step}/{total} loss {float(loss):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if step % a.eval_every == 0 or step == total:
            r = evaluate(model, val, a.steps, dev)
            print(f"eval step {step}", json.dumps(r), flush=True)
            log.append(dict(step=step, **r))
            score = r["T1_tpc_k3"] + r["T0_tpc_k3"]
            sd = {"P": {k: v.detach().cpu() for k, v in model.P.items()}, "args": vars(a) | {"data": str(a.data),
                  "out": str(a.out), "init": str(a.init)}, "eval": r, "step": step}
            torch.save(sd, a.out / "mtp_last.pt")
            if score > best:
                best = score
                torch.save(sd, a.out / "mtp_trained.pt")
            (a.out / "log.json").write_text(json.dumps(log, indent=1))
    if a.eval_quant and (a.out / "mtp_trained.pt").exists():
        sd = torch.load(a.out / "mtp_trained.pt", weights_only=False)
        for k, v in sd["P"].items():
            model.P[k].data.copy_(v.to(dev))
        for fmt in a.eval_quant.split(","):
            P0 = {k: v.detach().clone() for k, v in model.P.items()}
            apply_quant(model, fmt)
            r = evaluate(model, val, a.steps, dev)
            print(f"best+{fmt}", json.dumps(r), flush=True)
            log.append(dict(step=f"best+{fmt}", **r))
            for k, v in P0.items():
                model.P[k].data.copy_(v)
        (a.out / "log.json").write_text(json.dumps(log, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
