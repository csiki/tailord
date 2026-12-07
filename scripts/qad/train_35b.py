"""35B drop-aware QAD (plan/FINETUNE.md Q1 + Q4): heal the GPTQ int4 Qwen3.6-35B-A3B (oops.qad.student_moe) towards
the bf16 parent's top-64 logits (scripts/qad/teacher_logits_35b.py), with the served union drop active
(--tau-u, groups of --tau-g positions, random group phase per micro-batch).

    CUDA_VISIBLE_DEVICES=<A6000 uuid> OOPS_GPU_SHARE=1 .venv/bin/python scripts/qad/train_35b.py --run d10 \
        --data t35M:poolM,t35:pool --tau-u 0.10 --tokens 20e6 --budget-min 600

One invocation = one chunk (time budget), resumable state in data/qad/runs/<run>/state.pt; exit 3 = more to do.
At the end: final.pt + an exported FastMoE qckpt data/qad/runs/<run>/qad_<run>/qweights.pt (same int4 codes).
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

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "data/qad"
HF = ROOT / "models/hf/Qwen3.6-35B-A3B"
SRC = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="t35M:poolM,t35:pool", help="teacher:pool pairs (rows with logits are used)")
    ap.add_argument("--val", default="t35M", help="teacher whose _val store scores data/qad/val.pt")
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--tau-u", type=float, default=0.10)
    ap.add_argument("--tau-g", type=int, default=4)
    ap.add_argument("--p-drop", type=float, default=1.0, help="fraction of micro-batches trained with the drop on")
    ap.add_argument("--tokens", type=float, default=20e6)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--lr-sb", type=float, default=1e-3)
    ap.add_argument("--lr-norm", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--min-lr", type=float, default=0.1)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=32)
    ap.add_argument("--budget-min", type=float, default=600)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--n-layers", type=int, default=0, help="debug: first n layers only")
    a = ap.parse_args()
    import numpy as np
    import torch

    from oops.qad.kd import kd_loss
    from oops.qad import student_moe as S

    rd = D / "runs" / a.run
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        print("run complete")
        return
    (rd / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    pools, stores, rows = {}, {}, []
    for pair in a.data.split(","):
        t, p = pair.split(":")
        pools[t] = torch.load(D / f"{p}.pt")["ids"]
        stores[t] = np.load(D / f"tl_{t}.npy", mmap_mode="r")
        done = json.loads((D / f"tl_{t}.json").read_text())["done"]
        rows += [(t, r) for r in range(done)]
    random.Random(5).shuffle(rows)
    val = torch.load(D / "val.pt")["ids"]
    vstore = np.load(D / f"tl_{a.val}_val.npy", mmap_mode="r")
    L = val.shape[1]
    total_steps = int(a.tokens // (a.bs * L))
    assert total_steps * a.bs <= len(rows), f"{len(rows)} rows with logits, need {total_steps * a.bs}"
    log = open(rd / "log.jsonl", "a")
    t_start = time.time()
    torch.manual_seed(0)
    state_p = rd / "state.pt"
    st = torch.load(state_p, weights_only=False) if state_p.exists() else None
    model, parts, groups = S.build_student(HF, a.src, n_layers=a.n_layers or None)
    if st:
        S.load_trainable(model, parts, st["trainable"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    model.train()
    pg = [dict(params=groups["sb"], lr=a.lr_sb, name="sb"), dict(params=groups["norm"], lr=a.lr_norm, name="norm")]
    opt = torch.optim.Adam(pg, betas=(0.9, 0.95), eps=1e-10)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    if st:
        opt.load_state_dict(st["opt"])
        for g, b in zip(opt.param_groups, pg):
            g["base_lr"] = b["lr"]
        del st["opt"]
    step = st["step"] if st else 0
    del st
    head = model.lm_head.weight
    n_train = sum(p.numel() for g in pg for p in g["params"])
    print(f"student ready in {time.time() - t_start:.0f}s: {n_train / 1e6:.1f}M trainable, "
          f"mem {torch.cuda.memory_allocated() / 1e9:.1f} GB; step {step}/{total_steps}, {len(rows)} rows", flush=True)

    def hidden(x):
        return model.model(input_ids=x, use_cache=False).last_hidden_state

    def val_kl():
        model.eval()
        out = {}
        with torch.no_grad():
            for name, tau in (("drop", a.tau_u), ("nodrop", 0.0)):
                S.set_drop(model, tau, a.tau_g, 0)
                tot, cnt = 0.0, 0
                for i in range(0, a.val_n, a.micro):
                    x = val[i:i + a.micro].long().cuda()
                    h = hidden(x)[:, :-1].reshape(-1, head.shape[1])
                    pk = torch.from_numpy(vstore[i:i + a.micro, :-1].astype(np.int64)).cuda().reshape(h.shape[0], -1)
                    tot += float(kd_loss(h, head, pk, grad=False))
                    cnt += h.shape[0]
                out[name] = tot / cnt
        model.train()
        return out

    if step == 0:
        v = val_kl()
        print("val KL at init", v, flush=True)
        log.write(json.dumps(dict(step=0, val=v, t=time.time())) + "\n")
        log.flush()

    def save_state():
        st_ = dict(trainable=S.trainable_state(model, parts), opt=opt.state_dict(), step=step)
        torch.save(st_, rd / "state.tmp")
        os.sync()
        os.replace(rd / "state.tmp", state_p)
        return st_["trainable"]

    budget = a.budget_min * 60 - (time.time() - t_start) - 300
    t0 = time.time()
    n_this = 0
    rng = random.Random(1000 + step)
    while step < total_steps and time.time() - t0 < budget and not (a.max_steps and n_this >= a.max_steps):
        ts = time.time()
        frac = step / max(total_steps, 1)
        lr_mult = min(1.0, (step + 1) / a.warmup) * (a.min_lr + (1 - a.min_lr) * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_mult
        opt.zero_grad(set_to_none=True)
        tot_kl, ntok = 0.0, 0
        for j in range(0, a.bs, a.micro):
            rr = rows[step * a.bs + j: step * a.bs + j + a.micro]
            x = torch.stack([pools[t][r] for t, r in rr]).long().cuda()
            pk = torch.from_numpy(np.stack([stores[t][r, :-1] for t, r in rr]).astype(np.int64)).cuda()
            on = rng.random() < a.p_drop
            S.set_drop(model, a.tau_u if on else 0.0, a.tau_g, rng.randrange(a.tau_g))
            h = hidden(x)[:, :-1].reshape(-1, head.shape[1])
            loss = kd_loss(h, head, pk.reshape(h.shape[0], -1))
            (loss / (a.bs * (L - 1))).backward()
            tot_kl += float(loss.detach())
            ntok += h.shape[0]
        gn = torch.nn.utils.clip_grad_norm_([p for g in pg for p in g["params"]], 1.0)
        opt.step()
        step += 1
        n_this += 1
        rec = dict(step=step, kl=tot_kl / ntok, lr=lr_mult, gn=float(gn), dt=time.time() - ts,
                   tok_s=ntok / (time.time() - ts), mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        if step % a.val_every == 0 or step == total_steps:
            rec["val"] = val_kl()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or "val" in rec or n_this <= 3:
            print(json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 and step < total_steps:
            save_state()
    trainable = save_state()
    if step >= total_steps:
        torch.save(dict(trainable=trainable, step=step), rd / "final.pt")
        if not a.n_layers:
            S.export_qckpt(model, parts, a.src, rd / f"qad_{a.run}" / "qweights.pt",
                           meta=dict(qad_run=a.run, qad_args={k: str(v) for k, v in vars(a).items()}, qad_steps=step))
        (rd / "DONE").write_text(json.dumps(dict(step=step, wall=time.time() - t_start)))
    print(f"chunk end: step {step}/{total_steps}, {n_this} steps in {time.time() - t0:.0f}s", flush=True)
    sys.exit(0 if (rd / "DONE").exists() else 3)


if __name__ == "__main__":
    main()
