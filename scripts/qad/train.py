"""QAD heal of the GPTQ int4 student (oops.qad.student) from offline sparse teacher logits (oops.qad.kd).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/qad/train.py --run r1 \
        --teacher t4b --tokens 16e6 --budget-min 44

One invocation = one chunk: takes oops.bench.gpu_lock, loads the student (+ state of the previous chunk), trains
until the time budget, saves state (trainable params, Adam, step) to data/qad/runs/<run>/state.pt and exits.
Re-run until data/qad/runs/<run>/DONE exists (scripts/qad/loop.sh sleeps 2 min between chunks).
--teacher a or a:b (e.g. t4b:t9b = per-step alternation by --mix fraction of b).
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--teacher", default="t4b")
    ap.add_argument("--src", type=Path, default=SRC, help="student qckpt (int4 codes frozen; int8 keys frozen)")
    ap.add_argument("--pool", default="pool", help="token pool data/qad/<pool>.pt (teacher store tl_<teacher>.npy matches it)")
    ap.add_argument("--mix", type=float, default=0.5, help="with --teacher a:b, fraction of steps from b")
    ap.add_argument("--tokens", type=float, default=16e6)
    ap.add_argument("--skip-src", default="", help="comma-separated pool source ids to exclude (poolM: 7 = Dolly)")
    ap.add_argument("--shuffle", action="store_true", help="seeded permutation of the (filtered) rows")
    ap.add_argument("--offset", type=int, default=0, help="first pool sequence used")
    ap.add_argument("--bs", type=int, default=8, help="sequences per optimizer step")
    ap.add_argument("--micro", type=int, default=2, help="sequences per forward")
    ap.add_argument("--lr-sb", type=float, default=1e-3, help="lr of u, v (relative scale / offset in quant steps)")
    ap.add_argument("--lr-norm", type=float, default=1e-4)
    ap.add_argument("--lr-small", type=float, default=2e-5)
    ap.add_argument("--train-small", action="store_true")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--min-lr", type=float, default=0.1)
    ap.add_argument("--init", type=Path, help="trainable state to start from (another run's final.pt)")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--budget-min", type=float, default=44)
    ap.add_argument("--ckpt-every", type=int, default=50, help="also save a resumable state every n steps")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop this chunk after n steps")
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    import numpy as np
    import torch

    from oops.bench.gpu_lock import gpu_lock
    from oops.qad.kd import kd_loss
    from oops.qad.student import build_student, export_qckpt, load_trainable, trainable_state

    rd = D / "runs" / a.run
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        print("run complete")
        return
    (rd / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    teachers = a.teacher.split(":")
    P_ = torch.load(D / f"{a.pool}.pt")
    pool = P_["ids"]
    skip = {int(x) for x in a.skip_src.split(",") if x}
    rows = [i for i in range(len(pool)) if not skip or int(P_["src"][i]) not in skip]
    if a.shuffle:
        rows = [rows[j] for j in torch.randperm(len(rows), generator=torch.Generator().manual_seed(5)).tolist()]
    val = torch.load(D / "val.pt")["ids"]
    L = pool.shape[1]
    stores = {t: np.load(D / f"tl_{t}.npy", mmap_mode="r") for t in teachers}
    vstores = {t: np.load(D / f"tl_{t}_val.npy", mmap_mode="r") for t in teachers}
    done = {t: json.loads((D / f"tl_{t}.json").read_text())["done"] for t in teachers}
    total_steps = int(a.tokens // (a.bs * L))
    assert a.offset + total_steps * a.bs <= len(rows), f"{len(rows)} rows, need {a.offset + total_steps * a.bs}"
    need = max(rows[a.offset:a.offset + total_steps * a.bs]) + 1
    for t in teachers:
        assert done[t] >= need and json.loads((D / f"tl_{t}.json").read_text()).get("start", 0) <= a.offset, f"teacher {t}: {done[t]} seqs of logits, need {need}"
    log = open(rd / "log.jsonl", "a")
    t_start = time.time()
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        t_lock = time.time()
        torch.manual_seed(0)
        state_p = rd / "state.pt"
        st = torch.load(state_p, weights_only=False) if state_p.exists() else None
        init = torch.load(a.init, weights_only=False)["trainable"] if (a.init and st is None) else None
        model, qlin, groups = build_student(HF, a.src, train_small=a.train_small, init=init)
        if st:
            load_trainable(model, qlin, st["trainable"])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        model.train()
        model.config.use_cache = False
        pg = [dict(params=groups["sb"], lr=a.lr_sb, name="sb"), dict(params=groups["norm"], lr=a.lr_norm, name="norm")]
        if groups["small"]:
            pg.append(dict(params=groups["small"], lr=a.lr_small, name="small"))
        opt = torch.optim.Adam(pg, betas=(0.9, 0.95), eps=1e-10)
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
        if st:
            opt.load_state_dict(st["opt"])
            for g, b in zip(opt.param_groups, pg):
                g["base_lr"] = b["lr"]
        step = st["step"] if st else 0
        head = model.lm_head.weight
        n_train = sum(p.numel() for g in pg for p in g["params"])
        print(f"student ready in {time.time() - t_lock:.0f}s: {n_train / 1e6:.1f}M trainable, "
              f"mem {torch.cuda.memory_allocated() / 1e9:.1f} GB; step {step}/{total_steps}", flush=True)

        def hidden(x):
            return model.model(input_ids=x, use_cache=False).last_hidden_state

        def val_kl(n=32):
            model.eval()
            out = {}
            with torch.no_grad():
                for t in teachers:
                    tot, cnt = 0.0, 0
                    for i in range(0, n, a.micro):
                        x = val[i:i + a.micro].long().cuda()
                        h = hidden(x)[:, :-1].reshape(-1, head.shape[1])
                        pk = torch.from_numpy(vstores[t][i:i + a.micro, :-1].astype(np.int64)).cuda().reshape(h.shape[0], -1)
                        tot += float(kd_loss(h, head, pk, grad=False))
                        cnt += h.shape[0]
                    out[t] = tot / cnt
            model.train()
            return out

        if step == 0:
            v = val_kl()
            print("val KL at init", v, flush=True)
            log.write(json.dumps(dict(step=0, val=v, t=time.time())) + "\n")
            log.flush()
        def save_state():
            st_ = dict(trainable=trainable_state(model, qlin), opt=opt.state_dict(), step=step)
            torch.save(st_, rd / "state.tmp")
            os.sync()
            os.replace(rd / "state.tmp", state_p)
            return st_

        import subprocess
        clk = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "1"), "--query-gpu=clocks.sm,clocks.max.sm,clocks.applications.graphics,persistence_mode",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        log.write(json.dumps(dict(event="chunk_start", step=step, clock_mode=clk, t=time.time())) + "\n")
        budget = a.budget_min * 60 - (time.time() - t_lock) - 120  # leave time for the state save
        t0 = time.time()
        n_this = 0
        rng = np.random.default_rng(1234)
        mix_draw = rng.random(total_steps + 1)
        while step < total_steps and time.time() - t0 < budget and not (a.max_steps and n_this >= a.max_steps):
            ts = time.time()
            frac = step / max(total_steps, 1)
            lr_mult = min(1.0, (step + 1) / a.warmup) * (a.min_lr + (1 - a.min_lr) * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_mult
            t = teachers[0] if len(teachers) == 1 else (teachers[1] if mix_draw[step] < a.mix else teachers[0])
            i0 = a.offset + step * a.bs
            opt.zero_grad(set_to_none=True)
            tot_kl, ntok = 0.0, 0
            for j in range(0, a.bs, a.micro):
                rr = rows[i0 + j:i0 + j + a.micro]
                x = pool[rr].long().cuda()
                pk = torch.from_numpy(np.stack([stores[t][r, :-1] for r in rr]).astype(np.int64)).cuda()
                h = hidden(x)[:, :-1].reshape(-1, head.shape[1])
                loss = kd_loss(h, head, pk.reshape(h.shape[0], -1))
                (loss / (a.bs * (L - 1))).backward()
                tot_kl += float(loss.detach())
                ntok += h.shape[0]
            gn = torch.nn.utils.clip_grad_norm_([p for g in pg for p in g["params"]], 1.0)
            opt.step()
            step += 1
            n_this += 1
            rec = dict(step=step, teacher=t, kl=tot_kl / ntok, lr=lr_mult, gn=float(gn), dt=time.time() - ts,
                       tok_s=ntok / (time.time() - ts), mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            if step % a.val_every == 0 or step == total_steps:
                rec["val"] = val_kl()
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or "val" in rec or n_this <= 3:
                print(json.dumps(rec), flush=True)
            if step % a.ckpt_every == 0 and step < total_steps:
                save_state()
        state = save_state()
        if step >= total_steps:
            torch.save(dict(trainable=state["trainable"], step=step), rd / "final.pt")
            export_qckpt(model, qlin, a.src, rd / f"qad_{a.run}" / "qweights.pt",
                         meta=dict(qad_run=a.run, qad_args={k: str(v) for k, v in vars(a).items()}, qad_steps=step))
            (rd / "DONE").write_text(json.dumps(dict(step=step, wall=time.time() - t_start)))
        print(f"chunk end: step {step}/{total_steps}, {n_this} steps in {time.time() - t0:.0f}s, "
              f"lock held {time.time() - t_lock:.0f}s", flush=True)
    sys.exit(0 if (rd / "DONE").exists() else 3)


if __name__ == "__main__":
    main()
