"""LoRA KD heal of an architecture variant (models/hwopt/<name>, see oops/model/variant.py) from the offline
sparse teacher logits of the bf16 parent (data/qad: pool.pt + tl_t4b.npy, val.pt + tl_t4b_val.npy; oops.qad.kd).

    CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 .venv/bin/python scripts/hwopt/heal.py models/hwopt/4b_drop17 \
        --tokens 20e6 --budget-min 44
One invocation = one chunk (gpu_lock, resumable state in data/hwopt/heal/<name>/state.pt); re-run until DONE.
Result: <variant>/lora.pt, merged into the weights by both loaders (HF eval backend, fast runner).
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
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OOPS_GPU_SHARE", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "data/qad"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--teacher", default="t4b")
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--tokens", type=float, default=20e6)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-lr", type=float, default=0.1)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--budget-min", type=float, default=44)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--no-lock", action="store_true", help="quality-only run next to another job on the same GPU")
    a = ap.parse_args()

    import numpy as np
    import torch
    from oops.bench.gpu_lock import gpu_lock
    from oops.model import variant as V
    from oops.qad.kd import kd_loss

    var = V.load(a.variant)
    assert var, f"{a.variant} has no variant.json"
    name = Path(a.variant).name
    rd = ROOT / "data/hwopt/heal" / name
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        print("run complete")
        return
    (rd / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    P_ = torch.load(D / f"{a.pool}.pt")
    pool = P_["ids"]
    val = torch.load(D / "val.pt")["ids"]
    L = pool.shape[1]
    store = np.load(D / f"tl_{a.teacher}.npy", mmap_mode="r")
    vstore = np.load(D / f"tl_{a.teacher}_val.npy", mmap_mode="r")
    done = json.loads((D / f"tl_{a.teacher}.json").read_text())["done"]
    total_steps = int(a.tokens // (a.bs * L))
    assert a.offset + total_steps * a.bs <= min(len(pool), done), (len(pool), done, a.offset + total_steps * a.bs)
    log = open(rd / "log.jsonl", "a")
    print("waiting for GPU lock ...", flush=True)
    import contextlib
    with (contextlib.nullcontext() if a.no_lock else gpu_lock()):
        t_lock = time.time()
        torch.manual_seed(0)
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(var["base"], dtype=torch.bfloat16, device_map="cuda")
        sel = var.get("select") or {}
        if any(isinstance(v, dict) and "ffn" in v for v in sel.values()):
            # FFN prune replaces the mlp linears: apply the structural edit first, LoRA on the pruned modules
            # (looped copies then get their own LoRA; layer-only variants keep the tied-LoRA order below)
            V.apply_hf(model, var)
            loras = V.add_lora(model, a.rank, a.alpha)
        else:
            loras = V.add_lora(model, a.rank, a.alpha)
            V.apply_hf(model, var)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        model.train()
        model.config.use_cache = False
        state_p = rd / "state.pt"
        st = torch.load(state_p, weights_only=False) if state_p.exists() else None
        if st:
            V.load_lora_state(loras, st["lora"])
        params = [p for m in loras.values() for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        if st:
            opt.load_state_dict(st["opt"])
        step = st["step"] if st else 0
        head = model.lm_head.weight
        print(f"variant {name}: {len(loras)} LoRA linears, {sum(p.numel() for p in params) / 1e6:.1f}M trainable, "
              f"mem {torch.cuda.memory_allocated() / 1e9:.1f} GB; step {step}/{total_steps}", flush=True)

        def hidden(x):
            return model.model(input_ids=x, use_cache=False).last_hidden_state

        def val_kl(n=32):
            model.eval()
            tot, cnt = 0.0, 0
            with torch.no_grad():
                for i in range(0, n, a.micro):
                    x = val[i:i + a.micro].long().cuda()
                    h = hidden(x)[:, :-1].reshape(-1, head.shape[1])
                    pk = torch.from_numpy(vstore[i:i + a.micro, :-1].astype(np.int64)).cuda().reshape(h.shape[0], -1)
                    tot += float(kd_loss(h, head, pk, grad=False))
                    cnt += h.shape[0]
            model.train()
            return tot / cnt

        if step == 0:
            v = val_kl()
            print("val KL at init", v, flush=True)
            log.write(json.dumps(dict(step=0, val=v, t=time.time())) + "\n")
            log.flush()

        def save_state():
            torch.save(dict(lora=V.lora_state(loras), opt=opt.state_dict(), step=step), rd / "state.tmp")
            os.replace(rd / "state.tmp", state_p)

        budget = a.budget_min * 60 - (time.time() - t_lock) - 120
        t0 = time.time()
        n_this = 0
        while step < total_steps and time.time() - t0 < budget and not (a.max_steps and n_this >= a.max_steps):
            ts = time.time()
            frac = step / max(total_steps, 1)
            lr = a.lr * min(1.0, (step + 1) / a.warmup) * (a.min_lr + (1 - a.min_lr) * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            i0 = a.offset + step * a.bs
            opt.zero_grad(set_to_none=True)
            tot_kl, ntok = 0.0, 0
            for j in range(0, a.bs, a.micro):
                rr = list(range(i0 + j, i0 + j + a.micro))
                x = pool[rr].long().cuda()
                pk = torch.from_numpy(np.stack([store[r, :-1] for r in rr]).astype(np.int64)).cuda()
                h = hidden(x)[:, :-1].reshape(-1, head.shape[1])
                loss = kd_loss(h, head, pk.reshape(h.shape[0], -1))
                (loss / (a.bs * (L - 1))).backward()
                tot_kl += float(loss.detach())
                ntok += h.shape[0]
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            n_this += 1
            rec = dict(step=step, kl=tot_kl / ntok, lr=lr, gn=float(gn), dt=time.time() - ts, tok_s=ntok / (time.time() - ts),
                       mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            if step % a.val_every == 0 or step == total_steps:
                rec["val"] = val_kl()
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or "val" in rec:
                print(json.dumps(rec), flush=True)
            if step % a.ckpt_every == 0:
                save_state()
        save_state()
        if step >= total_steps:
            torch.save(V.lora_state(loras), Path(var["dir"]) / "lora.pt")
            (rd / "DONE").write_text(json.dumps(dict(step=step, tokens=step * a.bs * L, val=val_kl())))
            print("DONE; lora.pt written", flush=True)
        else:
            print(f"chunk end at step {step}/{total_steps}", flush=True)
    sys.exit(0 if (rd / "DONE").exists() else 3)


if __name__ == "__main__":
    main()
