"""Retrofit healing run (plan/QUALITY_V3.md §5): parent checkpoint + retrofit ops (oops/model/retrofit.py), full-parameter
continued training with knowledge distillation from the unmodified parent, on the fixed mixture (q3_data.py).

  loss    = KL(teacher || student) over the full vocabulary (chunked, logits recomputed in backward)
            + ce_w * next-token CE + aux_w * MoE load balance
  params  = fp32 master weights, bf16 autocast; retrofit-new parameters (loop gates, routers) at lr x new_lr_mult
  lr      = warm-up, constant, cosine decay over the last decay_frac of the tokens (constant LR keeps the short-run
            ranking predictive: Can Small Training Runs Reliably Guide ... (2512.24503))
  ckpts   = retrofit.save() at --ckpts tokens (+ step 0 = zero-shot), val CE / KL per domain at every ckpt and every
            --val-every tokens -> runs/<name>/log.jsonl; resumable (state.pt every --state-every tokens)
  multi-GPU: torchrun --nproc_per_node N (DDP; --zero1 shards the optimizer state)

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/hwopt/q3_train.py --run 08b_drop25 --parent models/hf/Qwen3.5-0.8B-Base \
        --ops '[{"op":"depth_drop","frac":0.25}]' --tokens 200e6
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/hwopt/q3/data"
RUNS = ROOT / "data/hwopt/q3/runs"
DOMAINS = ("prose", "math", "code", "chat")


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--ops", default="[]", help="JSON list of retrofit ops")
    ap.add_argument("--tokens", type=float, default=200e6)
    ap.add_argument("--ckpts", default="12.5e6,25e6,50e6,100e6,200e6")
    ap.add_argument("--batch-tokens", type=float, default=262144, help="tokens per optimizer step (all ranks)")
    ap.add_argument("--micro", type=int, default=4, help="sequences per micro-batch per rank")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--new-lr-mult", type=float, default=50.0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--decay-frac", type=float, default=0.1)
    ap.add_argument("--ce-w", type=float, default=0.1)
    ap.add_argument("--aux-w", type=float, default=0.01)
    ap.add_argument("--kd-chunk", type=int, default=1024)
    ap.add_argument("--val-every", type=float, default=6.25e6)
    ap.add_argument("--val-seqs", type=int, default=16, help="per domain")
    ap.add_argument("--state-every", type=float, default=25e6)
    ap.add_argument("--data-offset", type=int, default=0, help="sequence offset into train.bin")
    ap.add_argument("--data-seed", type=int, default=0, help="0 = the shared fixed order; >0 = a permuted order (replicas)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (resumable) after this wall time")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--zero1", action="store_true")
    ap.add_argument("--no-gc", action="store_true", help="no activation checkpointing (faster; needs memory)")
    ap.add_argument("--data-dir", default=None, help="training data dir (default data/hwopt/q3/data; long runs: data_long)")
    ap.add_argument("--teacher-cache", default="auto", choices=("auto", "off"),
                    help="auto: use q3_teacher_cache.py targets for cached rows (live teacher for the rest + validation)")
    ap.add_argument("--stop-tokens", type=float, default=0, help="pause (resumable) once this many tokens are done")
    ap.add_argument("--ref-conv", action="store_true", help="HF reference GDN conv instead of fla Triton (oops/model/fastpath.py)")
    ap.add_argument("--no-teacher", action="store_true", help="CE only (dense control without KD is NOT the default)")
    ap.add_argument("--keep-ckpts", default="all", help="all | last")
    return ap.parse_args()


def main():
    a = args()
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM

    from oops.model import retrofit as RF
    from oops.model import fastpath

    fast_conv = False if a.ref_conv else fastpath.patch_qwen35_conv()

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda")
    main_rank = rank == 0
    rd = RUNS / a.run
    if main_rank:
        rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        print("run complete")
        return
    log = open(rd / "log.jsonl", "a") if main_rank else None

    def emit(**kw):
        if main_rank:
            kw["t"] = time.time()
            log.write(json.dumps(kw) + "\n")
            log.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}), flush=True)

    DATA_ = Path(a.data_dir) if a.data_dir else DATA
    meta = json.loads((DATA_ / "meta.json").read_text())
    S = meta["seq"]
    train = np.memmap(DATA_ / "train.bin", dtype=np.uint32, mode="r").reshape(-1, S)
    order = np.random.default_rng(a.data_seed).permutation(len(train)) if a.data_seed else None
    vals = {d: np.fromfile(DATA_ / f"val_{d}.bin", dtype=np.uint32).reshape(-1, S)[: a.val_seqs] for d in DOMAINS}
    parent = str(ROOT / a.parent) if not Path(a.parent).is_absolute() else a.parent
    torch.manual_seed(0)

    # ---------------------------------------------------------------- models
    teacher = None
    if not a.no_teacher:
        teacher = AutoModelForCausalLM.from_pretrained(parent, dtype=torch.bfloat16, device_map={"": dev})
        teacher.eval().requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(parent, dtype=torch.bfloat16, device_map={"": dev})
    spec_p = rd / "retrofit.json"
    if spec_p.exists():
        spec = json.loads(spec_p.read_text())
        RF.apply(student, spec)
    else:
        spec = dict(parent=a.parent, ops=json.loads(a.ops))
        calib = torch.from_numpy(vals["prose"][:8, :1024].astype(np.int64)).to(dev)
        RF.apply(student, spec, calib)
        if main_rank:
            spec_p.write_text(json.dumps(spec))
    student.float()
    student.config.use_cache = False
    if not a.no_gc:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    params, new_params = [], []
    seen = set()
    for n, p in student.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        p.requires_grad_(True)
        (new_params if (n.endswith(".gate") or ".router." in n) else params).append(p)
    n_par = sum(p.numel() for p in params + new_params)
    tm = RF._tm(student)

    def heads(model):
        return model.lm_head

    model = student
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(student, device_ids=[dev.index], find_unused_parameters=False)
    groups = [dict(params=params, lr=a.lr), dict(params=new_params, lr=a.lr * a.new_lr_mult)]
    if a.zero1 and ddp:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(params + new_params, optimizer_class=torch.optim.AdamW, lr=a.lr, betas=(0.9, 0.95),
                                      weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    tcache = None
    if teacher is not None and a.teacher_cache == "auto":
        sys.path.insert(0, str(ROOT / "scripts/hwopt"))
        from q3_teacher_cache import Cache
        tcache = Cache(parent)
        tcache = tcache if tcache.ok else None
    from_cache_k = 16
    if tcache is not None:
        from q3_teacher_cache import K as from_cache_k
    tcache_k = from_cache_k
    n_cached = n_live = 0

    # ---------------------------------------------------------------- losses
    def hidden(m, ids):
        base = m.module if hasattr(m, "module") else m
        return RF._tm(base)(input_ids=ids, use_cache=False).last_hidden_state

    def chunk_loss(hs, ht, y, head_s, head_t):
        ls = head_s(hs).float()                                    # vocab-trim hook expands to the full vocabulary
        out = a.ce_w * F.cross_entropy(ls, y, reduction="sum")
        if ht is not None:
            lt = head_t(ht).float()
            out = out + F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="sum")
        return out

    def chunk_loss_cached(hs, y, tid, tlp, head_s):
        # unbiased sparse KD (q3_teacher_cache.py): K exact top-k terms + M tail samples weighted p_tail / M
        lq = F.log_softmax(head_s(hs).float(), -1)
        out = a.ce_w * F.nll_loss(lq, y, reduction="sum")
        lp = tlp.float()
        kk = tcache_k
        p_top = lp[:, :kk].exp()
        w = torch.cat([p_top, ((1 - p_top.sum(-1, keepdim=True)).clamp_min(0) / (lp.shape[1] - kk)).expand(-1, lp.shape[1] - kk)], -1)
        return out + (w * (lp - lq.gather(-1, tid))).sum()

    def loss_fn(ids, grad=True, cached=None):
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = hidden(model, x).reshape(-1, student.config.hidden_size if hasattr(student.config, "hidden_size") else tm.config.hidden_size)
            ht = None
            if cached is not None:
                yy = y.reshape(-1)
                tid, tlp = (t.reshape(yy.numel(), -1) for t in cached)
                tot = hs.new_zeros((), dtype=torch.float32)
                for c in range(0, hs.shape[0], a.kd_chunk):
                    sl = slice(c, c + a.kd_chunk)
                    args_ = (hs[sl], yy[sl], tid[sl], tlp[sl], heads(student))
                    tot = tot + (checkpoint(chunk_loss_cached, *args_, use_reentrant=False) if grad else chunk_loss_cached(*args_))
                aux = RF.aux_loss(student)
                return tot, (aux if torch.is_tensor(aux) else hs.new_zeros(())), yy.numel()
            if teacher is not None:
                with torch.no_grad():
                    ht = hidden(teacher, x).reshape(-1, teacher.config.hidden_size)
            yy = y.reshape(-1)
            tot = hs.new_zeros((), dtype=torch.float32)
            for c in range(0, hs.shape[0], a.kd_chunk):
                sl = slice(c, c + a.kd_chunk)
                args_ = (hs[sl], ht[sl] if ht is not None else None, yy[sl], heads(student), heads(teacher) if teacher is not None else None)
                tot = tot + (checkpoint(chunk_loss, *args_, use_reentrant=False) if grad else chunk_loss(*args_))
            aux = RF.aux_loss(student)
        return tot, (aux if torch.is_tensor(aux) else hs.new_zeros(())), yy.numel()

    @torch.no_grad()
    def validate():
        model.eval()
        out = {}
        for d, v in vals.items():
            kl = ce = n = 0.0
            for i in range(0, len(v), a.micro):
                ids = torch.from_numpy(v[i:i + a.micro, : a.seq + 1].astype(np.int64)).to(dev)
                x, y = ids[:, :-1], ids[:, 1:]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = hidden(model, x).reshape(-1, tm.config.hidden_size)
                    ht = hidden(teacher, x).reshape(-1, teacher.config.hidden_size) if teacher is not None else None
                yy = y.reshape(-1)
                for c in range(0, hs.shape[0], a.kd_chunk):
                    ls = student.lm_head(hs[c:c + a.kd_chunk]).float()
                    ce += float(F.cross_entropy(ls, yy[c:c + a.kd_chunk], reduction="sum"))
                    if ht is not None:
                        lt = teacher.lm_head(ht[c:c + a.kd_chunk]).float()
                        kl += float(F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="sum"))
                n += yy.numel()
            out[d] = dict(ce=ce / n, kl=kl / n)
        model.train()
        return out

    # ---------------------------------------------------------------- state
    step, tokens = 0, 0
    st_p = rd / "state.pt"
    if st_p.exists():
        st = torch.load(st_p, map_location="cpu", weights_only=False)     # CPU: a GPU copy would pin ~state size of VRAM
        student.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])                                   # optimizer casts / moves state to the params
        step, tokens = st["step"], st["tokens"]
        del st
        torch.cuda.empty_cache()
        emit(event="resume", step=step, tokens=tokens)
    per_step = int(a.batch_tokens)
    micro_tok = a.micro * a.seq
    accum = max(1, per_step // (micro_tok * world))
    total_steps = math.ceil(a.tokens / (accum * micro_tok * world))     # >= requested tokens: the last checkpoint is always reached
    ckpts = sorted(float(x) for x in a.ckpts.split(",") if x)
    done_ck = set()
    if (rd / "log.jsonl").exists():
        for l in open(rd / "log.jsonl"):
            r = json.loads(l)
            if r.get("event") == "ckpt":
                for c in ckpts:
                    if r["tokens"] >= c:
                        done_ck.add(c)

    def opt_state_compact():
        # AdamW moments in bf16 (halves state.pt: 0.8B 12.8 -> 6.4 GB); load_state_dict casts back to fp32
        sd = opt.state_dict()
        sd["state"] = {k: {n: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() and v.dim() > 0 else v)
                           for n, v in st.items()} for k, st in sd["state"].items()}
        return sd

    def save_ckpt(tag):
        if not main_rank:
            return
        cd = rd / f"ckpt_{tag}"
        RF.save(student, spec, cd)
        emit(event="ckpt", tokens=tokens, dir=str(cd), val=validate())

    if step == 0 and main_rank:
        emit(event="start", fast_conv=fast_conv, teacher_cache=bool(tcache), params_M=n_par / 1e6, layers=len(tm.layers), accum=accum, total_steps=total_steps, world=world,
             spec=spec, args=vars(a))
        emit(event="val", tokens=0, val=validate())
        save_ckpt("0")
    model.train()
    t_run = time.time()
    seq_per_step = accum * a.micro * world
    nxt_val = (tokens // a.val_every + 1) * a.val_every
    nxt_state = (tokens // a.state_every + 1) * a.state_every
    while step < total_steps:
        if a.max_minutes and time.time() - t_run > a.max_minutes * 60:
            break
        if a.max_steps and step >= a.max_steps:
            break
        if a.stop_tokens and tokens >= a.stop_tokens:
            break
        ts = time.time()
        frac = step / total_steps
        dec0 = 1 - a.decay_frac
        sched = min(1.0, (step + 1) / a.warmup) * (1.0 if frac < dec0 else 0.5 * (1 + math.cos(math.pi * (frac - dec0) / a.decay_frac)))
        for g, base in zip(opt.param_groups, (a.lr, a.lr * a.new_lr_mult)):
            g["lr"] = base * sched
        opt.zero_grad(set_to_none=True)
        tot_l = tot_aux = 0.0
        ntok = 0
        for j in range(accum):
            i0 = a.data_offset + step * seq_per_step + (j * world + rank) * a.micro
            rows = order[i0:i0 + a.micro] if order is not None else np.arange(i0, i0 + a.micro)
            ids = torch.from_numpy(np.asarray(train[rows, : a.seq + 1]).astype(np.int64)).to(dev)
            cached = None
            if tcache is not None and tcache.has(rows):
                tid, tlp = tcache.get(rows, a.seq)
                cached = (torch.from_numpy(tid).to(dev, non_blocking=True), torch.from_numpy(tlp).to(dev, non_blocking=True))
                n_cached += 1
            else:
                n_live += 1
            sync = contextlib.nullcontext() if (not ddp or j == accum - 1) else model.no_sync()
            with sync:
                l, aux, n = loss_fn(ids, cached=cached)
                ((l / n + a.aux_w * aux) / accum).backward()
            tot_l += float(l.detach()) / n
            tot_aux += float(aux)
            ntok += n
        gn = torch.nn.utils.clip_grad_norm_(params + new_params, 1.0)
        opt.step()
        step += 1
        tokens += ntok * world
        dt = time.time() - ts
        rec = dict(step=step, tokens=tokens, loss=tot_l / accum, aux=tot_aux / accum, gn=float(gn), lr=a.lr * sched,
                   tok_s=ntok * world / dt, mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        if step % 5 == 0 or step == 1:
            emit(**rec, cached_frac=n_cached / max(1, n_cached + n_live))
        if tokens >= nxt_val:
            emit(event="val", tokens=tokens, val=validate())
            nxt_val += a.val_every
        for c in ckpts:
            if tokens >= c and c not in done_ck:
                done_ck.add(c)
                save_ckpt(f"{c / 1e6:g}M")
        if tokens >= nxt_state and main_rank:
            torch.save(dict(model=student.state_dict(), opt=opt_state_compact(), step=step, tokens=tokens), rd / "state.tmp")
            os.replace(rd / "state.tmp", st_p)
            nxt_state += a.state_every
    if main_rank:
        if step >= total_steps:
            (rd / "DONE").write_text(json.dumps(dict(step=step, tokens=tokens, minutes=(time.time() - t_run) / 60)))
            if st_p.exists():
                st_p.unlink()
        else:
            torch.save(dict(model=student.state_dict(), opt=opt_state_compact(), step=step, tokens=tokens), rd / "state.tmp")
            os.replace(rd / "state.tmp", st_p)
            emit(event="pause", step=step, tokens=tokens)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
