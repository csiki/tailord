#!/usr/bin/env python
"""End-to-end prefill A/B: reference prefill (dequantize-on-use, chunk 2048 = the eval child's setting) vs the opt-in
fast prefill (oops.model.prefill_fast) on one loaded model. Holds the GPU lock (waits for --free-gib).

    # 35B int4 build: TTFT at 4k / 32k (both modes) and 128k (fast only; --ref-max 131072 adds the old path)
    .venv/bin/python scripts/prefill/bench_prefill.py --what ttft --depths 4096,32768,131072 --ref-max 32768
    # correctness: per-layer error, teacher-forced logits + PPL on a FineWeb sample, greedy continuations
    .venv/bin/python scripts/prefill/bench_prefill.py --what check --ppl-tokens 32768 --prompts 8
    # 4B int8 (FastModel, dense fp16 reference weights: fast = flash attention only)
    .venv/bin/python scripts/prefill/bench_prefill.py --model models/hf/Qwen3.5-4B-Base --qckpt '' --precision int8

Writes data/measurements/prefill_fast/<tag>.json. TTFT = prefill incl. the MTP prefill over the prompt (what
generate / generate_spec do) and the first token, wall time after a warm-up (kernel compile excluded; the first
call is reported separately).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
D35 = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
OUT = ROOT / "data/measurements/prefill_fast"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def clocks():
    try:
        return subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=clocks.sm,clocks.max.sm",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return str(e)


def new_state(fm):
    import torch
    from oops.model.state import GDNState, KVCache, ModelState
    layers = []
    for L in fm.layers:
        if L.kind == "attn":
            layers.append(KVCache(L.kc, L.vc))
        else:
            m = L.mixer
            layers.append(GDNState.alloc(1, m.conv_dim, m.K, m.n_v, m.d_k, m.d_v, torch.float16, fm.dev))
    return ModelState(layers, torch.zeros(1, dtype=torch.long, device=fm.dev), fm.max_len)


def forward_hidden(fm, ids, mode: str, chunk: int, hooks: dict | None = None):
    """Chunked forward of the reference model under the ref / fast op impls -> final-normed hidden [n, d] fp16.
    hooks: {layer index: list} collects each block's output rows (fp32, the first `hooks['_rows']` tokens)."""
    import torch
    from oops.model import fast_moe  # noqa: F401  (registers attn_prefill impl "memeff"; the 4B path does not import it)
    from oops.model import registry as R
    from oops.model.prefill_fast import fast_ops
    ids = torch.as_tensor(ids, device=fm.dev).view(1, -1)
    st = new_state(fm)
    ctx = fast_ops if mode == "fast" else (lambda: R.use(attn_prefill="memeff"))
    hs, handles = [], []
    if hooks is not None:
        nrow = hooks.pop("_rows", 1 << 30)
        for i, blk in enumerate(fm.ref.layers):
            hooks[i] = []

            def hk(mod, inp, out, i=i):
                have = sum(t.shape[0] for t in hooks[i])
                if have < nrow:
                    hooks[i].append(out[0, :nrow - have].cpu())
            handles.append(blk.register_forward_hook(hk))
    try:
        with torch.no_grad():
            for a in range(0, ids.shape[1], chunk):
                with ctx():
                    out = fm.ref(ids[:, a:a + chunk], st, logits="none")
                hs.append(out.hidden[0])
    finally:
        for h in handles:
            h.remove()
    return torch.cat(hs)


def nll_from_hidden(fm, hid, ids, block: int = 256, keep_logits_every: int = 0):
    """Per-position NLL of ids[1:] and argmax (fp32 logits via the reference lm_head, QTensor chunked);
    optionally log-softmax rows of every keep_logits_every-th position (for KL)."""
    import torch
    from oops.model import registry as R
    ids = torch.as_tensor(ids, device=hid.device)
    nll, am, kept = [], [], {}
    for a in range(0, hid.shape[0] - 1, block):
        b = min(hid.shape[0] - 1, a + block)
        lg = R.call("lm_head", hid[a:b], fm.ref.lm_head)
        lp = torch.log_softmax(lg, -1)
        nll.append(-lp.gather(-1, ids[a + 1:b + 1, None])[:, 0])
        am.append(lg.argmax(-1))
        if keep_logits_every:
            for j in range(a, b):
                if j % keep_logits_every == 0:
                    kept[j] = lp[j - a].cpu()
        del lg, lp
    return torch.cat(nll), torch.cat(am), kept


def timed_prefill(fm, ids, mode, mtp=True):
    import torch
    fm.prefill_mode = mode
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    x0 = fm.prefill(ids, mtp=mtp)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return x0, dt, (torch.cuda.max_memory_allocated() - m0) / 2**30


def do_ttft(fm, a, stream, res):
    import torch
    depths = [int(x) for x in a.depths.split(",")]
    mtp = fm.has_mtp
    # warm-up / compile on a short prompt (first-call compile time reported)
    for mode in ("fast", "ref"):
        t0 = time.perf_counter()
        timed_prefill(fm, stream[:1500], mode, mtp)
        res["warmup_s"][mode] = time.perf_counter() - t0
        timed_prefill(fm, stream[:a.chunk_warm], mode, mtp) if a.chunk_warm else None
    for depth in depths:
        ids = stream[:depth]
        for mode in ("fast", "ref"):
            if mode == "ref" and depth > a.ref_max:
                continue
            reps = 1 if depth >= 65536 or mode == "ref" and depth >= 32768 else 2
            ts, x0s, mem = [], [], 0
            for _ in range(reps):
                x0, dt, mem = timed_prefill(fm, ids, mode, mtp)
                ts.append(dt)
                x0s.append(x0)
            chunk = fm._fast_chunk() if mode == "fast" else fm.prefill_chunk
            row = dict(depth=depth, mode=mode, ttft_s=min(ts), times=ts, x0=x0s[0], tok1=int(fm.tok[1]),
                       peak_extra_gib=mem, chunk=chunk, tok_per_s=depth / min(ts))
            res["ttft"].append(row)
            log(json.dumps(row))
            torch.cuda.empty_cache()


def do_profile(fm, a, stream, res):
    """torch.profiler CUDA-time breakdown of one fast prefill at --profile-depth (kernel-name groups)."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    ids = stream[:a.profile_depth]
    fm.prefill_mode = "fast"
    fm.prefill(ids[:2048], mtp=True)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fm.prefill(ids, mtp=True)
        torch.cuda.synchronize()
    groups = {}
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if not t:
            continue
        n = e.key
        g = ("qgemm" if "qgemm" in n else "attn_prefill" if "attn_prefill" in n else
             "moe_combine" if "combine" in n else "gdn_fla" if ("chunk" in n or "fwd" in n or "gated_delta" in n
                                                                   or "kkt" in n or "solve" in n or "wy" in n) else
             "cublas_gemm" if ("gemm" in n.lower() or "cutlass" in n.lower() or "sm80" in n or "sm86" in n) else
             "conv" if "conv" in n.lower() else "sort_route" if ("sort" in n.lower() or "topk" in n.lower() or "scan" in n.lower()) else
             "elementwise/other")
        groups[g] = groups.get(g, 0) + t
        res["profile_top"].append((n[:100], t))
    tot = sum(groups.values())
    res["profile"] = {k: dict(ms=v / 1e3, share=v / tot) for k, v in sorted(groups.items(), key=lambda x: -x[1])}
    res["profile_top"] = sorted(res["profile_top"], key=lambda x: -x[1])[:40]
    log("profile", json.dumps(res["profile"]))


def do_check(fm, a, stream, res):
    import torch
    # 1. per-layer relative error (fast vs ref) on a 4k prompt, both chunked at 2048; noise floor: ref chunk 2048 vs
    #    ref chunk 1024 (same math, different chunk boundaries -> different FLA/attention accumulation)
    ids = stream[:a.layer_len]
    H = {}
    c1 = min(2048, a.layer_len // 2)
    for name, mode, ch in (("ref", "ref", c1), ("fast", "fast", c1), ("ref1024", "ref", c1 // 2)):
        hk = {"_rows": a.layer_len}
        forward_hidden(fm, ids, mode, ch, hooks=hk)
        H[name] = hk
    per = []
    for i in sorted(k for k in H["ref"] if isinstance(k, int)):
        r = torch.cat(H["ref"][i]).float()
        f = torch.cat(H["fast"][i]).float()
        r2 = torch.cat(H["ref1024"][i]).float()
        per.append(dict(layer=i, rel_fast=float((f - r).norm() / r.norm()), rel_ref_chunk=float((r2 - r).norm() / r.norm())))
    res["per_layer"] = per
    log("per-layer rel err fast vs ref: max", max(p["rel_fast"] for p in per), "| ref chunk noise max",
        max(p["rel_ref_chunk"] for p in per))
    del H
    # 2. teacher-forced: PPL / argmax agreement / KL on a --ppl-tokens FineWeb sample, chunk 2048 (ref) vs fast chunk
    n = a.ppl_tokens
    ids = stream[a.ppl_offset:a.ppl_offset + n]
    out = {}
    for mode in ("ref", "fast"):
        ch = 2048 if mode == "ref" else (fm._fast_chunk() or 2048)
        t0 = time.perf_counter()
        hid = forward_hidden(fm, ids, mode, ch)
        nll, am, kept = nll_from_hidden(fm, hid, ids, keep_logits_every=a.kl_every)
        out[mode] = (nll, am, kept)
        log(mode, "ppl", float(nll.mean().exp()), "time", time.perf_counter() - t0)
        del hid
    (nr, ar, kr), (nf, af, kf) = out["ref"], out["fast"]
    d = (nf - nr)
    kl = torch.stack([(kr[j].exp() * (kr[j] - kf[j])).sum() for j in kr]) if kr else torch.zeros(1)
    # paired noise of the NLL difference (block bootstrap over 512-token blocks)
    blocks = d[: d.numel() // 512 * 512].view(-1, 512).mean(1)
    g = torch.Generator(device="cpu").manual_seed(0)
    bs = blocks.cpu()[torch.randint(0, blocks.numel(), (2000, blocks.numel()), generator=g)].mean(1)
    res["teacher_forced"] = dict(tokens=n, ppl_ref=float(nr.mean().exp()), ppl_fast=float(nf.mean().exp()),
                                 nll_ref=float(nr.mean()), nll_fast=float(nf.mean()), dnll=float(d.mean()),
                                 dnll_ci95=[float(bs.quantile(0.025)), float(bs.quantile(0.975))],
                                 dnll_abs_mean=float(d.abs().mean()), argmax_agree=float((ar == af).float().mean()),
                                 kl_mean=float(kl.mean()), kl_max=float(kl.max()), kl_positions=len(kr),
                                 fast_chunk=fm._fast_chunk() or 2048)
    log("teacher-forced", json.dumps(res["teacher_forced"]))
    del out
    # 3. greedy continuations after prefill (mtp=False plain greedy decode), first divergence + ref top-2 margin there
    rows = []
    for p in range(a.prompts):
        L = a.prompt_len if p < a.prompts - a.long_prompts else a.long_len
        off = a.ppl_offset + n + p * 4096
        ids = stream[off:off + L]
        toks = {}
        for mode in ("ref", "fast"):
            fm.prefill_mode = mode
            toks[mode] = fm.generate(ids, a.n_new, mtp=False)
        tr, tf = toks["ref"], toks["fast"]
        j = next((i for i, (x, y) in enumerate(zip(tr, tf)) if x != y), None)
        row = dict(prompt=p, len=L, equal=j is None, first_div=j)
        if j is not None:
            hid = forward_hidden(fm, list(ids) + tr[:j], "ref", 2048)
            from oops.model import registry as R
            lg = R.call("lm_head", hid[-1:], fm.ref.lm_head)[0]
            top = lg.topk(2)
            row.update(ref_margin=float(top.values[0] - top.values[1]), ref_tok=tr[j], fast_tok=tf[j],
                       fast_tok_logit_gap=float(lg[tr[j]] - lg[tf[j]]))
            del hid
        rows.append(row)
        log("greedy", json.dumps(row))
    fm.prefill_mode = "ref"
    res["greedy"] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/hf/Qwen3.6-35B-A3B"))
    ap.add_argument("--qckpt", default=str(D35 / "runs/gptq_int4/qweights_head8_mtpq.pt"))
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--moe-fmt", default="int4")
    ap.add_argument("--what", default="ttft", help="ttft,profile,check")
    ap.add_argument("--depths", default="4096,32768")
    ap.add_argument("--ref-max", type=int, default=32768, help="skip the reference path above this depth")
    ap.add_argument("--chunk-fast", type=int, default=0, help="fast prefill chunk (0 = auto)")
    ap.add_argument("--chunk-warm", type=int, default=0)
    ap.add_argument("--profile-depth", type=int, default=32768)
    ap.add_argument("--ppl-tokens", type=int, default=32768)
    ap.add_argument("--ppl-offset", type=int, default=0)
    ap.add_argument("--kl-every", type=int, default=64)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--long-prompts", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=4096)
    ap.add_argument("--long-len", type=int, default=32768)
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--layer-len", type=int, default=4096, help="prompt length of the per-layer error check")
    ap.add_argument("--max-len", type=int, default=0)
    ap.add_argument("--free-gib", type=float, default=22.0)
    ap.add_argument("--tag", default="e2e")
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    import torch
    from transformers import AutoTokenizer

    from bench_spec import stream_ids
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    whats = a.what.split(",")
    depths = [int(x) for x in a.depths.split(",")]
    need = max(depths + [a.ppl_offset + a.ppl_tokens + a.prompts * 4096 + a.long_len + 64])
    tok = AutoTokenizer.from_pretrained(a.model)
    stream = stream_ids(tok, need + 16)
    max_len = a.max_len or max(depths + ([a.ppl_tokens, a.long_len] if "check" in whats else [])) + a.n_new + 1024
    res = dict(args=vars(a), started=time.strftime("%F %T"), ttft=[], warmup_s={}, profile_top=[])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    moe = bool(cfg.get("text_config", cfg).get("num_experts"))
    log("waiting for GPU lock ...")
    with gpu_lock(), torch.no_grad():
        wait_gpu_free(a.free_gib)
        res["clocks"] = clocks()
        t0 = time.perf_counter()
        if moe:
            from oops.model.fast_moe import FastMoE
            fm = FastMoE.from_pretrained(a.model, precision=a.precision, moe_fmt=a.moe_fmt, qckpt=a.qckpt or None,
                                         max_len=max_len, prefill_chunk=2048,
                                         prefill_chunk_fast=a.chunk_fast or None)
        else:
            from oops.model.fast import FastModel
            fm = FastModel.from_pretrained(a.model, precision=a.precision, max_len=max_len, qckpt=a.qckpt or None)
            fm.prefill_chunk = 0
            fm.prefill_chunk_fast = None
            if not hasattr(fm, "_fast_chunk"):
                fm._fast_chunk = lambda: 0
        res["load_s"] = time.perf_counter() - t0
        res["weights_gib"] = torch.cuda.memory_allocated() / 2**30
        free, total = torch.cuda.mem_get_info()
        res["free_after_load_gib"] = free / 2**30
        log(f"loaded in {res['load_s']:.0f}s, allocated {res['weights_gib']:.2f} GiB, free {free / 2**30:.2f} GiB, "
            f"max_len {max_len}, clocks {res['clocks']}")
        try:
            if "ttft" in whats:
                do_ttft(fm, a, stream, res)
            if "profile" in whats:
                do_profile(fm, a, stream, res)
            if "check" in whats:
                do_check(fm, a, stream, res)
        finally:
            res["finished"] = time.strftime("%F %T")
            res["clocks_end"] = clocks()
            (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
            log("wrote", OUT / f"{a.tag}.json")


if __name__ == "__main__":
    main()
