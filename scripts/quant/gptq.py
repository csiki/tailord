"""GPTQ (act-order + static groups) into the kernel's int4 g128 asymmetric format, optional AWQ-style input scaling,
optional per-weight int8 (mixed precision). Writes an oops.model.qckpt checkpoint for FastModel(qckpt=...).

    .venv/bin/python scripts/quant/gptq.py --out models/oops/qwen35_4b_gptq/qweights.pt
    .venv/bin/python scripts/quant/gptq.py --int8 "layers.3.down,layers.*.out" --out ...

Sequential, block by block, on the fp16 reference model (oops.model.OopsModel): inputs of block i are the outputs of
the already-quantized blocks < i ("true sequential" also inside a block: in -> out -> gate/up -> down, each Hessian
taken with the previous groups already quantized). Hessians H = sum x x^T of each fused group's input, captured by a
registry impl of `linear`. Static groups: each 128-group's (scale, offset) is fixed from the original weights (with
a diag(H)-weighted clipping search) before the GPTQ sweep, so act-order does not change the storage format.
Holds oops.bench.gpu_lock for the whole run.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"


# ----------------------------------------------------------------------------- quantizer math
def group_params(W, dH, group=128, grid=20, max_shrink=0.3):
    """Asymmetric 4-bit per-group (scale, offset) fp16 [N, G] with a clipping search minimizing the
    diag(H)-weighted squared error of each group. Returns s, b (w ~= q*s + b), as fp32 tensors holding fp16 values."""
    import torch
    N, K = W.shape
    if N > 32768:  # bound the [N, K] temporaries (lm_head)
        parts = [group_params(W[r:r + 16384], dH, group, grid, max_shrink) for r in range(0, N, 16384)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    Wg = W.view(N, K // group, group)
    dg = dH.view(1, K // group, group)
    lo0, hi0 = Wg.amin(-1).clamp(max=0), Wg.amax(-1).clamp(min=0)
    best = torch.full(lo0.shape, float("inf"), device=W.device)
    bs, bb = None, None
    for i in range(grid + 1 if grid else 1):
        f = 1 - max_shrink * i / max(grid, 1)
        lo, hi = lo0 * f, hi0 * f
        s = ((hi - lo) / 15).clamp_min(1e-8).half().float()
        z = torch.round(-lo / s).clamp(0, 15)
        b = (-z * s).half().float()
        q = torch.round((Wg - b[..., None]) / s[..., None]).clamp(0, 15)
        err = ((q * s[..., None] + b[..., None] - Wg).pow(2) * dg).sum(-1)
        if bs is None:
            bs, bb, best = s.clone(), b.clone(), err
        else:
            m = err < best
            bs[m], bb[m], best[m] = s[m], b[m], err[m]
    return bs, bb


def gptq_int4(W, H, group=128, damp=0.01, act_order=True, blocksize=128, grid=20):
    """W [N, K] fp32, H [K, K] fp32 (sum x x^T). Returns codes uint8 [N, K] (logical order), s, b fp16 [N, K/G]."""
    import torch
    W = W.clone().float()
    N, K = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    s, b = group_params(W, torch.diag(H), group, grid)
    perm = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(K, device=W.device)
    inv = torch.argsort(perm)
    W, H = W[:, perm], H[perm][:, perm]
    H += damp * torch.mean(torch.diag(H)) * torch.eye(K, device=W.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    gcol = perm // group
    Q = torch.zeros(N, K, dtype=torch.uint8, device=W.device)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        Sc, Bc = s[:, gcol[i1:i2]], b[:, gcol[i1:i2]]  # per (permuted) column scale/offset of this block
        for i in range(i2 - i1):
            w = W1[:, i]
            sc, bc = Sc[:, i], Bc[:, i]
            q = torch.round((w - bc) / sc).clamp(0, 15)
            Q[:, i1 + i] = q.to(torch.uint8)
            e = (w - (q * sc + bc)) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None]
            E1[:, i] = e
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q[:, inv].contiguous(), s.half(), b.half()


def rtn_dq(W, dH, group=128, grid=20):
    """RTN with the clipping search (group_params), dequantized fp32."""
    import torch
    N, K = W.shape
    s, b = group_params(W, dH, group, grid)
    Wg = W.view(N, K // group, group)
    q = torch.round((Wg - b[..., None]) / s[..., None]).clamp(0, 15)
    return (q * s[..., None] + b[..., None]).view(N, K)


def awq_scale(W, H, n_grid=20, group=128):
    """AWQ-style per-input-channel scale s (W -> W diag(s), x -> x / s), s = rms(x)^alpha normalized, alpha chosen
    to minimize the output error tr(D H D^T), D = Q(W s)/s - W. Returns (s, alpha, err, err_alpha0)."""
    import torch
    d = torch.diag(H).clamp_min(1e-12)
    rms = d.sqrt()
    best = (None, None, float("inf"))
    e0 = None
    for i in range(n_grid + 1):
        al = i / n_grid
        sc = rms.pow(al)
        sc = sc / (sc.max() * sc.min()).sqrt()
        Wq = rtn_dq(W * sc[None], d / sc.pow(2), group) / sc[None]
        D = Wq - W
        err = float(((D @ H) * D).sum())
        if i == 0:
            e0 = err
        if err < best[2]:
            best = (sc, al, err)
    return best[0], best[1], best[2], e0


def hloss(W, Wq, H):
    """Relative proxy loss tr((W-Wq) H (W-Wq)^T) / tr(W H W^T)."""
    D = (W - Wq).float()
    return float(((D @ H) * D).sum() / ((W.float() @ H) * W.float()).sum())


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=Path, default=ROOT / "data/calib/calib_256x2048.pt")
    ap.add_argument("--nseq", type=int, default=256)
    ap.add_argument("--mb", type=int, default=8, help="sequences per block forward")
    ap.add_argument("--method", default="gptq", choices=["gptq", "rtn"])
    ap.add_argument("--no-act-order", action="store_true")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--grid", type=int, default=20, help="clipping search steps (0 = plain min/max)")
    ap.add_argument("--int8", default="", help="comma-separated fnmatch patterns of keys kept int8 (RTN)")
    ap.add_argument("--head", default="int8", choices=["int8", "int4"], help="lm_head format (int4 = GPTQ)")
    ap.add_argument("--awq", action="store_true", help="AWQ-style input scaling for in / gate+up, folded into norms")
    ap.add_argument("--layers", type=int, default=0, help="debug: only the first n layers")
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        run(a)


def run(a):
    import torch
    import torch.nn.functional as F

    from oops.kernels.quant import dequantize, quantize
    from oops.model import registry as R
    from oops.model.layers import GatedAttention, GatedDeltaNet
    from oops.model.model import ModelConfig, OopsModel
    from oops.model.qckpt import from_codes, save_qckpt
    from oops.model.state import ModelState

    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    hf_cfg = json.loads((MODEL / "config.json").read_text())
    cfg = ModelConfig.from_hf(hf_cfg, None, dtype=torch.float16)
    model = OopsModel.from_pretrained(MODEL, device="cuda", cfg=cfg, load_mtp=False)
    dev = model.device
    ids = torch.load(a.calib)["ids"][:a.nseq].long()
    NS, T = ids.shape
    int8_pats = [p for p in a.int8.split(",") if p]
    is8 = lambda k: any(fnmatch.fnmatch(k, p) for p in int8_pats)  # noqa: E731

    # capture: Hessians of the watched weights' inputs
    watch: dict[int, str] = {}
    Hs: dict[str, torch.Tensor] = {}

    def cal_linear(x, w):
        k = watch.get(id(w))
        if k is not None:
            x2 = x.reshape(-1, x.shape[-1]).float()
            if k not in Hs:
                Hs[k] = torch.zeros(x2.shape[1], x2.shape[1], device=x.device)
            Hs[k].addmm_(x2.t(), x2)
        return F.linear(x, w)
    R.register("linear", impl="cal")(cal_linear)

    X = model.embed[ids.to(dev)].contiguous()  # [NS, T, d] fp16 (2.7 GB at 256 x 2048)
    Y = torch.empty_like(X)

    def block_pass(blk, out=None):
        for i in range(0, NS, a.mb):
            xb = X[i:i + a.mb]
            st = blk.new_state(xb.shape[0], T, torch.float16, dev)
            ms = ModelState([st], torch.zeros(xb.shape[0], dtype=torch.long, device=dev), T)
            c = model._ctx(ms, None, T)
            with R.use(linear="cal"):
                y = blk(xb, st, c)
            if out is not None:
                out[i:i + a.mb] = y
            del st, y

    weights, log = {}, []

    norms = {}

    def awq_fold(key, params, norm, nname, H):
        """Choose s on the row-concat of params, scale their columns by s and divide the norm gain by s.
        Returns the Hessian in the scaled input domain."""
        W = torch.cat([p.data for p in params], 0).float()
        sc, al, err, e0 = awq_scale(W, H)
        print(f"  awq {key:12s} alpha {al:.2f} err {err / e0:.3f} x alpha0", flush=True)
        for p in params:
            p.data.copy_((p.data.float() * sc[None]).to(p.dtype))
        off = model.cfg.norm_offset
        norm.weight.data.copy_(((off + norm.weight.data.float()) / sc - off).to(norm.weight.dtype))
        norms[nname] = norm.weight.data.clone()
        log.append(dict(key=key, awq_alpha=al, awq_err_ratio=err / e0))
        return H / sc[:, None] / sc[None, :]

    def quant_group(key, params):
        """Quantize the row-concat of params with Hessian Hs[key]; write the dequantized rows back."""
        W = torch.cat([p.data for p in params], 0).float()
        H = Hs.pop(key)
        fmt = "int8" if is8(key) else "int4"
        if fmt == "int8":
            qw = quantize(W, "int8")
        elif a.method == "rtn":
            qw = quantize(W, "int4", group=128, sym=False)
        else:
            q, s, b = gptq_int4(W, H, damp=a.damp, act_order=not a.no_act_order, grid=a.grid)
            qw = from_codes(q, s, b)
        Wq = dequantize(qw)
        Hn = H / max(float(torch.diag(H).mean()), 1e-12)
        sub = slice(None, None, 8 if qw.N > 32768 else 1)  # lm_head: proxy loss on every 8th row
        loss = hloss(W[sub], Wq[sub], Hn)
        r_rtn = hloss(W[sub], dequantize(quantize(W[sub].contiguous(), "int4", group=128)), Hn) \
            if fmt == "int4" else float("nan")
        o = 0
        for p in params:
            p.data.copy_(Wq[o:o + p.shape[0]].to(p.dtype))
            o += p.shape[0]
        weights[key] = qw
        log.append(dict(key=key, fmt=fmt, N=qw.N, K=qw.K, hloss=loss, hloss_rtn=r_rtn))
        print(f"  {key:18s} {fmt} [{qw.N}x{qw.K}] rel-err {loss:.5f} (rtn {r_rtn:.5f})", flush=True)
        del W, Wq, H

    nL = len(model.layers) if not a.layers else a.layers
    for li in range(nL):
        blk = model.layers[li]
        m, f = blk.mixer, blk.ffn
        pre = f"layers.{li}."
        if isinstance(m, GatedDeltaNet):
            g_in, g_out = [m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a], [m.out_proj]
        else:
            assert isinstance(m, GatedAttention)
            g_in, g_out = [m.q_proj, m.k_proj, m.v_proj], [m.o_proj]
        steps = [("in", g_in, g_in[0]), ("out", g_out, g_out[0]), ("ffn", [f.gate, f.up], f.gate),
                 ("down", [f.down], f.down)]
        tl = time.time()
        for name, params, probe in steps:
            watch.clear()
            watch[id(probe)] = pre + name
            block_pass(blk)
            if a.awq and name == "in" and not is8(pre + "in"):
                Hs[pre + "in"] = awq_fold(pre + "in", params, blk.norm1, pre + "norm1.weight", Hs[pre + "in"])
            if name == "ffn":  # gate and up share the input (and must share one format in the fused GEMV)
                H = Hs.pop(pre + "ffn")
                if a.awq and not (is8(pre + "gate") or is8(pre + "up")):
                    H = awq_fold(pre + "ffn", [f.gate, f.up], blk.norm2, pre + "norm2.weight", H)
                k8 = is8(pre + "gate") or is8(pre + "up")
                for k, p in (("gate", f.gate), ("up", f.up)):
                    Hs[pre + k] = H
                    if k8:
                        int8_pats.append(pre + k)
                    quant_group(pre + k, [p])
                del H
            else:
                quant_group(pre + name, params)
        watch.clear()
        block_pass(blk, Y)
        X, Y = Y, X
        print(f"layer {li} done in {time.time() - tl:.1f}s (total {time.time() - t0:.0f}s)", flush=True)

    if a.head == "int4" and not a.layers:
        watch.clear()
        del Y
        torch.cuda.empty_cache()
        Hh = torch.zeros(cfg_d := X.shape[-1], cfg_d, device=dev)
        for i in range(0, NS, a.mb):
            h = model.norm(X[i:i + a.mb]).reshape(-1, cfg_d).float()
            Hh.addmm_(h.t(), h)
        Hs["lm_head"] = Hh
        del X
        for blk in model.layers:  # body is done: free its fp16 weights (the QWeights are kept)
            for p_ in blk.parameters():
                p_.data = torch.empty(0, device=dev)
        torch.cuda.empty_cache()
        head = torch.nn.Parameter(model.lm_head.data.clone(), requires_grad=False)
        quant_group("lm_head", [head])

    meta = dict(method=a.method, act_order=not a.no_act_order, damp=a.damp, grid=a.grid, int8=a.int8, head=a.head, awq=a.awq,
                calib=str(a.calib), nseq=NS, seq_len=T, model=str(MODEL), wall_s=time.time() - t0, log=log)
    save_qckpt(a.out, weights, meta, norms=norms)
    (a.out.parent / (a.out.stem + ".log.json")).write_text(json.dumps(meta, indent=1))
    print(f"wrote {a.out} ({len(weights)} weights) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
