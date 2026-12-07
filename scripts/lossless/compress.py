"""Offline compressor: bf16 parent weights -> lossless store (oops.lossless.codec), one unit file per streaming step.
RAM-safe: tensors are read from read-only mappings one unit at a time; output pages are fsync'ed and dropped from the
page cache after each unit; resumable (units already in index.json with the right size are skipped). Every segment
is verified by a CPU round trip (sha256 of the decoded bytes == sha256 of the source) before its unit is committed.
Aborts if the user-slice memory pressure avg10 exceeds --max-psi.

    python scripts/lossless/compress.py --model 27b     # -> data/cache/parent_lossless/Qwen3.8-27B/
    python scripts/lossless/compress.py --model 35b     # -> data/cache/parent_lossless/Qwen3.6-35B-A3B/ (experts)
Run as its own systemd unit (MemoryMax <= 16G, nice), see docs/lossless_stream.md."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

OUT = ROOT / "data" / "cache" / "parent_lossless"
PSI = "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/memory.pressure"
HEAD_CHUNK = 65536
GDN = ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight",
       "linear_attn.in_proj_a.weight", "linear_attn.out_proj.weight"]
ATT = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"]
MLP = ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]


def psi():
    try:
        return float(open(PSI).read().split()[1].split("=")[1])
    except Exception:  # noqa: BLE001
        return 0.0


def units_27b(path):
    """(unit, [(name, tensor)]) in parent_dense streaming order: blocks (DenseStreamer._big_map order), head chunks."""
    from oops.model.st_mmap import MMapCheckpoint
    ck = MMapCheckpoint(path)
    lm = ck.lm_prefix
    n_layers = json.loads((Path(path) / "config.json").read_text())
    n_layers = (n_layers.get("text_config") or n_layers)["num_hidden_layers"]
    out = []
    for i in range(n_layers):
        p = f"{lm}layers.{i}."
        mix = GDN if (p + GDN[0]) in ck.weight_map else ATT
        out.append((f"L{i:02d}", lambda p=p, mix=mix: [(p + n, ck.get(p + n)) for n in mix + MLP]))
    V = ck.info("lm_head.weight")[1][0]
    for k, r0 in enumerate(range(0, V, HEAD_CHUNK)):
        out.append((f"H{k:02d}", lambda r0=r0: [(f"lm_head.weight[{r0}:{min(V, r0 + HEAD_CHUNK)}]",
                                                 ck.get("lm_head.weight")[r0:r0 + HEAD_CHUNK])]))
    return out, dict(head_chunk=HEAD_CHUNK, lm_prefix=lm, source=str(path))


def units_35b(path):
    from oops.model.parent_backend import EXPERT_CACHE
    d = EXPERT_CACHE / Path(path).name
    hf = json.loads((Path(path) / "config.json").read_text())
    tc = hf.get("text_config") or hf
    E, f, dm, n = tc["num_experts"], tc["moe_intermediate_size"], tc["hidden_size"], tc["num_hidden_layers"]
    shapes = dict(gate=(E + 1, f, dm), up=(E + 1, f, dm), down=(E + 1, dm, f))
    out = []
    for i in range(n):
        def get(i=i):
            r = []
            for nm in ("gate", "up", "down"):
                fn = d / f"L{i:02d}_{nm}.bin"
                sh = shapes[nm]
                numel = sh[0] * sh[1] * sh[2]
                assert fn.stat().st_size == 2 * numel, fn
                r.append((fn.name, torch.from_file(str(fn), shared=False, size=numel, dtype=torch.bfloat16).view(sh)))
            return r
        out.append((f"E{i:02d}", get))
    return out, dict(source=str(d), expert_shapes=shapes)


def drop_cache(fn):
    fd = os.open(fn, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["27b", "35b"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-psi", type=float, default=20.0)
    ap.add_argument("--only", default="", help="comma list of units (testing)")
    ap.add_argument("--out", default="")
    ap.add_argument("--drop-source", action="store_true", help="fadvise DONTNEED the source pages after each unit")
    a = ap.parse_args()
    from oops.lossless.codec import StoreWriter
    path = ROOT / "models/hf" / ("Qwen3.8-27B" if a.model == "27b" else "Qwen3.6-35B-A3B")
    units, extra = units_27b(path) if a.model == "27b" else units_35b(path)
    out = Path(a.out) if a.out else OUT / path.name
    w = StoreWriter(out, path.name, extra)
    only = set(a.only.split(",")) if a.only else None
    t0 = time.time()
    tot_c = tot_r = 0
    for unit, get in units:
        if only and unit not in only:
            continue
        if w.has(unit):
            u = w.index["units"][unit]
            tot_c += u["size"]
            tot_r += u["raw"]
            continue
        while psi() > a.max_psi:
            print(f"memory pressure {psi():.1f} > {a.max_psi}: abort", flush=True)
            sys.exit(2)
        t1 = time.time()
        tensors = get()
        c, r = w.write_unit(unit, tensors, verify=True, threads=a.threads)
        drop_cache(out / (unit + ".bin"))
        if a.drop_source and a.model == "35b":
            for nm, _ in tensors:
                fd = os.open(Path(extra["source"]) / nm, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
        del tensors
        tot_c += c
        tot_r += r
        print(f"{unit}: {r / 1e9:.3f} -> {c / 1e9:.3f} GB ({c / r:.4f}) {time.time() - t1:.1f}s "
              f"psi {psi():.1f} | total {tot_r / 1e9:.1f} -> {tot_c / 1e9:.1f} GB ({tot_c / max(tot_r, 1):.4f})",
              flush=True)
    print(f"done {time.time() - t0:.0f}s: {tot_r / 1e9:.2f} -> {tot_c / 1e9:.2f} GB ratio {tot_c / max(tot_r, 1):.4f}",
          flush=True)


if __name__ == "__main__":
    main()
