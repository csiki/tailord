"""Round-trip hash test of the lossless stores (eval (i) of docs/lossless_stream.md).

  --gpu : every unit of the store(s): file -> GPU -> Triton decode -> D2H -> sha256 == sha256 recorded from the
          source at compress time, and (--source) == sha256 of the source tensor re-read now. Needs the GPU lock.
  --cpu : the same with the CPU decoder, plus an in-memory CPU encode/decode round trip of every *other* bf16 tensor
          of the checkpoint (embedding, MTP, norms, router, ...), so that every tensor of both models is covered.
    python scripts/lossless/verify.py --model 27b,35b --gpu --source
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "lossless"))
from compress import OUT, units_27b, units_35b  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="27b,35b")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--source", action="store_true")
    ap.add_argument("--others", action="store_true", help="(cpu) round trip of the tensors not in the store")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "data/measurements/lossless/verify.json"))
    a = ap.parse_args()
    import contextlib
    from oops.lossless import codec as C
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    lock = contextlib.nullcontext()
    if a.gpu:
        from oops.bench.gpu_lock import gpu_lock
        lock = gpu_lock()
    with lock:
        if a.gpu:
            from oops.bench.gpu_wait import wait_gpu_free
            from oops.lossless import gpu as G
            wait_gpu_free(5.0)
        for mdl in a.model.split(","):
            path = ROOT / "models/hf" / ("Qwen3.8-27B" if mdl == "27b" else "Qwen3.6-35B-A3B")
            st = C.Store(OUT / path.name)
            units, _ = units_27b(path) if mdl == "27b" else units_35b(path)
            srcs = dict(units)
            mode = "gpu" if a.gpu else "cpu"
            r = dict(units=0, segments=0, bad=[], raw_gb=0.0, comp_gb=0.0, t=time.time())
            if a.gpu:
                mx = st.max_unit_bytes()
                gz = torch.empty(mx, dtype=torch.uint8, device="cuda")
                mo = max(sum(m["N"] for m in st.segments(u)) for u in st.units)
                out = torch.empty(mo, dtype=torch.bfloat16, device="cuda")
                host = torch.empty(mo, dtype=torch.bfloat16).pin_memory()
            for u in sorted(st.units):
                segs = st.segments(u)
                if a.gpu:
                    gz[:st.units[u]["size"]].copy_(st.data(u))
                    G.decode_unit(gz, segs, out)
                    n = sum(m["N"] for m in segs)
                    host[:n].copy_(out[:n])
                    o, ys = 0, []
                    for m in segs:
                        ys.append(host[o:o + m["N"]])
                        o += m["N"]
                else:
                    ys = st.decode_unit_cpu(u, threads=a.threads)
                src = dict(srcs[u]()) if a.source else {}
                for m, y in zip(segs, ys):
                    h = C.sha256_of(y)
                    ok = h == m["sha256"]
                    if a.source:
                        ok = ok and C.sha256_of(src[m["name"]]) == h
                    r["segments"] += 1
                    if not ok:
                        r["bad"].append(m["name"])
                        print("MISMATCH", u, m["name"], flush=True)
                del src
                r["units"] += 1
                r["raw_gb"] += st.units[u]["raw"] / 1e9
                r["comp_gb"] += st.units[u]["size"] / 1e9
            if a.cpu and a.others:
                from oops.model.st_mmap import MMapCheckpoint
                ck = MMapCheckpoint(path)
                covered = {m["name"] for u in st.units for m in st.segments(u)}
                n_o = bad_o = 0
                gb = 0.0
                for k in sorted(ck.keys()):
                    dt, sh = ck.info(k)
                    if dt != torch.bfloat16 or k in covered or (mdl == "27b" and k == "lm_head.weight") or \
                            (mdl == "35b" and ".mlp.experts." in k):  # 35B experts = the store's source files
                        continue
                    x = ck.get(k)
                    meta, parts = C.encode(x, threads=a.threads)
                    b = torch.zeros(meta["size"], dtype=torch.uint8)
                    for o, arr in parts:
                        b[o:o + arr.nbytes] = torch.from_numpy(arr.view("uint8"))
                    y = C.decode_cpu(b, meta, threads=a.threads)
                    n_o += 1
                    gb += 2 * x.numel() / 1e9
                    if C.sha256_of(y) != meta["sha256"] or not torch.equal(y.view(torch.int16),
                                                                          x.reshape(-1).view(torch.int16)):
                        bad_o += 1
                        print("MISMATCH (other)", k, flush=True)
                    del b, y
                r.update(others=n_o, others_bad=bad_o, others_gb=gb)
            r["t"] = time.time() - r["t"]
            r["source_checked"] = a.source
            res[f"{mdl}_{mode}"] = r
            print(mdl, mode, json.dumps(r), flush=True)
            if a.gpu:
                del gz, out, host
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
