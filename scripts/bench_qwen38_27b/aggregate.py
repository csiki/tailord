"""Aggregate llama-bench JSONL + server benchmark JSON into markdown tables (stdout) and a JSON summary."""
import json, glob, os, re, statistics as st
R = "/u/proj/oops/data/baselines/qwen38_27b"
W = {"UD-IQ3_S": 11.133e9, "UD-Q4_K_M": 15.387e9}           # decode weight bytes/token (weight_bytes.py)
KVB = {"q4_0": 16*2*4*256*18/32, "q8_0": 16*2*4*256*34/32}  # KV bytes/token (16 attn layers, 4 kv heads, d=256)
S = 2*48*48*128*128*4                                       # GDN fp32 state read+write per token (48 layers x 48 v-heads)
DRAM = 951.5e9
rows = {}
for f in sorted(glob.glob(f"{R}/bench/*.jsonl")):
    tag, kv, suite = os.path.basename(f)[:-6].rsplit(".", 2)
    for l in open(f):
        if not l.startswith("{"): continue
        x = json.loads(l); rows[(tag, kv, x["n_prompt"], x["n_gen"], x["n_depth"])] = (x["avg_ts"], x["stddev_ts"])
print("| build | quant | KV | pp512 | pp4096 | tg128@0 | @4k | @32k | @64k | @128k | eff BW GB/s @0/4k/32k/64k/128k |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
for q in W:
  for kv in ("q4_0", "q8_0"):
    for b in ("stock", "patched"):
        t = f"{b}-{q}"
        g = lambda p, n, d: rows.get((t, kv, p, n, d), (None, None))[0]
        if g(0, 128, 0) is None: continue
        fmt = lambda v: "—" if v is None else f"{v:,.1f}" if v < 200 else f"{v:,.0f}"
        tg = [g(0, 128, d) for d in (0, 4096, 32768, 65536, 131072)]
        bw = ["—" if v is None else f"{(W[q] + KVB[kv]*(d+64) + S)*v/1e9:.0f}" for v, d in zip(tg, (0, 4096, 32768, 65536, 131072))]
        print(f"| {b} | {q} | {kv} | {fmt(g(512,0,0))} | {fmt(g(4096,0,0))} | " + " | ".join(fmt(v) for v in tg) + " | " + " / ".join(bw) + " |")
print()
print("| build | quant | workload | prompt tok | decode tok/s | prefill tok/s | TTFT s | draft acc | mean len |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|")
order = ["bench7k", "short", "mid", "long", "vlong", "samp-short", "samp-mid"]
summary = {}
for d in sorted(glob.glob(f"{R}/server/*")):
    tag = os.path.basename(d); b, q = tag.split("-", 1)
    acc = re.findall(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)", open(f"{d}/server.log").read())
    i = 0
    for w in order:
        p = f"{d}/{w}.json"
        if not os.path.exists(p): continue
        res = json.load(open(p))["results"]; a = acc[i:i+len(res)]; i += len(res)
        dec = [r["predicted_tps"] for r in res]; pre = [r["prompt_tps"] for r in res]; tt = [r["ttft_s"] for r in res]
        na = sum(int(x[1]) for x in a); ng = sum(int(x[2]) for x in a)
        ml = st.mean(float(x[3]) for x in a) if a else None
        summary[f"{tag}/{w}"] = dict(decode=dec, prefill=pre, ttft=tt, accepted=na, drafted=ng)
        print(f"| {b} | {q} | {w} ({len(res)} run{'s' if len(res)>1 else ''}) | {res[0]['prompt_tokens']:,} | {st.mean(dec):.1f} | {st.mean(pre):,.0f} | {st.mean(tt):.1f} | "
              + (f"{na/ng:.3f} | {ml:.2f} |" if ng else "— | — |"))
    try:
        v = [int(l.split(",")[0]) for l in open(f"{d}/vram.csv") if l.strip()]
        print(f"|  | {tag} peak VRAM (nvidia-smi -i 1) | {max(v):,} MiB | | | | | | |")
    except Exception: pass
json.dump(dict(bench={"|".join(map(str, k)): v for k, v in rows.items()}, server=summary), open(f"{R}/summary.json", "w"), indent=1)
