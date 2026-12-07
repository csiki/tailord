"""Fill n_items in curated/benchmarks.yaml from the HF datasets-server /size endpoint -> build/benchmarks.parquet."""
import json, time
from pathlib import Path
import pandas as pd, requests, yaml
_t = Path(__file__).resolve().parents[2] / ".hf_token"
HF_AUTH = {"Authorization": "Bearer " + _t.read_text().strip()} if _t.exists() else {}
ROOT = Path(__file__).resolve().parents[1]
B = yaml.safe_load(open(ROOT / "curated/benchmarks.yaml"))["benchmarks"]
for b in B:
    if not b.get("dataset"):
        continue
    r = requests.get("https://datasets-server.huggingface.co/size", params={"dataset": b["dataset"]}, timeout=30, headers=HF_AUTH)
    time.sleep(0.7)
    if r.status_code != 200:
        b["n_items_status"] = f"http {r.status_code}"
        continue
    sz = r.json().get("size", {})
    if b.get("config") == "*":  # multi-domain set (e.g. Paloma): sum the split over all configs
        tot = [s for s in sz.get("splits", []) if s.get("split") == b.get("split")]
        if tot:
            b["n_items"] = sum(s.get("num_rows") or 0 for s in tot)
            b["n_items_source"] = f"datasets-server size {b['dataset']}/*({len(tot)} configs)/{b.get('split')}"
            continue
    for s in sz.get("splits", []):
        if s.get("split") == b.get("split") and (b.get("config") is None or s.get("config") == b.get("config")):
            b["n_items"] = s.get("num_rows")
            b["n_items_source"] = f"datasets-server size {b['dataset']}/{s.get('config')}/{s.get('split')}"
            break
    else:
        b["n_items_status"] = "split not found: " + ",".join(f"{s.get('config')}/{s.get('split')}" for s in sz.get("splits", [])[:6])
df = pd.DataFrame(B)
for c in df.columns:
    if df[c].map(lambda v: isinstance(v, list)).any():
        df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, list) else v)
df.to_parquet(ROOT / "build/benchmarks.parquet")
print(df[["id", "n_items", "n_items_status"]].to_string())
