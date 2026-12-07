"""curated/datasets.yaml + HF API (license, downloads, cardData size category) + datasets-server size -> build/datasets.parquet"""
import json, time
from pathlib import Path
import pandas as pd, requests, yaml
_t = Path(__file__).resolve().parents[2] / ".hf_token"
HF_AUTH = {"Authorization": "Bearer " + _t.read_text().strip()} if _t.exists() else {}
ROOT = Path(__file__).resolve().parents[1]
D = yaml.safe_load(open(ROOT / "curated/datasets.yaml"))["datasets"]
for d in D:
    r = requests.get(f"https://huggingface.co/api/datasets/{d['hf']}", timeout=30, headers=HF_AUTH); time.sleep(0.8)
    if r.status_code == 200:
        a = r.json(); cd = a.get("cardData") or {}
        d.update(license=json.dumps(cd.get("license")), size_category=json.dumps(cd.get("size_categories")),
                 languages=json.dumps(cd.get("language"))[:200], gated=str(a.get("gated")), downloads=a.get("downloads"),
                 created=a.get("createdAt"), tags=",".join(t for t in a.get("tags", []) if t.startswith(("task_", "size_")))[:300])
    else:
        d["api_status"] = r.status_code
    r = requests.get("https://datasets-server.huggingface.co/size", params={"dataset": d["hf"]}, timeout=30, headers=HF_AUTH); time.sleep(0.8)
    if r.status_code == 200:
        s = r.json().get("size", {}).get("dataset", {})
        d.update(num_rows=s.get("num_rows"), num_bytes_parquet=s.get("num_bytes_parquet_files"),
                 num_bytes_memory=s.get("num_bytes_memory"), size_partial=r.json().get("partial"))
    else:
        d["size_status"] = r.status_code
df = pd.DataFrame(D); df.to_parquet(ROOT / "build/datasets.parquet")
print(df[["id", "license", "num_rows", "num_bytes_parquet", "size_partial"]].to_string())
