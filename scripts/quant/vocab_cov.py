"""Vocab-trim coverage study (CPU): token frequencies on the calibration sources (FineWeb-Edu shards 000/006/012, dumps 2013-2023 +
codeparrot-clean file 1), the smallest frequency-sorted id set with >= 99.99% coverage, and its coverage on held-out
eval text (ppl_fineweb_edu / ppl_code / gsm8k / humanevalplus / mmlu_pro). Writes data/quant/vocab_cov.json and the
kept id list data/quant/vocab_keep.pt."""
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer
ROOT = Path(__file__).resolve().parents[2]
tok = AutoTokenizer.from_pretrained(ROOT / "models/hf/Qwen3.5-4B-Base")
V = 248320
c = np.zeros(V, np.int64)
def add(texts):
    for t in texts:
        c[:] += np.bincount(tok(t).input_ids, minlength=V)
fw = sum((pd.read_parquet(ROOT / f"data/calib/{n}.parquet").text.tolist() for n in (
    "fineweb_edu_000_rg0-2", "fineweb_edu_006_rg0-3", "fineweb_edu_012_rg0-3", "fineweb_edu_012_rgspread")), [])
add(fw)
code = []
with gzip.open(ROOT / "data/calib/codeparrot/file-000000000001.json.gz", "rt") as f:
    for i, line in enumerate(f):
        if i >= 40000: break
        code.append(json.loads(line)["content"][:20000])
add(code)
c[tok.eos_token_id] += 1
order = np.argsort(-c)
cs = np.cumsum(c[order]) / c.sum()
res = {"train_tokens": int(c.sum()), "distinct": int((c > 0).sum())}
for cov in (0.999, 0.9999, 0.99999):
    res[f"n_{cov}"] = int(np.searchsorted(cs, cov) + 1)
def ev_cov(keep):
    m = np.zeros(V, bool); m[keep] = True
    out = {}
    for fn, key in [("ppl_fineweb_edu", "text"), ("ppl_code", "text"), ("gsm8k_test", "question"), ("humanevalplus", "prompt"), ("mmlu_pro_test", "question")]:
        ids = []
        for i, l in enumerate(open(ROOT / f"data/evals/datasets/{fn}.jsonl")):
            if i >= 500: break
            ids += tok(json.loads(l)[key]).input_ids
        out[fn] = float(m[np.array(ids)].mean())
    return out
for cov in (0.9999, 0.99999):
    n = res[f"n_{cov}"]
    keep = np.sort(order[:n]); keep = np.union1d(keep, list(tok.all_special_ids))
    res[f"eval_coverage_{cov}"] = ev_cov(keep)
    if cov == 0.9999: torch.save(torch.tensor(keep), ROOT / "data/quant/vocab_keep.pt")
print(json.dumps(res, indent=1))
(ROOT / "data/quant/vocab_cov.json").write_text(json.dumps(res, indent=1))
