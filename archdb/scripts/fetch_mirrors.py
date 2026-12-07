"""Gated checkpoints (401/403 on files): find an ungated mirror with the same repo name (HF search; unsloth / NousResearch
/ others), fetch its config.json + safetensors headers into the ORIGINAL's raw dir, record status['mirror'].
The mirror's API safetensors total must equal the original's (exact same weights) or it is rejected.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_hf as F  # noqa: E402


def needs(d):
    st = json.loads((d / "status.json").read_text())
    return st.get("api") is None and st.get("n_tensors", 0) == 0 and (st.get("config.json") in (401, 403, None) or st.get("st_errors"))


def one(d):
    api = json.loads((d / "api.json").read_text())
    mid, name = api["id"], api["id"].split("/")[1]
    total = (api.get("safetensors") or {}).get("total")
    r = F.get(f"https://huggingface.co/api/models?search={name}&limit=50&full=false")
    if r is None or r.status_code != 200:
        return mid, "search failed"
    for c in sorted((m["id"] for m in r.json() if m["id"].split("/")[1].lower() == name.lower() and m["id"] != mid),
                    key=lambda x: (not x.startswith(("unsloth/", "NousResearch/")), x)):
        a = F.get(f"https://huggingface.co/api/models/{c}")
        if a is None or a.status_code != 200:
            continue
        aj = a.json()
        if aj.get("gated") not in (False, None) or (total and (aj.get("safetensors") or {}).get("total") != total):
            continue
        st = json.loads((d / "status.json").read_text())
        if True:  # re-fetch config + headers from the mirror
            files = [s["rfilename"] for s in aj.get("siblings", [])]
            for f in ("config.json", "generation_config.json", "params.json"):
                if f in files:
                    rr = F.get(f"https://huggingface.co/{c}/resolve/main/{f}")
                    if rr is not None and rr.status_code == 200:
                        (d / f).write_bytes(rr.content)
            shards = [f for f in files if f.endswith(".safetensors") and "/" not in f and "consolidated" not in f]
            tensors = {}
            with ThreadPoolExecutor(6) as ex:
                for h, e in ex.map(lambda f: F.st_header(c, f), shards[:400]):
                    if h:
                        tensors.update(h)
            if tensors:
                (d / "st_header.json").write_text(json.dumps(tensors))
            st.update(mirror=c, n_tensors=len(tensors), mirror_total_match=bool(total), done=True)
            (d / "status.json").write_text(json.dumps(st))
            return mid, f"mirror {c}: {len(tensors)} tensors"
    return mid, "no ungated mirror with identical safetensors total"


def main():
    ds = [d for d in sorted(F.HF.iterdir()) if (d / "status.json").exists() and (d / "api.json").exists() and needs(d)]
    print("gated / missing:", len(ds), flush=True)
    with ThreadPoolExecutor(4) as ex:
        for mid, msg in ex.map(one, ds):
            print(mid, msg, flush=True)


if __name__ == "__main__":
    main()
