"""Fetch config.json + HF API metadata for every model in expressivity/data/model_list.yaml.

Cached under expressivity/data/raw/configs/<org>__<name>.json and .api.json. Idempotent.
Uses huggingface_hub (picks up the locally cached HF token, needed for gated Llama/Gemma repos).
"""
import json, sys, time
from pathlib import Path
import yaml
from huggingface_hub import hf_hub_download, HfApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "expressivity/data/raw/configs"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    models = yaml.safe_load(open(ROOT / "expressivity/data/model_list.yaml"))["models"]
    api = HfApi()
    fails = []
    for m in models:
        repo = m.get("config_repo") or m["repo"]
        key = m["repo"].replace("/", "__")
        cfg_p, api_p = OUT / f"{key}.json", OUT / f"{key}.api.json"
        if not cfg_p.exists():
            for fname in ("config.json", "params.json"):
                try:
                    p = hf_hub_download(repo, fname)
                    cfg_p.write_text(Path(p).read_text())
                    break
                except Exception as e:  # noqa
                    err = repr(e)[:160]
            else:
                fails.append((repo, err))
        if not api_p.exists():
            try:
                info = api.model_info(m["repo"], files_metadata=False)
                d = {"id": info.id, "createdAt": str(info.created_at), "lastModified": str(info.last_modified),
                     "safetensors_total": getattr(info.safetensors, "total", None) if info.safetensors else None,
                     "safetensors_params": dict(info.safetensors.parameters) if info.safetensors else None,
                     "tags": info.tags}
                api_p.write_text(json.dumps(d, indent=1))
            except Exception as e:
                fails.append((m["repo"] + " [api]", repr(e)[:160]))
            time.sleep(0.2)
    print(f"{len(models)} models, {len(fails)} failures")
    for f in fails:
        print("FAIL", *f)


if __name__ == "__main__":
    main()
