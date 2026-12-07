"""Fetch safetensors headers (tensor names + shapes only, via HTTP range requests) for HF repos.

Writes models/configs/st_headers/<repo>.json = {tensor_name: shape}. Used to verify param counts exactly.
"""
import json, struct, subprocess, sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "models/configs/st_headers"


def _range(url, start, end):
    return subprocess.run(["curl", "-sL", "--retry", "5", "--retry-all-errors", "-r", f"{start}-{end}", url], check=True, capture_output=True).stdout


def header(repo, fname):
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
    n = struct.unpack("<Q", _range(url, 0, 7))[0]
    h = json.loads(_range(url, 8, 8 + n - 1))
    return {k: v["shape"] for k, v in h.items() if k != "__metadata__"}


def main(repos):
    OUT.mkdir(parents=True, exist_ok=True)
    for repo in repos:
        idx = OUT.parent / (repo.replace("/", "_") + ".index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if idx.exists() and idx.stat().st_size > 100 \
            else ["model.safetensors"]
        shapes = {}
        for f in files:
            shapes.update(header(repo, f))
        (OUT / (repo.replace("/", "_") + ".json")).write_text(json.dumps(shapes, indent=0))
        print(repo, len(shapes), "tensors")


if __name__ == "__main__":
    main(sys.argv[1:])
