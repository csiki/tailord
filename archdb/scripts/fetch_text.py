"""Full text of papers (arXiv HTML, else LaTeX source) -> raw/papers/<id>/text.txt, then keyword sentences ->
build/paper_facts.parquet (verbatim sentence + fact type), the evidence base for training recipes / post-training /
hardware / data facts.
"""
from __future__ import annotations

import io
import json
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lxml.html
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/papers"
S = requests.Session()
S.headers["User-Agent"] = "archdb-research/0.1"
FACTS = {
    "tokens": r"\b\d[\d.,]*\s*(?:[TBM]|trillion|billion|million)\s+tokens\b|tokens? (?:budget|count)",
    "lr": r"learning rate|\blr\b",
    "batch": r"batch size|tokens per batch|global batch",
    "optimizer": r"\b(?:AdamW?|Adafactor|Lion|Muon|SOAP|Shampoo|LAMB)\b",
    "schedule": r"\b(?:cosine|WSD|warm-?up|linear decay|warmup-stable-decay|annealing|cooldown)\b",
    "hardware": r"\b(?:H100|H800|H20|A100|A800|V100|TPU ?v\d|MI2\d0|MI3\d0X?|Gaudi|Ascend|GPU[- ]hours|GPUs\b|chips\b)",
    "compute": r"\bFLOPs?\b|PF-?days|GPU[- ]hours",
    "data": r"\b(?:FineWeb|DCLM|Dolma|RedPajama|The Pile|C4\b|RefinedWeb|SlimPajama|Common Crawl|StarCoder|The Stack|arXiv|Wikipedia|synthetic data|data mixture|deduplicat)",
    "posttrain": r"\b(?:SFT|supervised fine-?tuning|RLHF|DPO|PPO|GRPO|KTO|ORPO|SimPO|reward model|preference|RLVR|rejection sampling|distillation)\b",
    "context": r"context (?:length|window|extension)|long-context|RoPE|YaRN|rope theta|base frequency",
    "precision": r"\b(?:bf16|bfloat16|fp8|FP8|fp16|mixed precision|int4|int8|4-bit|8-bit)\b",
    "throughput": r"tokens?/s|tokens per second|throughput|latency|MFU",
}


def get(url):
    for i in range(4):
        try:
            r = S.get(url, timeout=60)
            if r.status_code in (429, 503):
                time.sleep(20 * (i + 1))
                continue
            return r
        except requests.RequestException:
            time.sleep(5)
    return None


def text_of(aid):
    p = RAW / aid / "text.txt"
    if p.exists():
        return p.read_text()
    r = get(f"https://arxiv.org/html/{aid}")
    txt = None
    if r is not None and r.status_code == 200 and "ltx_document" in r.text:
        doc = lxml.html.fromstring(r.content)
        for bad in doc.xpath('//*[local-name()="annotation" or local-name()="annotation-xml"]|//figure[contains(@class,"ltx_table")]|//nav|//header|//footer'):
            bad.getparent().remove(bad)
        paras = [re.sub(r"\s+", " ", e.text_content()).strip() for e in doc.xpath('//p|//li|//h2|//h3|//h4|//figcaption')]
        txt = "\n".join(x for x in paras if x)
    else:
        r = get(f"https://arxiv.org/e-print/{aid}")
        if r is not None and r.status_code == 200:
            try:
                with tarfile.open(fileobj=io.BytesIO(r.content)) as tf:
                    txt = "\n".join(tf.extractfile(m).read().decode("utf8", "ignore") for m in tf.getmembers()
                                    if m.name.endswith(".tex") and m.size < 5_000_000)
            except tarfile.TarError:
                txt = r.content.decode("utf8", "ignore")
            txt = re.sub(r"(?<!\\)%.*", "", txt or "")
    if txt:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return txt or ""


def facts(aid, txt):
    out = []
    for para in txt.split("\n"):
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", para):
            if len(sent) < 30 or len(sent) > 700:
                continue
            kinds = [k for k, rx in FACTS.items() if re.search(rx, sent)]
            if kinds and re.search(r"\d", sent):
                out.append(dict(arxiv=aid, kinds=",".join(kinds), sentence=sent.strip()))
    return out


def one(aid):
    try:
        t = text_of(aid)
    except Exception as e:  # noqa: BLE001
        return aid, [], str(e)
    return aid, facts(aid, t), len(t)


def main():
    ids = sys.argv[1:] or sorted(d.name for d in RAW.iterdir() if d.is_dir())
    rows = []
    with ThreadPoolExecutor(2) as ex:
        for aid, fs, n in ex.map(one, ids):
            rows += fs
            print(aid, n, len(fs), flush=True)
    old = ROOT / "build/paper_facts.parquet"
    df = pd.DataFrame(rows)
    if sys.argv[1:] and old.exists():
        o = pd.read_parquet(old)
        df = pd.concat([o[~o.arxiv.isin(ids)], df])
    df.to_parquet(old)
    print("facts", len(df))


if __name__ == "__main__":
    main()
