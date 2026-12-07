"""Training metadata -> build/training_configs.parquet (verbatim official configs + extracted hyperparameters),
build/curves.parquet (per-checkpoint evals: Pythia; DataDecide if downloaded).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT / "raw/github"
OUT = ROOT / "build"

KEYS = {  # regex on "key: value" / "key": value / key=value
    "lr": r"(?<![a-z_])(?:lr|learning[_-]rate|max_lr|peak_lr)\b\"?\s*[:=]\s*\"?([0-9.e+-]+)",
    "min_lr": r"(?:min[_-]lr|final_lr|lr_min|min_lr_ratio|alpha_f)\"?\s*[:=]\s*\"?([0-9.e+-]+)",
    "warmup": r"(?:warmup[_-]?(?:steps|iters|tokens|ratio)?|t_warmup)\"?\s*[:=]\s*\"?([0-9.e+_-]+)",
    "weight_decay": r"(?:weight[_-]decay|wd)\"?\s*[:=]\s*\"?([0-9.e+-]+)",
    "betas": r"betas?\"?\s*[:=]\s*\[?\(?\s*([0-9.]+\s*,\s*[0-9.]+)",
    "eps": r"(?<![a-z])eps(?:ilon)?\"?\s*[:=]\s*\"?([0-9.e+-]+)",
    "grad_clip": r"(?:gradient[_-]clipping|grad[_-]clip|max[_-]grad[_-]norm|clip_grad|max_norm)\"?\s*[:=]\s*\"?([0-9.e+-]+)",
    "seq_len": r"(?:seq[_-]length|max[_-]sequence[_-]length|sequence[_-]length|seq_len|context_length|max_seq_len)\"?\s*[:=]\s*\"?([0-9_]+)",
    "global_batch": r"(?:global[_-]batch[_-]size|train[_-]batch[_-]size|global_train_batch_size|batch_size)\"?\s*[:=]\s*\"?([0-9_*]+)",
    "micro_batch": r"(?:micro[_-]batch[_-]size|train_micro_batch_size_per_gpu|device_train_microbatch_size)\"?\s*[:=]\s*\"?([0-9_]+)",
    "train_steps": r"(?:train[_-]iters|max[_-]steps|max_duration|train_steps|total_steps)\"?\s*[:=]\s*\"?([0-9_.e+a-z]+)",
    "schedule": r"(?:lr[_-]decay[_-]style|scheduler|lr_scheduler(?:_type)?|lr_schedule)\"?\s*[:=]\s*\{?\s*\"?(?:name\"?\s*[:=]\s*\"?)?([A-Za-z_]+)",
    "optimizer": r"(?:optimizer\"?\s*[:=]\s*\{?\s*\"?(?:type|name)?\"?\s*[:=]?\s*\"?)([A-Za-z_]+)",
    "precision": r"(?:precision|dtype|fp16\"?\s*:\s*\{\s*\"fp16)\"?\s*[:=]\s*\"?([A-Za-z0-9_]+)",
    "n_layers": r"(?:num[_-]layers|n_layers|num_hidden_layers)\"?\s*[:=]\s*\"?([0-9]+)",
    "d_model": r"(?:hidden[_-]size|d_model|n_embd|dim)\"?\s*[:=]\s*\"?([0-9]+)",
    "n_heads": r"(?:num[_-]attention[_-]heads|n_heads)\"?\s*[:=]\s*\"?([0-9]+)",
}
TOK_PER_STEP = {"0.5MtokBS": 2**19, "1MtokBS": 2**20}


def extract(text):
    out = {}
    for k, rx in KEYS.items():
        m = re.search(rx, text, re.I)
        if m:
            out[k] = m.group(1)
    return out


def configs():
    rows = []
    for repo_dir in sorted(GH.iterdir()):
        if not repo_dir.is_dir():
            continue
        repo = repo_dir.name.replace("_", "/", 1)
        for f in sorted(repo_dir.rglob("*")):
            if not f.is_file() or f.suffix not in (".yml", ".yaml", ".json", ".py", ".sh") or "evals/" in str(f):
                continue
            if f.suffix == ".json" and "config" not in f.name and "configs/" not in str(f):
                continue
            text = f.read_text(errors="ignore")
            if len(text) > 400_000:
                continue
            rel = str(f.relative_to(repo_dir))
            rows.append(dict(repo=repo, path=rel, url=f"https://github.com/{repo}/blob/HEAD/{rel}", format=f.suffix[1:],
                             model_hint=f.stem, n_chars=len(text), content=text, **extract(text)))
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "training_configs.parquet")
    print(f"training_configs {len(df)} files from {df.repo.nunique()} repos; lr found {df.lr.notna().sum()}")


def curves():
    rows = []
    base = GH / "EleutherAI_pythia/evals/pythia-v1"
    for f in base.rglob("*.json"):
        rel = f.relative_to(base).parts
        model = rel[0]
        setting = rel[1] if len(rel) > 2 else "zero-shot"
        m = re.search(r"step(\d+)", f.name)
        step = int(m.group(1)) if m else None
        tps = next((v for k, v in TOK_PER_STEP.items() if k in model), 1024 * 2048)
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        for task, mets in (d.get("results") or {}).items():
            for met, v in mets.items():
                if met.endswith("_stderr") or not isinstance(v, (int, float)):
                    continue
                rows.append(dict(model_id=f"EleutherAI/{model.split('-0.5M')[0].split('-1M')[0]}", run=model,
                                 setting=setting, step=step, tokens=step * tps if step is not None else None,
                                 task=task, metric=met, value=float(v), stderr=mets.get(met + "_stderr"),
                                 harness="lm-evaluation-harness (Pythia repo)", source=f"https://github.com/EleutherAI/pythia/blob/main/evals/pythia-v1/{'/'.join(rel)}"))
    f = ROOT / "raw/curves/allenai__DataDecide-eval-results__macro_avg-00000-of-00001.parquet"
    if f.exists():  # DataDecide: 25 corpora x 14 sizes x seeds, per checkpoint (OLMES tasks)
        d = pd.read_parquet(f)
        keep = ("primary_metric", "acc_raw", "acc_per_char", "correct_logit_per_byte")
        for r in d.itertuples(index=False):
            m = json.loads(r.metrics) if isinstance(r.metrics, str) else r.metrics
            for k in keep:
                v = m.get(k)
                if isinstance(v, (int, float)):
                    rows.append(dict(model_id=None, run=f"DataDecide/{r.data}/{r.params}/{r.seed}", setting=f"{r.data}|{r.params}|{r.chinchilla}",
                                     step=int(r.step), tokens=float(r.tokens), task=r.task, metric=k, value=float(v), stderr=None,
                                     harness="OLMES (DataDecide)", source="https://huggingface.co/datasets/allenai/DataDecide-eval-results",
                                     compute_flops=float(r.compute), origin="datadecide"))
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "curves.parquet")
    print(f"curves {len(df)} rows, runs {df.run.nunique() if 'run' in df else 0}")


MULT = {"t": 1e12, "trillion": 1e12, "b": 1e9, "billion": 1e9, "m": 1e6, "million": 1e6, "k": 1e3, "thousand": 1e3}
RX = {
    "tokens": re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(T|B|M|trillion|billion|million)\s+(?:high-quality |training |pre-?training |unique )?tokens", re.I),
    "hardware": re.compile(r"(\d[\d,]*)\s*(?:NVIDIA\s+|Nvidia\s+)?(H100|H800|H20|A100|A800|V100|TPU\s?v\d\w*|MI250X?|MI300X?|Gaudi\s?\d?|Ascend\s?\d*\w*|GPUs)", re.I),
    "gpu_hours": re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([KkM])?\s*(?:H800 |H100 |A100 |GPU[- ]|TPU[- ])hours", re.I),
    "lr": re.compile(r"(?:peak |maximum |max |initial )?learning rate(?: of| is| was| to| =|:)?\s*(\d+(?:\.\d+)?\s*(?:×|x|\*)\s*10\s*[−-]\s*\d+|\d+(?:\.\d+)?\s*e\s*[−-]\s*\d+|0\.\d+)", re.I),
    "batch_tokens": re.compile(r"batch size (?:of |is |was )?(?:approximately |about |~)?(\d[\d,]*(?:\.\d+)?)\s*(M|million|K)?\s*tokens", re.I),
    "seq_len": re.compile(r"(?:sequence|context) length (?:of |is |was |to )?(\d[\d,]*)\s*(K)?", re.I),
}
POST = re.compile(r"\b(SFT|DPO|PPO|GRPO|RLHF|KTO|ORPO|SimPO|RLVR|RLAIF|rejection sampling|reward model|distillation|IPO|DAPO)\b")


def num_of(v, u=None):
    v = float(v.replace(",", ""))
    return v * MULT.get((u or "").lower(), 1)


def lr_of(t):
    t = t.replace("−", "-").replace(" ", "")
    m = re.match(r"([\d.]+)(?:×|x|\*)10-?(\d+)", t)
    if m:
        return float(m.group(1)) * 10 ** -int(m.group(2))
    m = re.match(r"([\d.]+)e-?(\d+)", t)
    if m:
        return float(m.group(1)) * 10 ** -int(m.group(2))
    return float(t)


def training_facts():
    f = pd.read_parquet(OUT / "paper_facts.parquet")
    rows = []
    for _, r in f.iterrows():
        s = r.sentence
        trained = bool(re.search(r"(trained|pre-?train|training)", s, re.I))
        for kind, rx in RX.items():
            for m in rx.finditer(s):
                try:
                    if kind == "tokens":
                        v, u = num_of(m.group(1), m.group(2)), "tokens"
                    elif kind == "hardware":
                        v, u = num_of(m.group(1)), m.group(2)
                    elif kind == "gpu_hours":
                        v, u = num_of(m.group(1), m.group(2)), "gpu_hours"
                    elif kind == "lr":
                        v, u = lr_of(m.group(1)), "lr"
                    elif kind == "batch_tokens":
                        v, u = num_of(m.group(1), m.group(2)), "tokens"
                    else:
                        v, u = num_of(m.group(1)) * (1024 if m.group(2) else 1), "tokens"
                except ValueError:
                    continue
                rows.append(dict(arxiv=r.arxiv, fact=kind, value=v, unit=u, trained_context=trained, match=m.group(0), sentence=s))
        for m in set(POST.findall(s)):
            rows.append(dict(arxiv=r.arxiv, fact="posttrain_method", value=None, unit=m, trained_context=trained, match=m, sentence=s))
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "training_facts.parquet")
    print(f"training_facts {len(df)}: {df.fact.value_counts().to_dict()}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    configs()
    curves()
    training_facts()
