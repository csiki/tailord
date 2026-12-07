"""Unify evaluation sources -> build/evals.parquet (long form), build/training_epoch.parquet, build/arena.parquet.

Sources: Open LLM Leaderboard v2 + v1 (single lm-eval harness each), Epoch AI benchmarking hub (per-benchmark CSVs
with shots + source links), HF card model-index (build/evals_hfcard.parquet), the expressivity paper-table scores
(expressivity/data/scores.parquet, harness ids per source table), LMArena text leaderboard (separate table).
Model names are matched to HF ids (exact id, else unique name-part match); unmatched keep `model_key` only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUT = ROOT / "build"

# canonical benchmark ids
BENCH = {
    "IFEval": "ifeval", "BBH": "bbh", "MATH Lvl 5": "math_l5", "MATH level 5": "math_l5", "MATH-L5": "math_l5",
    "GPQA": "gpqa", "GPQA diamond": "gpqa_diamond", "MUSR": "musr", "MMLU-PRO": "mmlu_pro", "MMLU-Pro": "mmlu_pro",
    "ARC": "arc_c", "ARC-C": "arc_c", "ARC AI2": "arc_c", "HellaSwag": "hellaswag", "MMLU": "mmlu",
    "TruthfulQA": "truthfulqa_mc2", "Winogrande": "winogrande", "GSM8K": "gsm8k", "MATH": "math",
    "HumanEval": "humaneval", "MBPP": "mbpp", "EvalPlus": "evalplus", "C-Eval": "ceval", "CMMLU": "cmmlu",
    "LAMBADA": "lambada", "PIQA": "piqa", "OpenBookQA": "openbookqa", "TriviaQA": "triviaqa", "BoolQ": "boolq",
    "ANLI": "anli", "SuperGLUE": "superglue", "SimpleQA Verified": "simpleqa_verified",
    "OTIS Mock AIME 2024-2025": "otis_aime", "FrontierMath-2025-02-28-Private": "frontiermath",
    "SWE-Bench verified": "swe_bench_verified", "Aider polyglot": "aider_polyglot", "LiveBench": "livebench",
    "HLE": "hle", "ARC-AGI": "arc_agi", "ARC-AGI-2": "arc_agi_2", "Terminal Bench": "terminal_bench",
    "SimpleBench": "simplebench", "WeirdML": "weirdml", "Fiction.LiveBench": "fiction_livebench",
}
OLL2 = {"IFEval": (0, "inst+prompt strict acc avg"), "BBH": (3, "acc_norm"), "MATH Lvl 5": (4, "exact_match"),
        "GPQA": (0, "acc_norm"), "MUSR": (0, "acc_norm"), "MMLU-PRO": (5, "acc")}
OLL1 = {"ARC": (25, "acc_norm"), "HellaSwag": (10, "acc_norm"), "MMLU": (5, "acc"), "TruthfulQA": (0, "mc2"),
        "Winogrande": (5, "acc"), "GSM8K": (5, "acc (strict match)")}


def norm(s):
    return re.sub(r"[^a-z0-9.]+", "-", str(s).lower()).strip("-")


STOP = {"instruct", "it", "chat", "hf", "model", "preview", "latest", "meta", "open", "turbo", "fp8", "throughput"}
EFFORT = re.compile(r"\((?:max|x?high|medium|low|minimal|non-?reasoning|reasoning|thinking|static|qwen code)[^)]*\)", re.I)


def tok_key(name):
    """order-free token key: 'Llama 3.1 Instruct 70B' == 'meta-llama/Llama-3.1-70B-Instruct' == 'llama-3.1-70b-instruct'."""
    s = EFFORT.sub(" ", str(name).split("/")[-1].lower())
    toks = [t for t in re.findall(r"[a-z]+|\d+(?:\.\d+)?", s) if t not in STOP]
    return tuple(sorted(toks))


def canon(name):
    """cross-leaderboard model key (effort tags dropped); used to compare harnesses on the same model."""
    return " ".join(tok_key(name))


class Matcher:
    def __init__(self, ids, downloads=None):
        self.ids = set(ids)
        self.lower = {i.lower(): i for i in ids}
        by = {}
        for i in ids:
            by.setdefault(norm(i.split("/")[-1]), []).append(i)
        self.by_name = {k: v[0] for k, v in by.items() if len(v) == 1}
        dl = downloads or {}
        byk = {}
        for i in ids:
            byk.setdefault(tok_key(i), []).append(i)
        # several repos per key (mirrors, quants): take the most-downloaded (= the original lab repo in practice)
        inst = lambda x: bool(re.search(r"(?i)[-_](instruct|it|chat)\b", x))  # noqa: E731  (leaderboards score chat models)
        self.by_tok = {k: max(v, key=lambda x: (inst(x), dl.get(x) or 0, -len(x))) for k, v in byk.items() if k}
        self.aliases = {}
        f = ROOT / "curated/model_aliases.yaml"
        if f.exists():
            import yaml
            self.aliases = {k.lower(): v for k, v in (yaml.safe_load(f.read_text()) or {}).items() if v is None or v in self.ids}
        # subset match: name tokens contained in exactly one id's tokens, the rest being noise (dates, dtype, org tags)
        self.tok_sets = [(set(k), i) for k, i in self.by_tok.items()]

    NOISE = re.compile(r"^(\d{4}|0\d|bf|fp|16|8|pt|c4ai|nvidia|hf|v|base_?)$")

    def subset(self, name):
        q = set(tok_key(name))
        if len(q) < 3:
            return None
        hits = {i for ks, i in self.tok_sets if q <= ks and all(self.NOISE.match(t) for t in ks - q) and "base" not in ks - q}
        return hits.pop() if len(hits) == 1 else None

    def __call__(self, name):
        if not isinstance(name, str):
            return None
        if name.lower() in self.aliases:
            return self.aliases[name.lower()]  # may be None = deliberately unmatched
        if name in self.ids:
            return name
        if name.lower() in self.lower:
            return self.lower[name.lower()]
        exact = self.by_name.get(norm(name.split("/")[-1]))
        if exact or "/" in name:  # org/repo keys (OLL, cards) are other repos when not exact: no fuzzy matching
            return exact
        return self.by_tok.get(tok_key(name)) or self.subset(name)


def main():
    models = pd.read_parquet(OUT / "models_hf.parquet")
    cand = json.loads((RAW / "hf_candidates.json").read_text())
    match = Matcher(set(models.model_id) | set(cand), dict(zip(models.model_id, models.downloads)) if "downloads" in models else None)
    rows = []

    # Open LLM Leaderboard v2 / v1
    for f, tasks, board in ((RAW / "leaderboards/open-llm-leaderboard__contents__default__train__0000.parquet", OLL2, "oll_v2"),
                            (RAW / "leaderboards/open-llm-leaderboard-old__contents__default__train__0000.parquet", OLL1, "oll_v1")):
        d = pd.read_parquet(f)
        for _, r in d.iterrows():
            setting = {"🟢 : 🟢 pretrained": "base", "pretrained": "base"}.get(r.get("Type"), None) or \
                ("base" if "pretrained" in str(r.get("Type")) else "chat" if any(k in str(r.get("Type")) for k in ("chat", "instruction", "RL")) else "finetune")
            meta = dict(precision=r.get("Precision"), params_b=r.get("#Params (B)"), arch=r.get("Architecture"),
                        merged=bool(r.get("Merged")), moe=bool(r.get("MoE")), type=r.get("Type"),
                        base_model=r.get("Base Model"), sha=r.get("Model sha"))
            for t, (shots, metric) in tasks.items():
                v = r.get(f"{t} Raw", None)
                v = v * 100 if v is not None and pd.notna(v) and v <= 1.0 else r.get(t)
                if v is None or pd.isna(v):
                    continue
                rows.append(dict(model_key=r["fullname"], model_id=match(r["fullname"]), benchmark=BENCH[t], value=float(v),
                                 value_norm=float(r[t]) if board == "oll_v2" and pd.notna(r.get(t)) else None,
                                 metric=metric, n_shot=shots, cot=False, setting=setting, harness_id=board,
                                 harness="lm-evaluation-harness (HF leaderboard fork, fixed prompts)",
                                 source_url=f"https://huggingface.co/datasets/open-llm-leaderboard/{'contents' if board == 'oll_v2' else 'old'}",
                                 source_kind="leaderboard", verified="primary", meta=json.dumps(meta, default=str)))
    print("oll", len(rows))

    # Epoch benchmarking hub
    bm = pd.read_csv(RAW / "epoch/benchmarks/benchmark_metadata.csv")
    n0 = len(rows)
    for _, b in bm.iterrows():
        if pd.isna(b.source_file) or not (RAW / "epoch/benchmarks" / b.source_file).exists():
            continue
        d = pd.read_csv(RAW / "epoch/benchmarks" / b.source_file)
        col = b.score_column if b.score_column in d else None
        if col is None:
            continue
        bid = BENCH.get(b.benchmark, norm(b.benchmark).replace("-", "_"))
        for _, r in d.iterrows():
            v = r[col]
            if pd.isna(v):
                continue
            try:
                v = float(str(v).rstrip("%"))
            except ValueError:
                continue
            if v <= 1.0 and b.scale == 1.0:
                v *= 100
            name = r.get("Model version") or r.get("model_version") or r.get("Name")
            rows.append(dict(model_key=name, model_id=match(name), benchmark=bid, value=v, metric=col,
                             n_shot=r.get("Shots") if "Shots" in d else None, cot=None, setting=None,
                             harness_id=f"epoch_{bid}" + ("_ext" if "external" in b.source_file else ""),
                             harness="Epoch AI runs" if "external" not in b.source_file else "external (as reported, see source)",
                             source_url=r.get("Source link") if "Source link" in d else "https://epoch.ai/benchmarks",
                             source_kind="epoch_hub", verified="secondary",
                             meta=json.dumps({"source": r.get("Source"), "notes": r.get("Notes")}, default=str)))
    print("epoch", len(rows) - n0)

    # HF card model-index
    n0 = len(rows)
    hc = pd.read_parquet(OUT / "evals_hfcard.parquet")
    for _, r in hc.iterrows():
        rows.append(dict(model_key=r.model_id, model_id=r.model_id, benchmark=norm(r.benchmark).replace("-", "_"),
                         value=r.value, metric=r.metric, n_shot=r.n_shot, cot=None, setting=None,
                         harness_id="hfcard_" + norm(r.model_id), harness=r.source_name or "model card (self-reported)",
                         source_url=r.source_url, source_kind="hf_card", verified="secondary",
                         meta=json.dumps({"dataset_type": r.dataset_type, "config": r.dataset_config, "split": r.split})))
    print("hfcard", len(rows) - n0)

    # expressivity paper tables
    n0 = len(rows)
    sc = pd.read_parquet(ROOT.parent / "expressivity/data/scores.parquet")
    for _, r in sc.iterrows():
        rows.append(dict(model_key=r.model_id_raw, model_id=match(r.model_id) or match(r.model_id_raw),
                         benchmark=BENCH.get(r.benchmark, norm(r.benchmark)), value=r.value, metric=None,
                         n_shot=r.shots, cot="cot" in str(r.shots).lower(), setting="base",
                         harness_id=r.harness_id, harness="lab report table", source_url=r.source_url,
                         source_kind="paper_table", verified="primary",
                         meta=json.dumps({"table": r.source_table, "note": r.note})))
    print("paper tables (expressivity)", len(rows) - n0)

    # browser-saved leaderboards + lab blogs (raw/manual): AA, OpenCompass, HELM, LiveBench, LiveCodeBench, blog tables
    import parse_manual
    n0 = len(rows)
    for r in parse_manual.evals_rows():
        r["model_id"] = match(r["model_key"])
        rows.append(r)
    print("manual leaderboards", len(rows) - n0)
    aam = pd.DataFrame(parse_manual.aa_models())
    if len(aam):
        aam["model_id"] = [match(n) for n in aam.name]
        aam.to_parquet(OUT / "aa_models.parquet")
    bf = pd.DataFrame(parse_manual.blog_facts())
    if len(bf):
        bf.to_parquet(OUT / "blog_facts.parquet")

    ev = pd.DataFrame(rows)
    ev["model_canon"] = [canon(k) for k in ev.model_key]
    ev["n_shot"] = ev["n_shot"].astype(str).replace({"nan": None, "None": None})
    ev["cot"] = ev["cot"].astype("object")
    ev.to_parquet(OUT / "evals.parquet")
    print(f"evals {len(ev)} rows, {ev.model_key.nunique()} model keys, matched to HF id: "
          f"{ev.model_id.notna().mean():.2%}, benchmarks {ev.benchmark.nunique()}")

    # Epoch model table -> training metadata
    a = pd.read_csv(RAW / "epoch/all_ai_models.csv", low_memory=False)
    a = a[a["Domain"].astype(str).str.contains("Language")]
    keep = ["Model", "Organization", "Publication date", "Parameters", "Parameters notes", "Training compute (FLOP)",
            "Training compute notes", "Training dataset size (total)", "Dataset size notes", "Training time (hours)",
            "Training hardware", "Hardware quantity", "Hardware utilization (MFU)", "Training chip-hours",
            "Batch size", "Batch size notes", "Epochs", "Numerical format", "Training compute cost (2023 USD)",
            "Base model", "Finetune compute (FLOP)", "Post-training compute (FLOP)", "Post-training compute notes",
            "Hugging Face developer id", "Open model weights?", "Model accessibility", "Confidence", "Link", "Reference",
            "Training compute estimation method", "Approach", "Task"]
    t = a[[k for k in keep if k in a]].copy()
    t.columns = [norm(c).replace("-", "_") for c in t.columns]
    t["model_id"] = [match(h) if isinstance(h, str) and "/" in h else match(m) for h, m in
                     zip(t.get("hugging_face_developer_id"), t["model"])]
    t.to_parquet(OUT / "training_epoch.parquet")
    print(f"epoch training rows {len(t)}, matched {t.model_id.notna().sum()}")

    # LMArena text (latest)
    ar = pd.read_parquet(RAW / "leaderboards/lmarena-ai__leaderboard-dataset__text__latest__0000.parquet")
    ar["model_id"] = ar.model_name.map(match)
    ar.to_parquet(OUT / "arena.parquet")
    print(f"arena rows {len(ar)}, categories {ar.category.nunique()}, models {ar.model_name.nunique()}, "
          f"matched {ar.drop_duplicates('model_name').model_id.notna().sum()}")


if __name__ == "__main__":
    main()
