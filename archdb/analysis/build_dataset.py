"""Analysis dataset: one row per HF LLM checkpoint with architecture features, training-data features, time, and
targets from the cleanest sources.

Outputs (analysis/data/):
  features.parquet  model_id + engineered architecture / data / time features (+ provenance of D)
  targets.parquet   long: model_id, target, value, source  (OLL v2 normalized, OLL v1, AA, pooled MMLU / MMLU-Pro)
  wide.parquet      features joined with the main targets (one column per target)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

A = Path(__file__).resolve().parent
ROOT = A.parent
B = ROOT / "build"
OUT = A / "data"
OUT.mkdir(exist_ok=True)

TOK_RE = re.compile(r"(?i)(?:trained|pre-?trained|training)[^.\n]{0,80}?\b(?:on|with|for|using)\b[^.\n]{0,40}?"
                    r"(\d+(?:\.\d+)?)\s*(T|trillion|B|billion)\s+(?:high[- ]quality\s+|of\s+|\w+\s+){0,2}tokens")
NAME_TOK = re.compile(r"[-_](\d+(?:\.\d+)?)(T|B)(?:[-_]|$)")


def readme_tokens(mid):
    f = ROOT / "raw/hf" / mid.replace("/", "__") / "README.md"
    if not f.exists():
        return None
    m = TOK_RE.search(f.read_text(errors="ignore")[:60000])
    if not m:
        return None
    return float(m.group(1)) * (1e12 if m.group(2)[0].lower() == "t" else 1e9)


def curated_tokens():
    out = {}
    for fam in yaml.safe_load((ROOT / "curated/families.yaml").read_text())["families"]:
        pt = fam.get("pretrain") if isinstance(fam.get("pretrain"), dict) else {}
        t = pt.get("tokens")
        for mid in fam.get("models") or []:
            if isinstance(t, (int, float)):
                out[mid] = float(t)
            elif isinstance(t, dict):  # per-size dict: pick the size string present in the repo name
                for k, v in t.items():
                    if isinstance(v, (int, float)) and re.search(rf"(?i)[-_]{re.escape(str(k))}\b", mid):
                        out[mid] = float(v)
    return out


def first_base(b):
    if b is None or (isinstance(b, float) and np.isnan(b)):
        return None
    if isinstance(b, (list, np.ndarray)):
        return b[0] if len(b) else None
    s = str(b)
    if s.startswith("["):
        try:
            v = json.loads(s)
            return v[0] if v else None
        except json.JSONDecodeError:
            return None
    return s


def boolf(x):
    return x.astype(str).str.lower().map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}).values


def feature_frame(m):
    """architecture + time features from a models-table-like frame (arch_* / cfg_* columns). Pure function."""
    for c in ("multimodal", "family_curated", "cfg_kv_lora_rank", "cfg_use_qk_norm", "cfg_qk_norm", "cfg_mtp_num_hidden_layers",
              "cfg_num_nextn_predict_layers", "cfg_rope_theta", "cfg_hidden_act", "cfg_activation_function", "pub_date", "created",
              "org", "kind", "cfg_model_type", "arch_moe_granularity", "arch_d_ff", "arch_context"):
        if c not in m:
            m[c] = None
    f = pd.DataFrame({"model_id": m.model_id.values})
    g = lambda c: pd.to_numeric(m[c], errors="coerce").values  # noqa: E731
    f["org"] = m.org.values
    f["kind"] = m.kind.values
    f["model_type"] = m.cfg_model_type.values
    f["family"] = m.family_curated.values
    f["multimodal"] = m.multimodal.fillna(False).astype(str).str.lower().eq("true").values
    N_tot, N_act, N_emb = g("arch_n_total_nonemb"), g("arch_n_active_nonemb"), g("arch_n_embedding")
    f["N_total"], f["N_active"], f["N_emb"] = N_tot, N_act, N_emb
    f["logN_total"], f["logN_active"] = np.log10(N_tot), np.log10(N_act)
    f["logN_emb"] = np.log10(np.maximum(N_emb, 1))
    f["emb_frac"] = N_emb / (N_emb + N_tot)
    f["d_model"], f["n_layers"] = g("arch_d_model"), g("arch_n_layers")
    f["log_d_model"], f["log_layers"] = np.log2(f.d_model), np.log2(f.n_layers)
    f["aspect"] = f.d_model / f.n_layers  # width per layer (Kaplan aspect ratio)
    f["log_aspect"] = np.log2(f.aspect)
    f["n_heads"], f["n_kv_heads"], f["head_dim"] = g("arch_n_heads"), g("arch_n_kv_heads"), g("arch_head_dim")
    f["gqa_ratio"] = f.n_heads / f.n_kv_heads
    f["log_gqa"] = np.log2(f.gqa_ratio)
    f["d_ff"] = g("arch_d_ff")
    f["ffn_ratio"] = f.d_ff / f.d_model
    f["vocab"] = g("arch_vocab")
    f["log_vocab"] = np.log2(f.vocab)
    f["tied"] = boolf(m.arch_tied_embeddings)
    f["log_context"] = np.log2(g("arch_context"))
    f["frac_global"], f["frac_local"], f["frac_linear"], f["frac_conv"] = (g("arch_frac_global"), g("arch_frac_local"),
                                                                            g("arch_frac_linear"), g("arch_frac_conv"))
    f["hybrid"] = ((f.frac_linear + f.frac_conv) > 0).astype(float)
    f["is_moe"] = boolf(m.arch_is_moe)
    f["moe_experts"], f["moe_top_k"], f["moe_shared"] = g("arch_moe_experts"), g("arch_moe_top_k"), g("arch_moe_shared")
    f["moe_act_ratio"] = N_act / N_tot
    f["log_sparsity"] = np.log2(N_tot / N_act)
    f["moe_granularity"] = g("arch_moe_granularity")
    f["mla"] = m.cfg_kv_lora_rank.notna().astype(float).values
    f["qk_norm"] = (m.cfg_use_qk_norm.fillna(False).astype(str).str.lower().eq("true") | m.cfg_qk_norm.fillna(False).astype(str).str.lower().eq("true")).astype(float).values
    f["mtp"] = (pd.to_numeric(m.cfg_mtp_num_hidden_layers, errors="coerce").fillna(0) + pd.to_numeric(m.cfg_num_nextn_predict_layers, errors="coerce").fillna(0) > 0).astype(float).values
    f["output_gate"] = boolf(m.arch_output_gate)
    f["log_rope_theta"] = np.log10(pd.to_numeric(m.cfg_rope_theta, errors="coerce")).values
    act = m.cfg_hidden_act.fillna(m.cfg_activation_function).astype(str).str.lower()
    f["glu_act"] = act.str.contains("silu|swish|gelu_pytorch_tanh|geglu|swiglu").astype(float).values
    # time
    date = pd.to_datetime(m.pub_date, errors="coerce", utc=True).fillna(pd.to_datetime(m.created, errors="coerce", utc=True))
    f["year"] = (date.dt.year + (date.dt.dayofyear - 1) / 365.25).values
    return f


def features():
    m = pd.read_parquet(B / "models.parquet")
    m = m[m.is_llm & m.arch_n_total_nonemb.notna() & (m.arch_n_total_nonemb > 0)].copy()
    f = feature_frame(m)
    N_act, N_emb = f.N_active.values, f.N_emb.values
    # training tokens: Epoch > curated families > flops/(6 N_active) > README regex > repo-name tag > inherited from base_model
    cur = curated_tokens()
    m = m.reset_index(drop=True)
    m["train_dataset_size_epoch"] = pd.to_numeric(m.train_dataset_size_epoch, errors="coerce")
    m["train_flops"] = pd.to_numeric(m.train_flops, errors="coerce")
    D, src = [], []
    for i, r in enumerate(m.itertuples()):
        d, s = None, None
        if pd.notna(r.train_dataset_size_epoch) and r.train_dataset_size_epoch > 1e9:
            d, s = float(r.train_dataset_size_epoch), "epoch"
        elif r.model_id in cur:
            d, s = cur[r.model_id], "curated"
        elif pd.notna(r.train_flops) and r.train_flops > 0:
            d, s = float(r.train_flops) / (6 * N_act[i]), "flops/6N"
        else:
            t = readme_tokens(r.model_id)
            if t and t >= 1e9:
                d, s = t, "readme"
            else:
                mm = NAME_TOK.search(r.model_id.split("/")[-1])
                if mm and mm.group(2) == "T":
                    d, s = float(mm.group(1)) * 1e12, "name"
        D.append(d)
        src.append(s)
    f["D"], f["D_src"] = D, src
    base = [first_base(b) for b in m.base_model]
    f["base_model"] = base
    idx = dict(zip(f.model_id, range(len(f))))
    for _ in range(3):  # follow base_model chains
        for i in range(len(f)):
            if pd.isna(f.at[i, "D"]) and base[i] in idx and pd.notna(f.at[idx[base[i]], "D"]):
                f.at[i, "D"] = f.at[idx[base[i]], "D"]
                f.at[i, "D_src"] = "inherited"
    f["D"] = pd.to_numeric(f.D, errors="coerce")
    f["logD"] = np.log10(f.D)
    f["tokens_per_param"] = f.D / (N_act + N_emb)
    f["log_tpp"] = np.log10(f.tokens_per_param)
    f["logC"] = np.log10(6 * f.D * N_act)  # training compute on active params
    f["is_finetune"] = [b is not None and b != mid for b, mid in zip(base, f.model_id)]
    return f


def targets(models):
    e = pd.read_parquet(B / "evals.parquet")
    e = e[e.model_id.isin(models)]
    rows = []
    # OLL v2: one harness; value_norm = baseline-normalized 0-100 (HF leaderboard convention)
    v2 = e[e.harness_id == "oll_v2"]
    for (mid, b), d in v2.groupby(["model_id", "benchmark"]):
        rows.append(dict(model_id=mid, target=f"oll2_{b}", value=d.value_norm.mean(), raw=d.value.mean(), source="oll_v2", n=len(d)))
    v1 = e[e.harness_id == "oll_v1"]
    for (mid, b), d in v1.groupby(["model_id", "benchmark"]):
        rows.append(dict(model_id=mid, target=f"oll1_{b}", value=d.value.mean(), raw=d.value.mean(), source="oll_v1", n=len(d)))
    aa = e[e.harness_id == "artificial_analysis"]
    for (mid, b), d in aa.groupby(["model_id", "benchmark"]):
        rows.append(dict(model_id=mid, target=f"aa_{b}", value=d.value.max(), raw=d.value.max(), source="aa", n=len(d)))
    # pooled MMLU / MMLU-Pro: sources agree within ~0.5 pt median (harness_agreement) -> median over sources
    for b in ("mmlu", "mmlu_pro", "hellaswag", "math_l5", "bbh"):
        d = e[(e.benchmark == b) & e.value.between(0, 100)]
        for mid, dd in d.groupby("model_id"):
            rows.append(dict(model_id=mid, target=f"pool_{b}", value=dd.value.median(), raw=dd.value.median(), source="pooled", n=dd.harness_id.nunique()))
    return pd.DataFrame(rows)


def main():
    f = features()
    t = targets(set(f.model_id))
    f.to_parquet(OUT / "features.parquet")
    t.to_parquet(OUT / "targets.parquet")
    w = f.merge(t.pivot_table(index="model_id", columns="target", values="value").reset_index(), on="model_id", how="left")
    # AA scores are the best variant; a model with any reasoning-mode variant on AA is scored in reasoning mode
    aa = pd.read_parquet(B / "aa_models.parquet")
    aa = aa[aa.model_id.notna()]
    sib = aa.name.str.contains(r"\(non-reasoning\)", case=False)
    rs = (aa.assign(r=aa.is_reasoning | aa.model_id.isin(aa[sib].model_id)).groupby("model_id").r.max())
    w["aa_reasoning"] = w.model_id.map(rs).astype(float)
    w.to_parquet(OUT / "wide.parquet")
    print("models", len(f), "| D known", int(f.D.notna().sum()), f.D_src.value_counts().to_dict())
    print("targets", t.target.nunique(), "rows", len(t))
    print(t.groupby("target").model_id.nunique().sort_values(ascending=False).head(30).to_string())


if __name__ == "__main__":
    main()
