"""Tests for the OOpS expressivity tool (T0 prior, ArchSpec conversion, DB, anchors, fitter). CPU only."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from oops.expressivity import fit as F
from oops.expressivity import t0
from oops.expressivity.archspec_compat import count_params, hf_to_archspec, load_config, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "expressivity/data"
CFG = DATA / "raw/configs"


def _spec(repo):
    return hf_to_archspec(load_config(CFG / (repo.replace("/", "__") + ".json")))


# ------------------------------------------------------------------ ArchSpec conversion / param counting
@pytest.mark.parametrize("repo,total_b,active_b,tol", [
    ("meta-llama/Llama-3.1-8B", 8.03, 8.03, 0.02),          # incl. embeddings
    ("Qwen/Qwen3-30B-A3B-Base", 30.5, 3.3, 0.05),
    ("deepseek-ai/DeepSeek-V3-Base", 671.0, 37.0, 0.05),
    ("mistralai/Mixtral-8x7B-v0.1", 46.7, 12.9, 0.03),
    ("nvidia/Nemotron-H-8B-Base-8K", 8.1, 8.1, 0.03),
])
def test_param_counts(repo, total_b, active_b, tol):
    s = summarize(_spec(repo))
    tot = (s["n_total_nonemb"] + s["n_embedding"]) / 1e9
    act = (s["n_active_nonemb"] + s["n_embedding"]) / 1e9
    assert abs(tot / total_b - 1) < tol, tot
    assert abs(act / active_b - 1) < max(tol, 0.06), act


def test_hybrid_patterns():
    q = summarize(_spec("Qwen/Qwen3.5-35B-A3B-Base"))
    assert q["frac_global"] == pytest.approx(0.25) and q["linear_types"] == "gdn" and q["is_moe"]
    k = summarize(_spec("moonshotai/Kimi-Linear-48B-A3B-Base"))
    assert k["n_global_attn"] == 7 and "kda" in k["linear_types"]
    n = summarize(_spec("nvidia/Nemotron-H-8B-Base-8K"))
    assert n["n_global_attn"] == 4 and n["n_linear"] == 24
    g = summarize(_spec("google/gemma-3-27b-pt"))
    assert g["frac_local"] > 0.8 and g["swa_window"] == 1024
    l = summarize(_spec("LiquidAI/LFM2-1.2B"))
    assert l["n_conv"] == 10 and l["n_global_attn"] == 6


def test_layer_list_and_summary_inputs_agree():
    spec = {"d_model": 2048, "vocab": 32000, "layers": [
        {"mixer": "attn" if i % 4 == 3 else "gdn", "n_heads": 16, "n_kv_heads": 4, "head_dim": 128,
         "ffn": {"type": "dense", "d_ff": 6144}} for i in range(24)]}
    e1 = t0.predict(spec, train_tokens=1e12)
    s = summarize(spec)
    e2 = t0.predict(s, train_tokens=1e12)
    assert e1["n_eff"] == pytest.approx(e2["n_eff"])
    assert s["frac_global"] == pytest.approx(0.25)


# ------------------------------------------------------------------ T0 behaviour
BASE = {"n_active_nonemb": 3e9, "n_total_nonemb": 3e9, "d_model": 2560, "n_layers": 32, "frac_global": 1.0,
        "train_tokens": 4e12}


def test_monotone_in_N_and_D():
    a = t0.predict(BASE)
    b = t0.predict({**BASE, "n_active_nonemb": 6e9, "n_total_nonemb": 6e9})
    c = t0.predict({**BASE, "train_tokens": 8e12})
    assert b["loss_hat"] < a["loss_hat"] and c["loss_hat"] < a["loss_hat"]
    assert a["loss_ci"][0] < a["loss_hat"] < a["loss_ci"][1]


def test_moe_leverage_bounded():
    moe = {**BASE, "n_total_nonemb": 30e9, "is_moe": True, "moe_act_ratio": 0.1, "moe_granularity": 8}
    e = t0.predict(moe)
    assert 3e9 < e["n_eff"] < 30e9
    finer = t0.predict({**moe, "moe_act_ratio": 0.03, "n_total_nonemb": 100e9})
    assert finer["n_eff"] > e["n_eff"]


def test_hybrid_saturation():
    hyb = {**BASE, "frac_global": 0.25, "frac_linear": 0.75, "linear_types": "gdn"}
    pure = {**BASE, "frac_global": 0.0, "frac_linear": 1.0, "linear_types": "gdn"}
    r15 = {**BASE, "frac_global": 1 / 16, "frac_linear": 15 / 16, "linear_types": "gdn"}
    nh, npure, n15 = (t0.predict(x)["n_eff"] for x in (hyb, pure, r15))
    assert nh > n15 > npure
    assert nh > t0.predict(BASE)["n_eff"]  # matches Qwen3.8 / Kimi Linear anchors


def test_precision_ladder():
    n = [t0.predict({**BASE, "precision_bits": b, "precision_mode": "qat"})["n_eff"] for b in (16, 4, 3, 2, 1.58)]
    assert all(x > y for x, y in zip(n, n[1:]))
    ptq = t0.predict({**BASE, "precision_bits": 4, "precision_mode": "ptq"})["n_eff"]
    assert ptq < n[1]


def test_recall_score_orders():
    full = t0.recall_score(BASE)
    swa = t0.recall_score({**BASE, "frac_global": 0.125, "frac_local": 0.875, "swa_window": 512})
    pure_mamba = t0.recall_score({**BASE, "frac_global": 0.0, "frac_linear": 1.0, "linear_types": "mamba2"})
    hyb = t0.recall_score({**BASE, "frac_global": 0.25, "frac_linear": 0.75, "linear_types": "kda"})
    assert full > hyb > swa > pure_mamba
    assert 0 < pure_mamba < full < 1


def test_ood_flag_unseen_mixer():
    e = t0.predict({**BASE, "frac_global": 0.25, "frac_linear": 0.75, "linear_types": "brand_new_mixer"})
    if t0.default_params().meta.get("envelope"):
        assert any("unseen" in f for f in e["ood"])


# ------------------------------------------------------------------ data files
def test_models_db():
    m = pd.read_parquet(DATA / "models.parquet")
    assert len(m) >= 150
    for c in ["model_id", "lab", "family", "release_date", "n_layers", "d_model", "n_active_nonemb", "n_total_nonemb",
              "vocab", "context", "frac_global", "frac_linear", "moe_experts", "moe_top_k", "moe_shared",
              "train_tokens", "tokens_known", "tokens_source", "config_url", "arch_class"]:
        assert c in m.columns, c
    assert (m.n_active_nonemb <= m.n_total_nonemb * 1.001).all()
    assert m.year.min() <= 2023 and m.year.max() >= 2026
    assert m.lab.nunique() >= 20
    chinese = {"Alibaba", "DeepSeek", "Moonshot", "MiniMax", "Zhipu", "Tencent", "Baidu", "OpenBMB",
               "Shanghai-AI-Lab", "01.AI", "Baichuan", "Xiaomi", "Meituan", "Ant"}
    assert chinese <= set(m.lab)
    assert (m.n_score_rows > 0).sum() >= 150
    for b in ["MMLU", "MMLU-Pro", "GSM8K", "HumanEval", "BBH"]:
        has = m[b].notna()
        assert has.sum() > 40, b
        assert m.loc[has, f"{b}_src"].notna().all()


def test_scores_have_sources():
    s = pd.read_parquet(DATA / "scores.parquet")
    assert len(s) > 3000
    assert s.source_url.notna().all() and s.harness_id.notna().all()
    assert s.value.between(0, 100).all()


def test_anchors_schema():
    anchors = yaml.safe_load(open(DATA / "anchors.yaml"))["anchors"]
    assert len(anchors) >= 15
    axes = {a["axis"] for a in anchors}
    assert {"moe", "mixer", "gate", "precision"} <= axes
    for a in anchors:
        assert a["source"] and a["verified"] in ("primary", "abstract", "secondary")
        for pr in a["pairs"]:
            assert pr[0] in a["arms"] and pr[1] in a["arms"]
    pairs = F.anchor_pairs(anchors, t0.default_params())
    assert sum(pr["target"] is not None for pr in pairs) >= 30


# ------------------------------------------------------------------ fitter
def test_fit_smoke_small():
    m, s = F.load_db()
    sub = m[m.family.isin(["qwen2.5", "llama3", "pythia", "olmo2", "qwen3", "deepseek-v2", "olmoe"])]
    anchors = [a for a in F.load_anchors() if a["axis"] in ("moe", "precision")]
    r = F.fit_two_stage(sub, s, anchors, max_nfev=60)
    assert np.isfinite(r.diagnostics["score_rmse"]) and r.diagnostics["score_rmse"] < 12
    assert set(r.params.links) >= {"MMLU", "GSM8K"}
    e = t0.predict(BASE, params=r.params)
    assert np.isfinite(e["loss_hat"]) and e["n_eff"] > 0


def test_saved_fit_loads_and_reproduces_anchors():
    p = DATA / "t0_fit.json"
    if not p.exists():
        pytest.skip("run scripts/fit_t0.py first")
    params = t0.T0Params.from_json(p)
    pairs = [pr for pr in F.anchor_pairs(F.load_anchors(), params) if pr["use_in_fit"] and not pr["tie"]]
    acc = np.mean([F.pred_pair(pr, params) > 0 for pr in pairs])
    assert acc >= 0.8
