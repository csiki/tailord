"""Deep-dive EDA: architecture trends, benchmark structure, scaling, MoE / shape / data / time effects, post-training,
controlled data-recipe curves (DataDecide), throughput rules. Writes analysis/fig/*.png + analysis/eda_stats.json."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402

warnings.filterwarnings("ignore")
A = Path(__file__).resolve().parent
B = A.parent / "build"
FIG = A / "fig"
FIG.mkdir(exist_ok=True)
S = {}
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": .3})

w = pd.read_parquet(A / "data/wide.parquet")
OLL2 = ["oll2_mmlu_pro", "oll2_bbh", "oll2_gpqa", "oll2_math_l5", "oll2_musr", "oll2_ifeval"]
OLL1 = ["oll1_mmlu", "oll1_arc_c", "oll1_hellaswag", "oll1_winogrande", "oll1_gsm8k", "oll1_truthfulqa_mc2"]


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png")
    plt.close()


# ---------------------------------------------------------------- 1. architecture trends over time
def arch_trends():
    d = w[w.year.between(2019, 2026.99) & ~w.is_finetune].copy()
    d["yr"] = d.year.astype(int)
    agg = d.groupby("yr").agg(n=("model_id", "size"), logN=("logN_total", "median"), moe=("is_moe", "mean"), hybrid=("hybrid", "mean"),
                              gqa=("gqa_ratio", "median"), vocab=("vocab", "median"), ctx=("log_context", "median"),
                              aspect=("aspect", "median"), head_dim=("head_dim", "median"), ffn=("ffn_ratio", "median"),
                              qk_norm=("qk_norm", "mean"), mla=("mla", "mean"), tied=("tied", "mean"), glu=("glu_act", "mean"),
                              tpp=("log_tpp", "median"), sparsity=("log_sparsity", lambda x: np.nanmedian(x[x > 0.3]) if (x > 0.3).any() else np.nan))
    S["arch_trends"] = agg.round(3).reset_index().to_dict("records")
    cols = [("moe", "MoE share"), ("hybrid", "hybrid/linear-mixer share"), ("gqa", "median q/kv heads"), ("vocab", "median vocab"),
            ("ctx", "median log2 context"), ("aspect", "median d_model / layers"), ("ffn", "median d_ff / d_model (dense)"),
            ("qk_norm", "QK-norm share"), ("mla", "MLA share"), ("tied", "tied-embedding share"), ("tpp", "median log10 tokens/param"),
            ("sparsity", "median log2(total/active), MoE")]
    fig, ax = plt.subplots(3, 4, figsize=(13, 8))
    for a, (c, t) in zip(ax.flat, cols):
        a.plot(agg.index, agg[c], "o-")
        a.set_title(t)
    fig.suptitle(f"Architecture trends by release year (base checkpoints, n={len(d)})")
    save("01_arch_trends")


# ---------------------------------------------------------------- 2. benchmark structure
def bench_structure():
    for name, cols in (("oll2", OLL2), ("oll1", OLL1)):
        d = w[cols].dropna()
        c = d.corr(method="spearman")
        ev = np.linalg.eigvalsh(np.corrcoef(d.values.T))[::-1]
        S[f"{name}_corr"] = c.round(3).to_dict()
        S[f"{name}_pca_var"] = (ev / ev.sum()).round(3).tolist()
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(c.values, vmin=0, vmax=1, cmap="viridis")
        lab = [x.split("_", 1)[1] for x in cols]
        ax.set_xticks(range(len(cols)), lab, rotation=45)
        ax.set_yticks(range(len(cols)), lab)
        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if c.values[i, j] < .6 else "k")
        plt.colorbar(im)
        ax.set_title(f"{name.upper()} Spearman (n={len(d)}); PC1 = {ev[0] / ev.sum():.0%}")
        save(f"02_corr_{name}")


# ---------------------------------------------------------------- 3. scaling + time
def sigm(x, lo, hi, k, x0):
    return lo + (hi - lo) / (1 + np.exp(-k * (x - x0)))


def scaling():
    base = w[(w.kind == "base") & ~w.is_finetune]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    res = {}
    for a, t in zip(ax.flat, OLL2):
        d = base[[t, "logN_active", "year"]].dropna()
        sc = a.scatter(d.logN_active, d[t], c=d.year, cmap="plasma", s=12, vmin=2021, vmax=2025.3)
        # linear model: score ~ logN + year  (in the observed range most benchmarks are near-linear in logN)
        X = np.c_[np.ones(len(d)), d.logN_active, d.year - 2024]
        beta, *_ = np.linalg.lstsq(X, d[t].values, rcond=None)
        pred = X @ beta
        r2 = 1 - ((d[t] - pred) ** 2).sum() / ((d[t] - d[t].mean()) ** 2).sum()
        rho = stats.spearmanr(d.logN_active, d[t]).correlation
        res[t] = dict(n=len(d), per_decade_N=beta[1], per_year=beta[2], r2=r2, spearman_logN=rho,
                      years_equiv_one_decade=beta[1] / beta[2] if beta[2] > 0 else None)
        xs = np.linspace(d.logN_active.min(), d.logN_active.max(), 50)
        for yr, col in ((2022, "tab:blue"), (2024.5, "tab:red")):
            a.plot(xs, beta[0] + beta[1] * xs + beta[2] * (yr - 2024), color=col, lw=1.5, label=f"fit @ {yr}")
        a.set_title(f"{t}: +{beta[1]:.1f}/decade N, +{beta[2]:.1f}/yr, R²={r2:.2f}")
        a.set_xlabel("log10 non-emb active params")
        a.legend(fontsize=7)
    plt.colorbar(sc, ax=ax, label="year")
    fig.suptitle("OLL v2, base models: score (baseline-normalized) vs size, colored by release year")
    plt.savefig(FIG / "03_scaling_oll2_base.png")
    plt.close()
    S["scaling_oll2_base"] = res
    # pooled MMLU across eras: sigmoid in logN with year shift
    d = w[["pool_mmlu", "logN_active", "year", "kind"]].dropna()
    d = d[d.kind == "base"]
    X = np.c_[np.ones(len(d)), d.logN_active, d.year - 2023]
    beta, *_ = np.linalg.lstsq(X, d.pool_mmlu.values, rcond=None)
    S["pool_mmlu_base_linear"] = dict(n=len(d), per_decade_N=beta[1], per_year=beta[2])
    fig, a = plt.subplots(figsize=(6.5, 4.5))
    sc = a.scatter(d.logN_active, d.pool_mmlu, c=d.year, cmap="plasma", s=12)
    a.axhline(25, ls=":", c="gray")
    a.set_xlabel("log10 non-emb active params")
    a.set_ylabel("MMLU (pooled sources)")
    plt.colorbar(sc, label="year")
    a.set_title(f"MMLU, base models (n={len(d)}): +{beta[1]:.1f}/decade, +{beta[2]:.1f}/yr")
    save("04_mmlu_pooled")


# ---------------------------------------------------------------- 4. time as a compute multiplier
def time_multiplier():
    """Within OLL v2 base: fit score ~ logN + year per benchmark; year/logN coefficient ratio = decades of N per year."""
    out = {}
    for t, r in S["scaling_oll2_base"].items():
        if r["per_decade_N"] > 0:
            dec = r["per_year"] / r["per_decade_N"]
            out[t] = dict(decades_N_per_year=dec, N_multiplier_per_year=10 ** dec)
    S["time_as_N_multiplier"] = out


# ---------------------------------------------------------------- 5. tokens / param
def tokens_effect():
    base = w[(w.kind == "base") & ~w.is_finetune & w.logD.notna()]
    out = {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, t in zip(ax, ["oll2_mmlu_pro", "oll2_bbh", "pool_mmlu"]):
        d = base[[t, "logN_active", "logD", "year", "log_tpp"]].dropna()
        if len(d) < 15:
            continue
        X1 = np.c_[np.ones(len(d)), d.logN_active, d.year]
        X2 = np.c_[X1, d.logD]
        b1, *_ = np.linalg.lstsq(X1, d[t], rcond=None)
        b2, *_ = np.linalg.lstsq(X2, d[t], rcond=None)
        r1 = d[t] - X1 @ b1
        rss1, rss2 = (r1 ** 2).sum(), ((d[t] - X2 @ b2) ** 2).sum()
        X3 = np.c_[np.ones(len(d)), d.logN_active, d.logD]
        b3, *_ = np.linalg.lstsq(X3, d[t], rcond=None)
        out[t] = dict(n=len(d), coef_logD_given_N_year=b2[3], coef_logN_given_D_year=b2[1], coef_year_given_ND=b2[2],
                      partial_r2_logD=1 - rss2 / rss1, noyear_coef_logN=b3[1], noyear_coef_logD=b3[2],
                      D_over_N_weight=b3[2] / (b3[1] + b3[2]))
        a.scatter(d.log_tpp, r1, s=12, c=d.year, cmap="plasma")
        a.set_xlabel("log10 tokens / param")
        a.set_ylabel("residual of score ~ logN + year")
        a.set_title(f"{t} (n={len(d)}): +{b2[3]:.1f} per decade D")
    S["tokens_effect"] = out
    save("05_tokens_residual")


# ---------------------------------------------------------------- 6. MoE: effective parameter count
def moe_alpha():
    """score ~ a + b*log10(N_act^α · N_tot^(1-α)) + c*year ; grid α. α=1 -> active params explain it, α=0 -> total."""
    out = {}
    targets = ["pool_mmlu", "pool_mmlu_pro", "oll2_mmlu_pro", "oll2_bbh", "oll2_math_l5", "oll2_gpqa", "aa_gpqa_diamond",
               "aa_hle", "aa_aa_intelligence_index", "aa_scicode", "aa_ifbench", "aa_aa_lcr", "aa_tau2_bench_telecom",
               "aa_terminal_bench_hard", "aa_aa_omniscience_accuracy", "aa_critpt"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for t in targets:
        if t not in w:
            continue
        d = w[[t, "logN_active", "logN_total", "year", "is_moe"]].dropna()
        if d.is_moe.sum() < 4 or len(d) < 20:
            continue
        al = np.linspace(0, 1, 41)
        sse = []
        for a_ in al:
            x = a_ * d.logN_active + (1 - a_) * d.logN_total
            X = np.c_[np.ones(len(d)), x, d.year]
            b, *_ = np.linalg.lstsq(X, d[t], rcond=None)
            sse.append(((d[t] - X @ b) ** 2).sum())
        sse = np.array(sse)
        best = al[sse.argmin()]
        # bootstrap CI of α
        bs = []
        rng = np.random.default_rng(0)
        for _ in range(200):
            dd = d.iloc[rng.integers(0, len(d), len(d))]
            s2 = []
            for a_ in al:
                x = a_ * dd.logN_active + (1 - a_) * dd.logN_total
                X = np.c_[np.ones(len(dd)), x, dd.year]
                b, *_ = np.linalg.lstsq(X, dd[t], rcond=None)
                s2.append(((dd[t] - X @ b) ** 2).sum())
            bs.append(al[int(np.argmin(s2))])
        out[t] = dict(n=len(d), n_moe=int(d.is_moe.sum()), alpha_active=best, ci90=[float(np.quantile(bs, .05)), float(np.quantile(bs, .95))])
        ax.plot(al, (sse - sse.min()) / sse.min(), label=f"{t} α={best:.2f}")
    ax.set_xlabel("α  (N_eff = N_active^α · N_total^(1-α))")
    ax.set_ylabel("relative SSE increase")
    ax.set_ylim(0, .5)
    ax.legend(fontsize=6)
    ax.set_title("Which parameter count explains scores? (MoE + dense pooled)")
    save("06_moe_alpha")
    S["moe_alpha"] = out


# ---------------------------------------------------------------- 7. shape & component residual effects
SHAPE = ["log_aspect", "log_gqa", "log_vocab", "tied", "ffn_ratio", "head_dim", "hybrid", "qk_norm", "is_moe", "mla", "glu_act",
         "emb_frac", "log_context", "log_rope_theta", "multimodal"]


def shape_effects():
    out = {}
    for t in ["oll2_mmlu_pro", "oll2_bbh", "oll2_math_l5", "oll2_ifeval", "pool_mmlu", "pool_mmlu_pro"]:
        d = w[(w.kind == "base") & ~w.is_finetune][[t, "logN_active", "logN_total", "year"] + SHAPE].copy()
        d = d[d[t].notna() & d.logN_active.notna() & d.year.notna()]
        X0 = np.c_[np.ones(len(d)), d.logN_active, d.logN_total, d.year]
        b0, *_ = np.linalg.lstsq(X0, d[t], rcond=None)
        r = d[t] - X0 @ b0
        res = {}
        for f in SHAPE:
            x = d[f]
            ok = x.notna() & np.isfinite(x)
            if ok.sum() < 30 or x[ok].std() == 0:
                continue
            # partial: regress feature on controls too
            xr = x[ok] - np.c_[np.ones(ok.sum()), d.logN_active[ok], d.logN_total[ok], d.year[ok]] @ np.linalg.lstsq(
                np.c_[np.ones(ok.sum()), d.logN_active[ok], d.logN_total[ok], d.year[ok]], x[ok], rcond=None)[0]
            if xr.std() < 1e-9:
                continue
            rho = stats.spearmanr(xr, r[ok])
            slope = np.polyfit(xr, r[ok], 1)[0]
            res[f] = dict(n=int(ok.sum()), partial_spearman=rho.correlation, p=rho.pvalue, slope_per_unit=slope, sd_feature=float(xr.std()),
                          effect_per_sd=slope * xr.std())
        out[t] = res
    S["shape_partial"] = out
    # heatmap of partial spearman
    ts = list(out)
    M = np.array([[out[t].get(f, {}).get("partial_spearman", np.nan) for f in SHAPE] for t in ts])
    P = np.array([[out[t].get(f, {}).get("p", 1) for f in SHAPE] for t in ts])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-.4, vmax=.4)
    ax.set_xticks(range(len(SHAPE)), SHAPE, rotation=45, ha="right")
    ax.set_yticks(range(len(ts)), ts)
    for i in range(len(ts)):
        for j in range(len(SHAPE)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}{'*' if P[i, j] < .01 else ''}", ha="center", va="center", fontsize=6.5)
    plt.colorbar(im)
    ax.set_title("Partial Spearman of residual (score ~ logN_act + logN_tot + year) vs feature; * p<0.01; base models")
    save("07_shape_partial")


# ---------------------------------------------------------------- 8. post-training deltas (instruct - base, same weights lineage)
def posttrain_delta():
    idx = w.set_index("model_id")
    rows = []
    for r in w[(w.kind.isin(["instruct", "reasoning"])) & w.base_model.notna()].itertuples():
        if r.base_model in idx.index and idx.loc[r.base_model, "kind"] == "base":
            b = idx.loc[r.base_model]
            for t in OLL2:
                if pd.notna(getattr(r, t)) and pd.notna(b[t]):
                    rows.append(dict(pair=r.model_id, base=r.base_model, target=t, delta=getattr(r, t) - b[t], logN=b.logN_active))
    d = pd.DataFrame(rows)
    if d.empty:
        return
    agg = d.groupby("target").delta.agg(["count", "median", "mean", "std"]).round(2)
    S["posttrain_delta_oll2"] = agg.to_dict("index")
    # does the post-training gain shrink/grow with size?
    S["posttrain_delta_vs_logN"] = {t: stats.spearmanr(g.logN, g.delta).correlation for t, g in d.groupby("target") if len(g) > 8}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([d[d.target == t].delta for t in OLL2], labels=[t[5:] for t in OLL2])
    ax.axhline(0, c="k", lw=.8)
    ax.set_title(f"Instruct − base on OLL v2 (same lineage pairs, n={d.pair.nunique()})")
    save("08_posttrain_delta")


# ---------------------------------------------------------------- 9. DataDecide: data recipe vs size (controlled)
def datadecide():
    c = pd.read_parquet(B / "curves.parquet", columns=["run", "setting", "step", "task", "metric", "value", "origin"])
    c = c[(c.origin == "datadecide") & (c.metric == "primary_metric")]
    c[["corpus", "size", "chin"]] = c.setting.str.split("|", expand=True)
    last = c.sort_values("step").groupby(["run", "task"]).tail(1)
    # average seeds -> (corpus, size, task)
    g = last.groupby(["corpus", "size", "task"]).value.mean().reset_index()
    g["N"] = g["size"].str.replace("M", "e6").str.replace("B", "e9").astype(float)
    g["logN"] = np.log10(g.N)
    avg = g.groupby(["corpus", "size", "logN", "N"]).value.mean().reset_index()  # macro over tasks
    # variance decomposition at fixed size: corpus spread vs size step
    out = {}
    for s, d in avg.groupby("size"):
        out[s] = dict(corpus_range=float(d.value.max() - d.value.min()), corpus_sd=float(d.value.std()), n=len(d))
    sl = np.polyfit(avg.logN, avg.value, 1)[0]
    big = avg[avg.N >= 3e8]
    spread = big.groupby("size").value.agg(lambda x: x.max() - x.min()).mean()
    S["datadecide"] = dict(per_size=out, slope_per_decade_N=float(sl), mean_corpus_range_ge300M=float(spread),
                           corpus_range_in_decades_of_N=float(spread / sl),
                           best_corpus_1B=avg[avg["size"] == "1B"].sort_values("value", ascending=False).head(5)[["corpus", "value"]].values.tolist(),
                           worst_corpus_1B=avg[avg["size"] == "1B"].sort_values("value").head(3)[["corpus", "value"]].values.tolist())
    fig, ax = plt.subplots(figsize=(8, 5))
    for corp, d in avg.groupby("corpus"):
        d = d.sort_values("logN")
        ax.plot(d.logN, d.value, "-", lw=1, alpha=.7, label=corp if corp in dict(S["datadecide"]["best_corpus_1B"] + S["datadecide"]["worst_corpus_1B"]) else None)
    ax.set_xlabel("log10 params")
    ax.set_ylabel("OLMES macro primary metric (final ckpt)")
    ax.set_title(f"DataDecide: 25 corpora x 14 sizes. Corpus spread at >=300M ≈ {spread:.3f} = {spread / sl:.2f} decades of N")
    ax.legend(fontsize=6)
    save("09_datadecide")


# ---------------------------------------------------------------- 10. throughput rules
def throughput():
    t = pd.read_parquet(B / "throughput.parquet")
    e = pd.read_parquet(B / "aa_models.parquet")
    out = {}
    # AA: hosted median tok/s vs active params (open-weight matched models)
    d = e[e.model_id.notna() & e.tok_s.notna()].merge(w[["model_id", "N_active", "N_total", "is_moe", "hybrid"]], on="model_id")
    if len(d) > 8:
        b = np.polyfit(np.log10(d.N_active), np.log10(d.tok_s), 1)
        b2 = np.polyfit(np.log10(d.N_total), np.log10(d.tok_s), 1)
        out["aa_api_tok_s_vs_active"] = dict(n=len(d), slope=b[0], spearman=stats.spearmanr(d.N_active, d.tok_s).correlation,
                                             spearman_total=stats.spearmanr(d.N_total, d.tok_s).correlation, slope_total=b2[0])
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(d.N_active, d.tok_s, c=d.is_moe, cmap="coolwarm", s=18)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("non-emb active params")
        ax.set_ylabel("AA median output tok/s")
        ax.set_title(f"Hosted API speed vs active params (n={len(d)}), slope {b[0]:.2f}")
        save("10_api_speed")
    # MLPerf: per-accelerator tok/s on llama2-70b offline, by chip
    m = t[(t.source_kind == "mlperf") & t.test.str.contains("Offline")].copy()
    if len(m):
        ex = m.extra.map(json.loads)
        m["per_acc"] = ex.map(lambda x: x.get("tok_s_per_accel"))
        m["bm"] = ex.map(lambda x: x.get("benchmark_model"))
        g = m[m.bm == "llama2-70b-99.9"].groupby("chip").per_acc.max().sort_values(ascending=False)
        out["mlperf_llama2_70b_offline_tok_s_per_accel_top"] = g.head(12).round(0).to_dict()
        g2 = m[m.bm == "llama3.1-8b"].groupby("chip").per_acc.max().sort_values(ascending=False)
        out["mlperf_llama31_8b_offline_tok_s_per_accel_top"] = g2.head(12).round(0).to_dict()
        common = sorted(set(g.index) & set(g2.index))
        if common:
            out["mlperf_8b_over_70b_ratio"] = {c: round(g2[c] / g[c], 2) for c in common}
    S["throughput"] = out


# ---------------------------------------------------------------- 11. frontier (AA): what predicts the index
def frontier():
    d = w[w.aa_aa_intelligence_index.notna()] if "aa_aa_intelligence_index" in w else pd.DataFrame()
    a = pd.read_parquet(B / "aa_models.parquet")
    a = a[a.model_id.notna()].merge(w[["model_id", "logN_total", "logN_active", "is_moe", "hybrid", "year", "mla", "log_sparsity"]], on="model_id")
    a = a[a.intelligence_index.notna()]
    out = dict(n=len(a))
    if len(a) > 8:
        for f in ["logN_total", "logN_active", "year", "log_sparsity"]:
            out[f"spearman_{f}"] = stats.spearmanr(a[f], a.intelligence_index).correlation
        X = np.c_[np.ones(len(a)), a.logN_total, a.logN_active, a.year, a.is_reasoning.astype(float)]
        b, *_ = np.linalg.lstsq(X, a.intelligence_index, rcond=None)
        out["linear"] = dict(zip(["c", "logN_total", "logN_active", "year", "reasoning"], np.round(b, 2)))
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        sc = ax.scatter(a.logN_total, a.intelligence_index, c=a.year, cmap="plasma", s=20, marker="o")
        for r in a.itertuples():
            if r.intelligence_index > 40 or r.logN_total > 11.6:
                ax.annotate(r.name[:22], (r.logN_total, r.intelligence_index), fontsize=5)
        plt.colorbar(sc, label="year")
        ax.set_xlabel("log10 total non-emb params")
        ax.set_ylabel("AA intelligence index (best variant)")
        ax.set_title(f"Open-weight frontier (n={len(a)})")
        save("11_aa_frontier")
    S["frontier_aa"] = out


if __name__ == "__main__":
    for fn in (arch_trends, bench_structure, scaling, time_multiplier, tokens_effect, moe_alpha, shape_effects, posttrain_delta,
               datadecide, throughput, frontier):
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAIL", fn.__name__, ex)
    (A / "eda_stats.json").write_text(json.dumps(S, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
