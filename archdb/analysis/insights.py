"""Exchange rates: what is an architecture choice worth in units of parameters?
Fit the linear-latent IRT (shared capability g across 8 targets) on non-collinear features, bootstrap by org (clusters).
Exchange rate of feature f = (dg per unit f) / (dg per decade of dense N)  ->  decades of N  ->  N multiplier 10^x.
Output: analysis/data/exchange_rates.csv + fig/12_exchange_rates.png"""
import sys, json
import numpy as np, pandas as pd, torch
from pathlib import Path
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A))
import models as M
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

INS = ["logN_active", "logN_total", "yr", "logD_imp", "D_missing", "k_instruct", "k_reasoning", "finetune",
       "emb_frac", "log_aspect", "log_gqa", "head_dim", "ffn_ratio", "log_vocab", "tied", "log_context", "log_rope_theta",
       "frac_local", "hybrid", "is_moe", "mla", "qk_norm", "mtp", "glu_act", "multimodal"]
UNIT = {  # (delta in feature units, human label)
    "logD_imp": (1.0, "10x training tokens"), "yr": (1.0, "+1 year (recipe progress)"), "k_instruct": (1, "instruct-tuned (vs base)"),
    "k_reasoning": (1, "reasoning-tuned (vs base)"), "finetune": (1, "community fine-tune/merge"), "emb_frac": (0.1, "+10 pt embedding share"),
    "log_aspect": (-1.0, "2x deeper at same N (halve d_model/layers)"), "log_gqa": (1.0, "2x q/kv head ratio"),
    "head_dim": (64, "+64 head_dim"), "ffn_ratio": (1.0, "+1 d_ff/d_model"), "log_vocab": (1.0, "2x vocab"), "tied": (1, "tied embeddings"),
    "log_context": (1.0, "2x trained context"), "log_rope_theta": (1.0, "10x RoPE theta"), "frac_local": (0.5, "+50% sliding-window layers"),
    "hybrid": (1, "hybrid linear/SSM mixer"), "is_moe": (1, "MoE flag (beyond param counts)"), "mla": (1, "MLA attention"),
    "qk_norm": (1, "QK-norm"), "mtp": (1, "MTP head"), "glu_act": (1, "GLU-family activation"), "multimodal": (1, "multimodal checkpoint"),
}


def fit_rates(d, Y, seed):
    m = M.IRT(INS, l2=1e-3, year_mode="clip", seed=seed, epochs=1500).fit(d, Y)
    w = m.f.weight.detach().numpy()[0] / m.pp.sd  # dg per raw unit
    wi = dict(zip(INS, w))
    dec = wi["logN_active"] + wi["logN_total"]  # +1 decade dense N (active = total)
    out = {"g_per_decade_dense": dec, "moe_alpha_active": wi["logN_active"] / dec}
    for f, (u, lab) in UNIT.items():
        out[f] = wi[f] * u / dec  # decades of dense-N equivalent
    return out


w = M.load()
Y = w[M.TARGETS].values.astype(float)
full = fit_rates(w, Y, 0)
orgs = w.org.fillna("?").values
uo = np.unique(orgs)
rng = np.random.default_rng(0)
boots = []
for b in range(60):
    pick = rng.choice(uo, len(uo), replace=True)
    idx = np.concatenate([np.where(orgs == o)[0] for o in pick])
    boots.append(fit_rates(w.iloc[idx].reset_index(drop=True), Y[idx], b))
bt = pd.DataFrame(boots)
rows = []
for k in ["moe_alpha_active"] + list(UNIT):
    lo, hi = bt[k].quantile([.05, .95])
    rows.append(dict(feature=k, label=UNIT.get(k, (None, "MoE: share of N_active in N_eff"))[1], decades_N=full[k], ci_lo=lo, ci_hi=hi,
                     N_multiplier=10 ** full[k] if k != "moe_alpha_active" else None,
                     sig=bool(lo > 0 or hi < 0) if k != "moe_alpha_active" else None))
r = pd.DataFrame(rows)
r.to_csv(A / "data/exchange_rates.csv", index=False)
pd.set_option("display.width", 200)
print(r.round(3).to_string(index=False))
# figure: dot + 90% CI, in N-multiplier (log axis), arch features only
arch = r[~r.feature.isin(["moe_alpha_active", "yr", "k_instruct", "k_reasoning", "finetune"])].sort_values("decades_N")
fig, ax = plt.subplots(figsize=(7.5, 6))
y = np.arange(len(arch))
col = np.where(arch.sig, "#1f5fa8", "#9aa3ad")
ax.hlines(y, 10 ** arch.ci_lo, 10 ** arch.ci_hi, color=col, lw=2)
ax.scatter(10 ** arch.decades_N, y, color=col, s=28, zorder=3)
ax.axvline(1, color="k", lw=.8)
ax.set_xscale("log")
ax.set_yticks(y, arch.label)
ax.set_xlabel("equivalent multiplier on parameter count (90% org-bootstrap CI)")
ax.set_title("What an architecture / data choice is worth, in parameters\n(shared latent capability over 8 benchmarks; blue = CI excludes 1)")
plt.tight_layout(); plt.savefig(A / "fig/12_exchange_rates.png"); plt.close()
