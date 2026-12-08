"""Quality model v3 + robust, buildable search (plan/QUALITY_V3.md §2-4).

A design = parent checkpoint (Qwen3.5 0.8B / 2B / 4B / 9B) + retrofit ops + MTP drafts k, healed for T tokens.
Quality per category c (knowledge, lm, code_ll, math, code; the pilot quick suite):
    ratio_c = parent_c / parent_4B_c  x  prod_ops r_c,op(T),   r = 1 - D0_c,op * h_f(T) + G_c,op(T)
    Q = mean_c ratio_c (4B parent = 1),  q = Q x q_ipm(Qwen3.5-4B) (same scale as the v2 search)
  D0 (zero-shot damage) : logistic in the op's magnitude, fitted per (family, category) on the pilot zero-shot evals
                          (depth, FFN); families without own data borrow FFN's curve with a scale prior (sampled)
  h_f(T) (healing)      : (1 + T/tau)^-alpha; alpha ~ U(0.3, 0.8) (prior, DoE will measure), tau solved per
                          (family, category) from the pilot 8M-token heals
  G (loop gain)         : 0 +- sd(T) at T <= 1B (pilot: loops healed to 1.00 +- 0.01), literature-style growth after
  parent size           : damage x s, s ~ logN(0, 0.3) for parents other than the 4B (unmeasured size dependence)
Monte Carlo (N_MC samples of every uncertain parameter, shared across designs) -> mu, sigma of q, plus eval noise.
Runtime: rtmodel.cycle_v2 (loops = sequential passes over the looped span, per-pass KV), measured bias and sigma by
regime (uncertainty.json), tokens/cycle sigma across checkpoints -> tok/s p10.
Selection: max q_lcb = mu - z sigma  s.t.  tok/s_p10 >= target, per (target, healing budget T, z).

    .venv/bin/python scripts/hwopt/qmodel3.py            # enumerate, select -> data/hwopt/q3/{archive.parquet, picks.json}
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import os
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
OUT = ROOT / "data/hwopt/q3"
CATS = ("knowledge", "lm", "code_ll", "math", "code")
N_MC = 256
BUDGETS = (0, 8e6, 50e6, 200e6, 1e9, 10e9)
SPEEDS = (194, 393, 600, 800)
ZS = (0.0, 1.0, 2.0)

# measured parent scores (E0 anchors, full inner-eval v3 bf16; plan/HWOPT_PILOT.md, data/hwopt/REPORT.md)
PARENTS = {
    "0.8B": dict(path="models/hf/Qwen3.5-0.8B-Base", d=1024, L=24, nq=8, nkv=2, hd=256, nv=16, dff=3584, tied=True,
                 cats=dict(knowledge=0.307, lm=0.620, code_ll=0.386, math=0.450, code=0.169)),
    "2B": dict(path="models/hf/Qwen3.5-2B-Base", d=2048, L=24, nq=8, nkv=2, hd=256, nv=16, dff=6144, tied=True,
               cats=dict(knowledge=0.383, lm=0.566, code_ll=0.345, math=0.657, code=0.264)),
    "4B": dict(path="models/hf/Qwen3.5-4B-Base", d=2560, L=32, nq=16, nkv=4, hd=256, nv=32, dff=9216, tied=True,
               cats=dict(knowledge=0.523, lm=0.520, code_ll=0.312, math=0.825, code=0.404)),
    "9B": dict(path="models/hf/Qwen3.5-9B-Base", d=4096, L=32, nq=16, nkv=4, hd=256, nv=32, dff=12288, tied=False,
               cats=dict(knowledge=0.555, lm=0.501, code_ll=0.298, math=0.863, code=0.473)),
}
LOWER = ("lm", "code_ll")
PARAMS_N = {"0.8B": 0.75e9, "2B": 1.88e9, "4B": 4.21e9, "9B": 9.0e9}
OPS = dict(depth=(0.0, 0.10, 0.25, 0.40), ffn=(1.0, 0.75, 0.5), dmodel=(1.0, 0.875, 0.75), gdn=(1.0, 0.75, 0.5),
           vocab=(248320, 98304, 65536), loop=((1, 0.0), (2, 1 / 3), (2, 1 / 2), (3, 1 / 3), (3, 1 / 2)),
           moe=((0, 0), (8, 2), (8, 4), (16, 2), (16, 4)), k=(0, 1, 2, 3, 5))


def rel(parent):
    b = PARENTS["4B"]["cats"]
    p = PARENTS[parent]["cats"]
    return np.array([b[c] / p[c] if c in LOWER else p[c] / b[c] for c in CATS])


# ------------------------------------------------------------------ calibration from the pilot (uncertainty.json)
def pilot():
    u = json.loads((OUT / "uncertainty.json").read_text())
    return u, {k: np.array([v["ratio"][c] for c in CATS]) for k, v in u["pilot"].items()}


def logistic_fit(us, Ds):
    """D(u) = 1 / (1 + exp(-(u - u0) / s)) through the measured (u, D) points per category (grid search)."""
    best = None
    for u0 in np.linspace(0.0, 0.6, 121):
        for s in np.linspace(0.005, 0.3, 120):
            pred = 1 / (1 + np.exp(-(us - u0) / s))
            e = float(np.sum((pred - Ds) ** 2))
            if best is None or e < best[0]:
                best = (e, u0, s)
    return best[1], best[2]


class Calib:
    def __init__(self, rng):
        u, P = pilot()
        self.unc = u
        # zero-shot damage curves
        dep = [(1 / 32, P["4b_drop17_zs"]), (2 / 32, P["4b_drop17-18_zs"]), (4 / 32, P["4b_drop16-18,20_zs"])]
        ffn = [(1 - 7680 / 9216, P["4b_ffn7680_zs"]), (1 - 6144 / 9216, P["4b_ffn6144_zs"])]
        self.curve = {}
        for fam, pts in (("depth", dep), ("ffn", ffn)):
            us = np.array([p[0] for p in pts])
            self.curve[fam] = [logistic_fit(np.r_[0.0, us], np.r_[0.0, [max(0.0, 1 - min(1.0, p[1][i])) for p in pts]])
                               for i in range(len(CATS))]
        # healing fraction left at 8M tokens, per family and category: D(8M) / D(0)
        def left(zs, h8):
            d0, d8 = 1 - P[zs], 1 - P[h8]
            return np.clip(np.where(d0 > 0.02, d8 / np.maximum(d0, 1e-6), 0.5), 0.02, 1.0)
        self.left8 = dict(depth=np.mean([left("4b_drop17_zs", "4b_drop17_h8m"), left("4b_drop17-18_zs", "4b_drop17-18_h8m")], 0),
                          ffn=left("4b_ffn7680_zs", "4b_ffn7680_h8m"))
        # Monte Carlo samples of the uncertain parameters (shared by all designs: comparable draws)
        self.alpha = {f: rng.uniform(0.3, 0.8, N_MC) for f in ("depth", "ffn", "width", "moe", "vocab")}
        self.borrow = dict(dmodel=rng.lognormal(math.log(1.6), 0.35, N_MC),   # d_model prune: every matrix -> harder than FFN
                           gdn=rng.lognormal(math.log(1.0), 0.4, N_MC),       # GDN value heads vs FFN width, per param fraction
                           moe=rng.lognormal(math.log(0.45), 0.5, N_MC))      # MoE-fication (no params removed) vs FFN prune
        self.size = {p: (np.ones(N_MC) if p == "4B" else rng.lognormal(0.0, 0.3, N_MC)) for p in PARENTS}
        # healing slows with damage size (Minitron / Sheared-LLaMA need ~50-100B tokens for large prunes; our heals are
        # 1-2 layers / 17 % FFN): tau x (u / u_measured)^beta beyond the measured magnitude, beta ~ U(0.5, 2.5)
        self.u_max = dict(depth=4 / 32, ffn=1 - 6144 / 9216)
        self.beta = rng.uniform(0.5, 2.5, N_MC)
        # families without own heal data: extra log-normal factor on tau (sigma 1.0)
        self.tau_x = {f: rng.lognormal(0.0, 1.0, N_MC) for f in ("width", "moe", "vocab")}
        self.loop_g = rng.normal(0.0, 1.0, N_MC)                              # standard-normal draws, scaled by T below
        self.eval_sd = np.array([u["eval_ratio_sd"][c] for c in CATS])
        import q3_heal
        self.heal2 = None if os.environ.get("Q3_PRIOR") else q3_heal.load(N_MC, rng)

    def D0(self, fam, x):
        """Zero-shot damage per category for magnitude x of a family with own data (vector over categories)."""
        return np.array([1 / (1 + math.exp(-(x - u0) / s)) - 1 / (1 + math.exp(u0 / s)) for u0, s in self.curve[fam]]).clip(0, 1)

    def fitted(self, fam, T, u, parent):
        """Healing fraction from the DoE fit (q3_fit.py -> fit.json) when that family is fitted, else None. [N_MC, cats]"""
        F = getattr(self, "_fit", None)
        if F is None:
            f = OUT / "fit.json"
            F = self._fit = json.loads(f.read_text()).get("families", {}) if f.exists() else {}
        fam_f = dict(dmodel="dmodel", gdn="gdn", moe="moe", depth="depth", ffn="ffn").get(fam)
        if fam_f not in F or any(c not in F[fam_f] for c in CATS):
            return None
        import q3_fit
        N = dict(q3_fit.NPAR, **{"9B": 9.0e9})[parent]
        rng = np.random.default_rng(hash((fam, round(u, 3))) % 2**32)
        out = np.empty((N_MC, len(CATS)))
        for j, c in enumerate(CATS):
            p, sd = np.array(F[fam_f][c]["params"]), np.array(F[fam_f][c]["sd"])
            draws = p + rng.standard_normal((N_MC, 4)) * sd
            out[:, j] = [q3_fit.curve(d, max(u, 1e-3), N, T, fam_f) for d in draws]
        return out

    def heal(self, fam, T, u=0.0):
        """Fraction of zero-shot damage left after T tokens: (1 + T/tau)^-alpha, tau from the 8M-token point, slower for
        damage beyond the measured magnitude and for borrowed families. [N_MC, cats]"""
        base = "depth" if fam == "depth" else "ffn"
        a = self.alpha[fam if fam in self.alpha else "width"][:, None]
        l8 = self.left8[base][None, :]
        tau = 8e6 / np.maximum(l8 ** (-1 / a) - 1, 1e-6)
        um = self.u_max.get(fam)
        if um and u > um:
            tau = tau * ((u / um) ** self.beta)[:, None]
        if fam in self.tau_x:
            tau = tau * self.tau_x[fam][:, None]
        return (1 + T / tau) ** (-a)

    def loop_gain(self, K, span, T):
        """Gain over the dense twin (ratio units): ~0 at short heals (pilot), literature-style growth by 10-50B tokens."""
        mu = 0.04 * (K - 1) * span * 2 * (T / (T + 10e9))             # ~ +4 % at K=2 / half span, fully trained
        sd = 0.01 + 0.03 * (K - 1) * span * 2 * (T / (T + 3e9))
        return mu + sd * self.loop_g


def quality(C: Calib, parent, ops, T):
    """[N_MC, cats] category ratios vs the 4B parent."""
    r = np.tile(rel(parent), (N_MC, 1))

    def H(fam, prior_fam, u):          # fitted healing curve (DoE) if available, else the pilot-calibrated prior
        f = C.fitted(fam, T, u, parent)
        return f if f is not None else C.heal(prior_fam, T, u)
    if C.heal2 is not None:                 # healing model v2 fitted on the DoE (q3_heal.py -> heal2.json)
        Lp = PARENTS[parent]["L"]                 # depth at the design's real layer count (3:1 pattern, multiples of 4)
        u_dep = 1 - max(4, int(round(Lp * (1 - ops["depth"]) / 4)) * 4) / Lp if ops["depth"] else 0.0
        parts = [("depth", u_dep, None), ("ffn", 1 - ops["ffn"], None), ("dmodel", 1 - ops["dmodel"], None),
                 ("gdn", 1 - ops["gdn"], None)]
        E, k = ops["moe"]
        if E:
            parts.append(("moe", 1 - k / E, E))
        r *= 1 - C.heal2.damage(parts, T, PARAMS_N[parent])
        return _vocab_loop(C, r, ops, T)
    s = C.size[parent][:, None]
    p = PARENTS[parent]
    dep = ops["depth"]
    if dep:
        r *= 1 - np.clip(s * C.D0("depth", dep)[None, :] * H("depth", "depth", dep), 0, 1)
    ffn = 1 - ops["ffn"]
    if ffn:
        r *= 1 - np.clip(s * C.D0("ffn", ffn)[None, :] * H("ffn", "ffn", ffn), 0, 1)
    dm = 1 - ops["dmodel"]
    if dm:
        r *= 1 - np.clip(s * C.borrow["dmodel"][:, None] * C.D0("ffn", dm)[None, :] * H("dmodel", "width", dm), 0, 1)
    if ops["gdn"] < 1:
        frac = (1 - ops["gdn"]) * 0.35                                  # value heads ~ 35 % of a GDN layer's params
        r *= 1 - np.clip(s * C.borrow["gdn"][:, None] * C.D0("ffn", frac)[None, :] * H("gdn", "width", 1 - ops["gdn"]), 0, 1)
    E, k = ops["moe"]
    if E:
        x = 1 - k / E
        r *= 1 - np.clip(s * C.borrow["moe"][:, None] * C.D0("ffn", x)[None, :] * H("moe", "moe", x), 0, 1)
    return _vocab_loop(C, r, ops, T)


def _vocab_loop(C, r, ops, T):
    v = ops["vocab"]
    if v < 248320 and C.heal2 is not None and C.heal2.H.get("vocab"):  # measured trims (DoE 98k / 64k, 0.8B)
        import q3_heal
        r = r * q3_heal.vocab_ratio(C.heal2.H, v, T, r.shape[0], np.random.default_rng(int(v)))
    elif v < 248320:                                                    # pilot: 96k ~ 1.00, 64k knowledge 0.98 zero-shot
        u, P = pilot()
        d0 = 1 - np.clip(P["4b_vocab64k_zs"] if v <= 65536 else P["4b_vocab96k_zs"], 0, 1)
        r *= 1 - d0[None, :] * C.heal("vocab", T)
    K, span = ops["loop"]
    if K > 1:
        r *= 1 + C.loop_gain(K, span, T)[:, None]
    return r


def design_of(parent, ops):
    """(runtime Design with loops unrolled into sequential layers, VRAM Design with unique layers)."""
    import opmodel as om
    p = PARENTS[parent]
    L = max(4, int(round(p["L"] * (1 - ops["depth"]) / 4)) * 4)        # keep the 3:1 GDN:attention pattern
    d = int(round(p["d"] * ops["dmodel"] / 128)) * 128
    dff = int(round(p["dff"] * ops["ffn"] / 128)) * 128
    nv = max(4, int(p["nv"] * ops["gdn"]))
    E, k = ops["moe"]
    K, span = ops["loop"]
    L_run = L + int(round((K - 1) * span * L)) if K > 1 else L
    base = dict(d=d, k_attn=4, nq=p["nq"], nkv=p["nkv"], hd=p["hd"], nv=nv, dff=dff, vocab=ops["vocab"], tied=p["tied"],
                wbits=8, P=1, K=1, k=ops["k"], b=1)
    if E:
        base.update(E=E, topk=k, de=max(128, dff // E))
    return om.Design(L=L_run, **base), om.Design(L=L, **base)


def runtime(C: Calib, Dr):
    import rtmodel as rt
    c = rt.cycle_v2(Dr)
    u = C.unc["runtime"]
    reg = "step_moe" if Dr.E else "step_dense"
    b, sd = u[reg]["bias"], u[reg]["sd"]
    cyc = c["cycle_us"] / math.exp(b)                                   # measured bias removed
    tp = C.unc["tpc"].get(f"T0.0_k{Dr.k}", {"cv_models": 0.0})["cv_models"] if Dr.k else 0.0
    sig = math.sqrt(sd ** 2 + tp ** 2)
    mu = c["tpc"] / cyc * 1e6
    return dict(tok_s=mu, tok_s_p10=mu * math.exp(-1.2816 * sig), sig_log=sig, cycle_us=cyc, tpc=c["tpc"],
                util_dram=c["util_dram"], power_w=c["power_w"])


# ------------------------------------------------------------------ MTP draft acceptance per retrofit (DoE MTP heads)
_ACCR = None


def acc_ratio(ops):
    """p1(retrofit) / p1(dense control) from the DoE's self-distilled MTP heads at 200M (q3_mtp.py, identical recipe);
    per family interpolated over the magnitude (rho(0) = 1), product over ops; loops / vocab measured ~1."""
    global _ACCR
    if _ACCR is None:
        import glob
        doe = {r["run"]: r for r in json.loads((OUT / "doe.json").read_text())}
        p1 = {}
        for f in glob.glob(str(OUT / "runs/08B_*/ckpt_200M/mtp.json")):
            run = Path(f).parts[-3]
            p1[run] = json.loads(Path(f).read_text())["p1_trained"]["mean"]
        base = p1.get("08B_ctrl")
        tab = {}
        fam = dict(depth_drop="depth", ffn_prune="ffn", dmodel_prune="dmodel", gdn_heads="gdn", moe_fy="moe")
        for run, v in p1.items():
            r = doe.get(run)
            if not base or not r or len(r["ops"]) != 1 or r.get("data_seed") or r["ops"][0]["op"] not in fam:
                continue
            o = r["ops"][0]
            u = o["frac"] if o["op"] == "depth_drop" else (1 - o["k"] / o["E"] if o["op"] == "moe_fy" else 1 - o["keep"])
            tab.setdefault(fam[o["op"]], []).append((u, v / base))
        _ACCR = {f: sorted(v) for f, v in tab.items()}
    rho = 1.0
    E, k = ops["moe"]
    for f, u in (("depth", ops["depth"]), ("ffn", 1 - ops["ffn"]), ("dmodel", 1 - ops["dmodel"]), ("gdn", 1 - ops["gdn"]),
                 ("moe", 1 - k / E if E else 0.0)):
        if u > 0 and f in _ACCR:
            us, rs = zip(*_ACCR[f])
            rho *= float(np.interp(u, (0.0,) + us, (1.0,) + rs))
    return min(rho, 1.0)


def tpc_rho(k, rho):
    """tokens per MTP cycle with the pooled per-depth acceptance curve scaled by rho."""
    import rtmodel as rt
    rt.tokens_per_cycle(1)                                              # loads rt._ACC
    cur = rt._ACC.get(str(float(rt.TEMPERATURE)), {}).get("curve") or [0.71]
    out, c = 1.0, 1.0
    for i in range(k):
        c *= min(1.0, cur[min(i, len(cur) - 1)] * rho)
        out += c
    return out


def enumerate_all(C):
    import opmodel as om
    import rtmodel as rt
    rt.LOOP_KV = "per_loop"
    q4 = om.Q_PARENT
    rows = []
    keys = list(OPS)
    rt_cache = {}
    for parent in PARENTS:
        for combo in itertools.product(*[OPS[k] for k in keys]):
            ops = dict(zip(keys, combo))
            if ops["moe"][0] and ops["ffn"] < 1:
                continue                                                # MoE-fication of an already pruned FFN: skip
            Dr, Dv = design_of(parent, ops)
            vram = Dv.vram()
            if vram > 22.0:
                continue
            rt.ACC_MODEL = parent                                       # per-parent MTP acceptance (pooled for 9B)
            key = dataclasses.astuple(Dr) + (parent,)
            if key not in rt_cache:
                rt_cache[key] = runtime(C, Dr)
            R = dict(rt_cache[key])
            rho = acc_ratio(ops)
            if Dr.k and rho < 1.0:                                      # retrofit lowers draft acceptance
                f = tpc_rho(Dr.k, rho) / tpc_rho(Dr.k, 1.0)
                R.update(tok_s=R["tok_s"] * f, tok_s_p10=R["tok_s_p10"] * f, tpc=R["tpc"] * f)
            R["acc_rho"] = rho
            row = dict(parent=parent, **{f"op_{k}": (str(v) if isinstance(v, tuple) else v) for k, v in ops.items()},
                       L=Dv.L, L_run=Dr.L, d=Dr.d, dff=Dr.dff, nv=Dr.nv, E=Dr.E, topk=Dr.topk, vocab=Dr.vocab, k=Dr.k,
                       vram=vram, **R)
            for T in BUDGETS:
                Q = quality(C, parent, ops, T).mean(1) * q4                 # [N_MC]
                sd = float(np.sqrt(Q.var() + (q4 * C.eval_sd.mean() / math.sqrt(len(CATS))) ** 2))
                row[f"q_{T:g}"] = float(Q.mean())
                row[f"qsd_{T:g}"] = sd
            rows.append(row)
        print(parent, len(rows), "designs so far", flush=True)
    return pd.DataFrame(rows)


def select(A):
    picks = {}
    for T in BUDGETS:
        for z in ZS:
            for s in SPEEDS:
                ok = A[A.tok_s_p10 >= s]
                if ok.empty:
                    continue
                lcb = ok[f"q_{T:g}"] - z * ok[f"qsd_{T:g}"]
                r = ok.loc[lcb.idxmax()]
                picks[f"T{T:g}|z{z:g}|{s}"] = dict(r.to_dict(), lcb=float(lcb.max()))
    return picks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = Calib(np.random.default_rng(0))
    A = enumerate_all(C)
    tag = os.environ.get("Q3_TAG", "")
    A.to_parquet(OUT / f"archive{tag}.parquet")
    picks = select(A)
    (OUT / f"picks{tag}.json").write_text(json.dumps(picks, indent=1, default=float))
    print(f"{len(A)} feasible designs")
    for T in BUDGETS:
        print(f"\nhealing budget {T:.0e} tokens (z = 1):")
        for s in SPEEDS:
            r = picks.get(f"T{T:g}|z1|{s}")
            if r:
                print(f"  >= {s:3d} tok/s: q {r[f'q_{T:g}']:.1f} +- {r[f'qsd_{T:g}']:.1f} (lcb {r['lcb']:.1f}) | {r['parent']} "
                      f"depth {r['op_depth']} ffn {r['op_ffn']} dmodel {r['op_dmodel']} gdn {r['op_gdn']} vocab {r['op_vocab']} "
                      f"loop {r['op_loop']} moe {r['op_moe']} k {r['op_k']} | tok/s {r['tok_s']:.0f} (p10 {r['tok_s_p10']:.0f}) vram {r['vram']:.1f}")


if __name__ == "__main__":
    main()
