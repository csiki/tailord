"""Per-round adaptive verify width (Goethe / Strata idea): how well does the MTP drafter's own confidence predict
acceptance, and what does a per-cycle width policy gain over the best fixed k?  (offline, hardware independent)

Data (per parent, greedy T = 0): prompts = q3 val documents (4 domains), the parent's own greedy continuation (HF
generate), the shipped MTP head (scripts/hwopt/q3_mtp.build: parent MTP weights) run as a draft chain of depth K at
every position of the continuation: draft d_j, drafter probability q_j = softmax max, match_j = (d_j == greedy token).
Chain rows of depth j attend causally to depth-j rows of earlier positions (approximation of the runtime's MTP KV
cache of accepted rows; checked against the runtime's measured per-depth acceptance).

Policy simulation (runtime costs from rtmodel, cycle(k) = c0 + k (dd + dv): chain step dd ~ 1/3, verify row dv ~ 2/3 of
the per-draft increment, docs/analysis_2026-11-04.md): rounds start where the previous one ended;
  fixed k              draft k, verify k
  pmin (have)          chain cut when q_j < p (device), verify width fixed at K
  adaptive (new)       chain cut at cumulative prod q < theta_d (device), host picks verify width
                       w = max i with prod_{j<=i} q_j >= theta_v, + host sync per cycle
  oracle               verify exactly the accepted length
Thresholds tuned on half the sequences, reported on the other half.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/hwopt/spec_conf_study.py --parents 0.8B 2B 4B
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
OUT = ROOT / "data/hwopt/acc/conf_study"
PAR = {"0.8B": "models/hf/Qwen3.5-0.8B-Base", "2B": "models/hf/Qwen3.5-2B-Base", "4B": "models/hf/Qwen3.5-4B-Base",
       "9B": "models/hf/Qwen3.5-9B-Base"}
DOMAINS = ("prose", "math", "code", "chat")
K = 6


def collect(parent, n_per=12, prompt=256, gen=384, dev="cuda"):
    import torch
    from transformers import AutoModelForCausalLM
    import q3_mtp
    from oops.model import retrofit as RF
    model = AutoModelForCausalLM.from_pretrained(ROOT / PAR[parent], dtype=torch.bfloat16, device_map={"": dev}).eval()
    head, init = q3_mtp.build(model, PAR[parent])
    head.eval()
    assert init.startswith("parent_mtp"), init
    D = ROOT / "data/hwopt/q3/data"
    rows = []
    for di, d in enumerate(DOMAINS):
        v = np.fromfile(D / f"val_{d}.bin", dtype=np.uint32).reshape(-1, 2049)
        rows += [(di, v[200 + i, :prompt].astype(np.int64)) for i in range(n_per)]   # docs 200.. (not the val-KL ones)
    res = []
    for b in range(0, len(rows), 8):
        batch = rows[b:b + 8]
        ids = torch.tensor(np.stack([r[1] for r in batch]), device=dev)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=gen, do_sample=False, use_cache=True,
                                 attention_mask=torch.ones_like(ids), pad_token_id=0)
            seq = out[:, : prompt + gen]
            tm = RF._tm(model)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = tm(input_ids=seq, use_cache=False).last_hidden_state                  # [B, L, d]
                # depth 1 at position t: (h_t, emb(s_{t+1})) -> predicts s_{t+2}
                L = seq.shape[1]
                hid, nxt = h[:, :-1], seq[:, 1:]
                Q = np.zeros((len(batch), L - 1, K), np.float32)
                M = np.zeros((len(batch), L - 1, K), bool)
                for j in range(K):
                    m = q3_mtp.mtp_forward(model, head, hid, nxt)                        # [B, L-1, d]
                    lg = model.lm_head(m).float()
                    pr = torch.softmax(lg, -1)
                    qv, dj = pr.max(-1)
                    tgt = torch.full_like(dj, -1)
                    tgt[:, : L - 2 - j] = seq[:, 2 + j:]                                   # greedy token at t + 2 + j
                    Q[:, :, j] = qv.cpu().numpy()
                    M[:, :, j] = (dj == tgt).cpu().numpy()
                    hid, nxt = m, dj
                    del lg, pr
        for i, r in enumerate(batch):
            res.append(dict(domain=r[0], q=Q[i, prompt - 1: prompt + gen - K - 2], match=M[i, prompt - 1: prompt + gen - K - 2]))
        print(parent, f"{b + len(batch)}/{len(rows)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def costs(parent):
    import dataclasses
    import qmodel3 as Q
    import rtmodel as rt
    rt.LOOP_KV = "per_loop"
    b = dict(depth=0.0, ffn=1.0, dmodel=1.0, gdn=1.0, moe=(0, 0), vocab=248320, loop=(1, 0.0), k=1)
    Dr, _ = Q.design_of(parent, b)
    cyc = {k: rt.cycle_v2(dataclasses.replace(Dr, k=k))["cycle_us"] for k in range(0, K + 1)}
    per = (cyc[5] - cyc[1]) / 4
    return dict(c0=cyc[1] - per, dd=per / 3, dv=2 * per / 3, plain=cyc[0], cyc=cyc)


def simulate(res, C, policy, host_us=25.0):
    tok = cost = 0.0
    for r in res:
        q, m = r["q"], r["match"]
        acc = np.cumprod(m, axis=1).sum(1)                       # accepted prefix length if all K drafts verified
        cq = np.cumprod(q, axis=1)
        t = 0
        n = len(q)
        while t < n:
            nd, w, host = policy(q[t], cq[t], acc[t])
            a = min(acc[t], w)
            if w == 0:
                c = C["plain"]
            else:
                c = C["c0"] + nd * C["dd"] + w * C["dv"]
            tok += a + 1
            cost += c + (host_us if host else 0.0)
            t += a + 1
    return tok / cost * 1e6


def pol_fixed(k):
    return lambda q, cq, a: (k, k, False)


def pol_pmin(p):
    def f(q, cq, a):
        nd = K
        for j in range(1, K):
            if q[j] < p:
                nd = j
                break
        return nd, K, False                                     # fixed verify width (graph)
    return f


def pol_adapt(td, tv):
    def f(q, cq, a):
        nd = int(max(1, (cq >= td).sum()))
        w = int(min(nd, max(0, (cq >= tv).sum())))
        return nd, w, True
    return f


def pol_oracle(q, cq, a):
    w = int(min(a, K))
    return w + 1 if w < K else K, w, False


def analyse(parent, res):
    C = costs(parent)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(res))
    tr, te = [res[i] for i in idx[::2]], [res[i] for i in idx[1::2]]
    m = np.concatenate([r["match"] for r in res])
    acc_d = [float(np.mean(np.all(m[:, : j + 1], 1)) / max(np.mean(np.all(m[:, :j], 1)) if j else 1.0, 1e-9)) for j in range(K)]
    # calibration: P(match_j | prefix matched, q_j bin)
    q = np.concatenate([r["q"] for r in res])
    pre = np.concatenate([np.ones((len(m), 1), bool), np.cumprod(m, 1)[:, :-1].astype(bool)], 1)
    bins = np.array([0, .2, .4, .6, .8, .9, .95, 1.01])
    cal = {}
    for j in range(K):
        sel = pre[:, j]
        qb = np.digitize(q[sel, j], bins) - 1
        cal[j + 1] = [(f"{bins[i]:.2f}-{bins[i + 1]:.2f}", int((qb == i).sum()), float(m[sel, j][qb == i].mean()) if (qb == i).any() else None)
                      for i in range(len(bins) - 1)]
    out = dict(parent=parent, n_pos=int(len(m)), acc_depth=acc_d, calibration=cal, costs={k: v for k, v in C.items() if k != "cyc"})
    fixed = {k: simulate(te, C, pol_fixed(k)) for k in range(0, K + 1)}
    kb = max(fixed, key=fixed.get)
    best_p = max((simulate(tr, C, pol_pmin(p)), p) for p in (0.05, 0.1, 0.2, 0.3, 0.5))[1]
    grid = [(td, tv) for td in (0.02, 0.05, 0.1, 0.2, 0.3) for tv in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7) if tv >= td]
    best_a = max((simulate(tr, C, pol_adapt(td, tv)), (td, tv)) for td, tv in grid)[1]
    out.update(fixed={k: float(v) for k, v in fixed.items()}, best_fixed_k=kb,
               pmin=dict(p=best_p, tok_s=float(simulate(te, C, pol_pmin(best_p)))),
               adaptive=dict(theta=best_a, tok_s=float(simulate(te, C, pol_adapt(*best_a))),
                             tok_s_no_host=float(simulate(te, C, pol_adapt(*best_a), host_us=0.0))),
               oracle=float(simulate(te, C, pol_oracle)))
    by_dom = {}
    for di, d in enumerate(DOMAINS):
        sub = [r for r in te if r["domain"] == di]
        fk = {k: simulate(sub, C, pol_fixed(k)) for k in range(1, K + 1)}
        by_dom[d] = dict(best_fixed=float(max(fk.values())), k=max(fk, key=fk.get), fixed_global=float(fk[kb]) if kb else None,
                         adaptive=float(simulate(sub, C, pol_adapt(*best_a))))
    out["by_domain"] = by_dom
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", nargs="*", default=["0.8B", "2B", "4B"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    allr = {}
    for p in a.parents:
        f = OUT / f"{p}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            res = list(z["res"])
        else:
            res = collect(p)
            np.savez_compressed(f, res=np.array(res, dtype=object))
        r = analyse(p, res)
        allr[p] = r
        print(f"\n== {p}: {r['n_pos']} positions; acceptance by depth (offline) {np.round(r['acc_depth'], 2).tolist()}")
        print(f"   fixed k: " + " ".join(f"k{k} {v:.0f}" for k, v in r["fixed"].items()) + f"  (best k{r['best_fixed_k']})")
        fb = r["fixed"][r["best_fixed_k"]]
        print(f"   pmin (chain cut, fixed width) p={r['pmin']['p']}: {r['pmin']['tok_s']:.0f} ({(r['pmin']['tok_s'] / fb - 1) * 100:+.1f}%)")
        print(f"   adaptive width theta={r['adaptive']['theta']}: {r['adaptive']['tok_s']:.0f} ({(r['adaptive']['tok_s'] / fb - 1) * 100:+.1f}%), "
              f"no host cost {r['adaptive']['tok_s_no_host']:.0f}")
        print(f"   oracle: {r['oracle']:.0f} ({(r['oracle'] / fb - 1) * 100:+.1f}%)")
        print("   by domain: " + " | ".join(f"{d}: fixed k{v['k']} {v['best_fixed']:.0f}, global-k {v['fixed_global']:.0f}, adaptive {v['adaptive']:.0f}"
                                         for d, v in r["by_domain"].items()))
        print("   calibration depth 1: " + " ".join(f"{b}:{n}:{(v if v is None else round(v, 2))}" for b, n, v in r["calibration"][1]))
        print("   calibration depth 3: " + " ".join(f"{b}:{n}:{(v if v is None else round(v, 2))}" for b, n, v in r["calibration"][3]))
    (OUT / "summary.json").write_text(json.dumps(allr, indent=1, default=float))


if __name__ == "__main__":
    main()
