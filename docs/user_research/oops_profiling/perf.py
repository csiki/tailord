"""Throughput of a genome on the GPU: exact (event sim) and fast surrogate (fitted to the sim).

Decode step with MTP depth m:
  m sequential draft passes (MTP block + draft head) + 1 verify pass over n = m+1 tokens
  tokens/step = acceptance(g);  t_token = (m*t_draft + t_verify(n)) / acceptance
Reported throughput is normalised to Qwen-tokenizer tokens (chars/token ratio).
"""
import math, random
from arch import forward_ops, mtp_ops, head_ops, acceptance, CHARS_PER_TOKEN, Genome
from sim import simulate

MEGA_ATTN_EFF = 0.80   # ASSUMED for our own flash-decode at hd>=128 (llama.cpp measured 0.70-0.85)


def _gpu_mega(gpu):
    from dataclasses import replace
    return replace(gpu, attn_eff=MEGA_ATTN_EFF)


# ----------------------------------------------------------------- exact
def step_time_sim(g, gpu, n_tok=1):
    return simulate(forward_ops(g, gpu, n_tok), _gpu_mega(gpu), "mega")["time"]


def token_time_sim(g, gpu):
    t_ver = step_time_sim(g, gpu, g.mtp + 1)
    t_dr = simulate(mtp_ops(g, gpu), _gpu_mega(gpu), "mega")["time"] if g.mtp else 0.0
    return (g.mtp * t_dr + t_ver) / (acceptance(g) * g.batch)


# ----------------------------------------------------------------- surrogate
COEF = dict(k_op=2.2e-6, k_bw=1.0, k_route=0.0)   # refitted by fit_surrogate()


def _ops_time(ops, gpu, coef):
    bw = gpu.eta_stream * gpu.dram_peak
    t = 0.0
    for op in ops:
        nt = min(op.ntiles, gpu.n_sm)
        s = op.s / MEGA_ATTN_EFF if op.name == "attn" else op.s
        b = op.w + s
        t_mem = b / min(bw, nt * gpu.cap_sm) * coef["k_bw"]
        rate = (gpu.tc_per_sm if op.unit == "tc" else gpu.cuda_per_sm) * nt
        t_cmp = op.flops / rate
        t += max(t_mem, t_cmp) + coef["k_op"] + (coef.get("k_route", 0.0) if op.no_pf else 0.0)
    return t


def token_time_fast(g, gpu, coef=None):
    coef = coef or COEF
    t_ver = _ops_time(forward_ops(g, gpu, g.mtp + 1), gpu, coef)
    t_dr = _ops_time(mtp_ops(g, gpu), gpu, coef) if g.mtp else 0.0
    return (g.mtp * t_dr + t_ver) / (acceptance(g) * g.batch)


def tok_per_s(g, gpu, exact=False):
    t = token_time_sim(g, gpu) if exact else token_time_fast(g, gpu)
    return (1 / t) * CHARS_PER_TOKEN[g.vocab] / 4.2


# ----------------------------------------------------------------- genome sampling
SPACE = dict(
    d=[1024, 1536, 2048, 2560, 3072, 4096],
    n_units=list(range(2, 25)),
    r=[0, 1, 2, 3, 4, 5, 7],
    hq=[8, 16, 24, 32], hkv=[1, 2, 4, 8], hd=[128, 256],
    hk=[8, 16, 32], hv_mult=[1, 2], dk=[64, 96, 128, 192, 256],
    E=[0, 64, 128, 256, 512, 1024], K=[4, 6, 8, 10, 12, 16],
    f=[128, 256, 384, 512, 768, 1024, 1536], fs=[0, 256, 512, 1024], fd_mult=[2, 3, 4],
    wbits=[3, 4, 8], head_bits=[4, 8], kv_bits=[8, 16],
    vocab=[32000, 65536, 100352, 151936], mtp=[0, 1, 2, 3], draft_vocab=[0, 32000],
    vq=[False, True], loops=[1, 2, 3, 4], loop_frac=[0.25, 0.5, 1.0], pregate=[False, True],
    reg_state=[False, True], core_mp=[0, 5, 10, 20, 30], core_iters=[1, 2, 4, 8],
    lut=[False, True], engram_B=[0, 5, 10, 25, 50], state_bf16=[False, True],
)


def from_genes(x):
    hv = x["hk"] * x["hv_mult"]
    return Genome(
        name="cand", d=x["d"], n_units=x["n_units"], r=x["r"], hq=x["hq"], hkv=min(x["hkv"], x["hq"]),
        hd=x["hd"], attn_gate=True, hk=x["hk"], hv=hv, dk=x["dk"], E=x["E"], K=min(x["K"], max(1, x["E"])),
        f=x["f"], fs=x["fs"], f_dense=x["fd_mult"] * x["d"], wbits=x["wbits"], head_bits=x["head_bits"],
        kv_bits=x["kv_bits"], vocab=x["vocab"], mtp=x["mtp"], draft_vocab=x["draft_vocab"] if x["mtp"] else 0,
        vq=x.get("vq", False), loops=x.get("loops", 1), loop_frac=x.get("loop_frac", 1.0),
        pregate=x.get("pregate", False), reg_state=x.get("reg_state", False),
        core_mp=x.get("core_mp", 0), core_iters=x.get("core_iters", 1),
        lut=x.get("lut", False), engram_B=x.get("engram_B", 0), state_bf16=x.get("state_bf16", False))


def random_genes(rng):
    return {k: rng.choice(v) for k, v in SPACE.items()}


def fit_surrogate(gpu, n_train=60, n_test=30, seed=0, verbose=True):
    """Fit k_op, k_bw on sim of random genomes; report held-out error."""
    from memo import fits_and_ok
    rng = random.Random(seed)
    data = []
    while len(data) < n_train + n_test:
        x = random_genes(rng)
        g = from_genes(x).copy(mtp=0)
        if not fits_and_ok(g, gpu):
            continue
        if len(forward_ops(g, gpu)) > 700:
            continue
        data.append((g, step_time_sim(g, gpu)))
    tr, te = data[:n_train], data[n_train:]
    # pass 1: fit k_op, k_bw on pre-gated variants (no routing bubble); pass 2: k_route
    tr_pg = [(g.copy(pregate=True), step_time_sim(g.copy(pregate=True), gpu)) for g, _ in tr[:30]]
    best = None
    for ko in [x * 0.1e-6 for x in range(5, 50)]:
        for kb in [0.94 + x * 0.01 for x in range(0, 16)]:
            c = dict(k_op=ko, k_bw=kb)
            c["k_route"] = 0.0
            err = sum(math.log(_ops_time(forward_ops(g, gpu), gpu, c) / t) ** 2 for g, t in tr_pg)
            if best is None or err < best[0]:
                best = (err, c)
    COEF.update(best[1])
    moe = [(g, t) for g, t in tr if g.E and not g.pregate]
    if moe:
        kr = min((sum(math.log(_ops_time(forward_ops(g, gpu), gpu, dict(COEF, k_route=k)) / t) ** 2
                      for g, t in moe), k) for k in [x * 0.25e-6 for x in range(0, 80)])[1]
        COEF["k_route"] = kr
    from scipy.stats import spearmanr
    pred = [_ops_time(forward_ops(g, gpu), gpu, COEF) for g, _ in te]
    real = [t for _, t in te]
    mape = sum(abs(p - r) / r for p, r in zip(pred, real)) / len(te) * 100
    rho = spearmanr(pred, real)[0]
    if verbose:
        print(f"surrogate fit: k_op={COEF['k_op']*1e6:.2f} us/op, k_bw={COEF['k_bw']:.3f}, "
              f"k_route={COEF['k_route']*1e6:.2f} us/MoE layer; "
              f"held-out ({len(te)} archs) MAPE {mape:.1f}%, Spearman {rho:.3f}")
    return COEF, mape, rho
