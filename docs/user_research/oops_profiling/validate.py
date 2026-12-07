"""Blind validation against modern llama.cpp on an RTX 3090 (82 SM, 936 GB/s), flash-attn on,
f16 KV (hardware-corner.net RTX 3090 benchmark table).
Fit ONE parameter (per-kernel overhead, CUDA-graph era) on Qwen3-8B @4k; predict the other 11 cells.
"""
import math
from hw import variant
from arch import Op, forward_ops
from models import QWEN3_8B, QWEN3_30B_A3B, GPT_OSS_20B
from sim import simulate

REAL = {  # model -> {ctx: tok/s}
    "Qwen3-8B": {4096: 115.3, 16384: 87.5, 32768: 67.9, 65536: 46.6, 131072: 28.1},
    "Qwen3-30B-A3B": {4096: 153.6, 16384: 113.8, 32768: 87.2, 65536: 58.3},
    "gpt-oss-20b": {4096: 147.5, 16384: 128.5, 32768: 112.6, 65536: 89.6, 131072: 62.2},
}
AUX_PER_LAYER = 10   # norms, rope, kv-copy, residual adds, act fns ... (merged/fused in modern builds)

RTX3090 = dict(n_sm=82, dram_peak=936e9)


def kernel_ops(g, gpu):
    ops = forward_ops(g, gpu)
    out, last = [], None
    for op in ops:
        if last is not None and op.layer != last and last < 10**6:
            out += [Op("aux", 0, 0, 0, "cuda", 8, last) for _ in range(AUX_PER_LAYER)]
        if op.name == "router_shared_up" and gpu.moe_aux_kernels:
            out += [Op("moe_aux", 0, 0, 0, "cuda", 8, op.layer) for _ in range(gpu.moe_aux_kernels)]
        out.append(op)
        last = op.layer
    return out


def predict(g, ctx, gpu, mode="kernel"):
    gg = g.copy(ctx=ctx, wbits=5 if g.wbits == 4 and g.name.startswith("Qwen") else g.wbits)
    ops = kernel_ops(gg, gpu) if mode == "kernel" else forward_ops(gg, gpu)
    return 1 / simulate(ops, gpu, mode)["time"]


TRAIN = [("Qwen3-8B", c) for c in REAL["Qwen3-8B"]] + [("Qwen3-30B-A3B", 4096)]


def fit(models):
    """Separable fit: (t_launch, attn_eff) on dense Qwen3-8B; then MoE kernels on 30B-A3B @4k."""
    def err(gpu, cells):
        return sum(((predict(models[n], c, gpu) - REAL[n][c]) / REAL[n][c]) ** 2 for n, c in cells)
    dense = [c for c in TRAIN if c[0] == "Qwen3-8B"]
    best = min(((err(variant(t_launch=tl, attn_eff=ae, **RTX3090), dense), tl, ae)
                for tl in [x * 0.3e-6 for x in range(4, 12)]
                for ae in [x / 20 for x in range(8, 20)]))
    _, tl, ae = best
    best2 = min(((err(variant(t_launch=tl, attn_eff=ae, moe_aux_kernels=mk, **RTX3090),
                      [("Qwen3-30B-A3B", 4096)]), mk) for mk in range(0, 12)))
    return best[0] + best2[0], tl, ae, best2[1]


if __name__ == "__main__":
    models = {"Qwen3-8B": QWEN3_8B, "Qwen3-30B-A3B": QWEN3_30B_A3B, "gpt-oss-20b": GPT_OSS_20B}
    err, tl, ae, mk = fit(models)
    gpu = variant(t_launch=tl, attn_eff=ae, moe_aux_kernels=mk, **RTX3090)
    print(f"fitted on {len(TRAIN)} cells: per-kernel {tl*1e6:.1f} us, attention KV efficiency {ae:.2f}, "
          f"MoE extra kernels/layer {mk}\n")
    print(f"{'model':16s}{'ctx':>8s}{'real':>8s}{'pred':>8s}{'err%':>7s}  set")
    held = []
    for name, g in models.items():
        for ctx, real in REAL[name].items():
            p = predict(g, ctx, gpu)
            err = (p - real) / real * 100
            tag = "train" if (name, ctx) in TRAIN else "HELD-OUT"
            if tag != "train":
                held.append((name, abs(err), p, real))
            print(f"{name:16s}{ctx:8d}{real:8.1f}{p:8.1f}{err:7.1f}  {tag}")
    e = [h[1] for h in held]
    print(f"\nheld-out MAPE {sum(e)/len(e):.1f}% over {len(e)} cells (max {max(e):.1f}%)")
    from scipy.stats import spearmanr
    print("held-out rank correlation (Spearman):", round(spearmanr([h[2] for h in held], [h[3] for h in held])[0], 3))
