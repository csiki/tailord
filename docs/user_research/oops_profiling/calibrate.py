"""Calibrate the kernel-per-op baseline against real RTX 3090 Ti numbers and sanity-check the
megakernel mode.

Anchors (llama.cpp llama-bench README, RTX 3090 Ti + i9-13900K, build 1275, 2023):
  llama 7B  Q4_0 (3.825e9 B) tg128 = 132.2 tok/s
  llama 13B Q4_0 (7.37e9 B)  tg128 =  82.2 tok/s
"""
import math
from hw import variant, RTX3090TI
from arch import Op, _tiles
from sim import simulate

Q40 = 4.5 / 8  # bytes/weight of Q4_0


def llama_ops(d, L, ffn, vocab, ctx, gpu, kernels_per_layer=25, bpw=Q40):
    ops = []
    for li in range(L):
        mats = [("q", d * d), ("k", d * d), ("v", d * d), ("o", d * d),
                ("gate", d * ffn), ("up", d * ffn), ("down", ffn * d)]
        for name, p in mats:
            ops.append(Op(name, p * bpw, 0, 4 * p, "cuda", _tiles(p * bpw, gpu), li))
        kv = 2 * d * ctx * 2
        ops.append(Op("attn", 0, kv, 4 * d * ctx, "cuda", 32, li))
        for k in range(kernels_per_layer - 8):      # norms, rope, copies, softmax, adds, silu, ...
            ops.append(Op("aux", 0, 0, 0, "cuda", 8, li))
    p = d * vocab
    ops.append(Op("lm_head", p * 6.56 / 8, 0, 4 * p, "cuda", _tiles(p, gpu), L))
    return ops


def run_anchor(gpu, mode="kernel"):
    r7 = simulate(llama_ops(4096, 32, 11008, 32000, 64, gpu), gpu, mode)["time"]
    r13 = simulate(llama_ops(5120, 40, 13824, 32000, 64, gpu), gpu, mode)["time"]
    return 1 / r7, 1 / r13


if __name__ == "__main__":
    target = (132.2, 82.2)
    best = None
    for tl in [x * 0.1e-6 for x in range(10, 80, 2)]:
        g = variant(t_launch=tl)
        a, b = run_anchor(g)
        err = math.sqrt(((a - target[0]) / target[0]) ** 2 + ((b - target[1]) / target[1]) ** 2)
        if best is None or err < best[0]:
            best = (err, tl, a, b)
    err, tl, a, b = best
    print(f"fitted t_launch = {tl*1e6:.2f} us/kernel  ->  7B {a:.1f} tok/s (real 132.2), "
          f"13B {b:.1f} tok/s (real 82.2), rms rel err {err*100:.1f}%")
    g = variant(t_launch=tl)
    m7, m13 = run_anchor(g, "mega")
    print(f"same models as megakernel: 7B {m7:.1f} tok/s, 13B {m13:.1f} tok/s")
    w7 = 3.825e9
    print(f"bandwidth utilisation 7B: kernel {a*w7/1008e9*100:.0f}%  mega {m7*w7/1008e9*100:.0f}%")
