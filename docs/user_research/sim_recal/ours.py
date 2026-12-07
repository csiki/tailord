import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math
from dataclasses import replace
import hw, arch, perf, validate
from arch import Genome, forward_ops, mtp_ops, acceptance, memory
from sim import simulate
arch.CHARS_PER_TOKEN[248320] = 4.2; arch.CHARS_PER_TOKEN[73448] = 4.2

Q35 = Genome(name="Qwen3.5-4B", d=2560, n_units=8, r=3, hq=16, hkv=4, hd=256, attn_gate=True,
             hk=16, hv=32, dk=128, E=0, f_dense=9216, vocab=248320, kv_bits=16, state_bf16=False)
MCPM = Genome(name="MiniCPM4.1-8B", d=4096, n_units=32, r=0, hq=32, hkv=2, hd=128, attn_gate=False,
              E=0, f_dense=16384, vocab=73448, kv_bits=16)
REAL = {("Qwen3.5-4B", "Q4_K_M"): {0: 193.1, 4096: 188.1, 32768: 156.1},
        ("Qwen3.5-4B", "Q8_0"): {0: 144.7, 4096: 141.6, 32768: 122.9},
        ("Qwen3.5-4B", "F16"): {0: 92.8, 4096: 91.7, 32768: 83.5},
        ("MiniCPM4.1-8B", "Q4_K_M"): {0: 150.5, 4096: 147.3, 32768: 126.4},
        ("MiniCPM4.1-8B", "Q8_0"): {0: 97.0, 4096: 95.4, 32768: 86.1},
        ("MiniCPM4.1-8B", "F16"): {0: 56.1, 4096: 55.5, 32768: 52.2}}
QB = {"Q4_K_M": (5, 8), "Q8_0": (8, 8), "F16": (16, 16)}

def wbytes_patch():
    # Q8_0 is 8.5 bpw; F16 16; keep their 4.9 for Q4_K_M
    orig = arch.wbytes
    def wb(bits, vq=False, lut=False):
        if bits == 8 and not vq and not lut: return 8.5 / 8
        return orig(bits, vq, lut)
    arch.wbytes = wb

def llama_pred(g, quant, ctx, gpu):
    wb, hb = QB[quant]
    gg = g.copy(ctx=max(ctx, 64) + 64, wbits=wb, head_bits=hb, ctx_max=max(ctx, 64) + 64)
    ops = validate.kernel_ops(gg, gpu)
    return 1 / simulate(ops, gpu, "kernel")["time"]

def mega_pred(g, gpu, ctx, mtp=0, attn_eff=0.8):
    gg = g.copy(ctx=ctx + 64, ctx_max=ctx + 64, wbits=4, head_bits=8, mtp=mtp, draft_vocab=98304 if mtp else 0)
    gm = replace(gpu, attn_eff=attn_eff)
    tv = simulate(forward_ops(gg, gpu, mtp + 1), gm, "mega")["time"]
    td = simulate(mtp_ops(gg, gpu), gm, "mega")["time"] if mtp else 0
    return (mtp * td + tv) / (acceptance(gg) if mtp else 1), tv, td

def table(gpu, label):
    print(f"--- {label}: llama.cpp kernel-mode predictions (t_launch {gpu.t_launch*1e6:.2f} us, attn_eff {gpu.attn_eff}, aux/layer {validate.AUX_PER_LAYER})")
    errs = []
    for (m, q), cells in REAL.items():
        g = Q35 if m.startswith("Qwen") else MCPM
        row = []
        for ctx, real in cells.items():
            p = llama_pred(g, q, ctx, gpu); e = (p - real) / real * 100; errs.append(abs(e))
            row.append(f"{ctx//1024:>2}k {real:6.1f}->{p:6.1f} ({e:+5.1f}%)")
        print(f"{m:14s} {q:7s} " + "  ".join(row))
    print(f"MAPE {sum(errs)/len(errs):.1f}%  max {max(errs):.1f}%")
    return errs

if __name__ == "__main__":
    wbytes_patch()
    G0 = hw.RTX3090TI
    # their validate.fit on RTX 3090 data -> fitted t_launch, attn_eff, moe_aux; port to 3090 Ti
    models = {"Qwen3-8B": validate.QWEN3_8B, "Qwen3-30B-A3B": validate.QWEN3_30B_A3B, "gpt-oss-20b": validate.GPT_OSS_20B}
    err, tl, ae, mk = validate.fit(models)
    print(f"their fit on 3090: t_launch {tl*1e6:.2f} us, attn_eff {ae}, moe_aux {mk}")
    Gfit = replace(G0, t_launch=tl, attn_eff=ae, moe_aux_kernels=mk)
    table(G0, "their hw.py defaults (t_launch 3.0, attn_eff 1.0)")
    table(Gfit, "their validate.py fit ported to 3090 Ti")
    Gm = replace(Gfit, eta_stream=930/1008, cap_sm=52.8e9, clock_hz=2.025e9, cuda_flops=37.35e12, tc_flops_fp32acc=83.85e12)
    table(Gm, "fit + our measured DRAM/compute constants")
    # fast path: their megakernel mode vs our CUDA-graph fast path (int4 linear + int8 head)
    for lab, G in [("their constants", G0), ("measured consts", replace(G0, eta_stream=930/1008, cap_sm=52.8e9, t_sync=0.87e-6, t_task=0.21e-6, clock_hz=2.025e9, cuda_flops=37.35e12, tc_flops_fp32acc=83.85e12)),
                   ("measured, in-situ sync/task", replace(G0, eta_stream=930/1008, cap_sm=52.8e9, t_sync=1.37e-6, t_task=1.1e-6, clock_hz=2.025e9, cuda_flops=37.35e12, tc_flops_fp32acc=83.85e12))]:
        for ctx, real0, real1 in [(0, 291.7, 414.5), (4096, 278.9, 435.8), (32768, 215.3, 355.4)]:
            t0, _, _ = mega_pred(Q35, G, ctx, 0)
            t1, tv, td = mega_pred(Q35, G, ctx, 1)
            print(f"fast path {lab:28s} {ctx//1024:>2}k  noMTP real {real0:6.1f} pred {1/t0:6.1f} ({(1/t0-real0)/real0*100:+5.1f}%)   "
                  f"MTP-1 real {real1:6.1f} pred {1/t1:6.1f} ({(1/t1-real1)/real1*100:+5.1f}%)  [verify {tv*1e6:.0f} us, draft {td*1e6:.0f} us, acc {acceptance(Q35.copy(mtp=1)):.2f}]")
    gg = Q35.copy(wbits=4, head_bits=8)
    print("Qwen3.5-4B int4 weight bytes (their model):", memory(gg, G0)["weights"] / 1e9, "GB; measured 2.596")
