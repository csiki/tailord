import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, hw, arch
from scen import designs
from arch import memory, state_bytes, state_resident, acceptance, counts
G = hw.RTX3090TI
for n, g0 in designs().items():
    g = g0.copy(ctx=131072, ctx_max=131072)
    m1 = memory(g, G); m8 = memory(g.copy(batch=8), G)
    c = counts(g)
    print(f"{n:5s} d{g.d} L{g.L} r{g.r} E{g.E} K{g.K} f{g.f} fs{g.fs} hq{g.hq} hkv{g.hkv} hd{g.hd} hk{g.hk} hv{g.hv} dk{g.dk} w{g.wbits} lut{g.lut} mtp{g.mtp} dv{g.draft_vocab} pregate{g.pregate} reg{g.reg_state} bf16st{g.state_bf16} eng{g.engram_B} loops{g.loops} core{g.core_mp}x{g.core_iters} vocab{g.vocab}")
    print(f"      VRAM b1 {m1['total']/2**30:.2f} GiB (w {m1['weights']/2**30:.2f}, kv {m1['kv']/2**30:.2f}, state {m1['state']/2**20:.1f} MiB resident={state_resident(g,G)})  b8 {m8['total']/2**30:.2f} GiB fits={m8['fits']}  accept={acceptance(g):.3f}  total params {(c['total_nonemb']+c['head'])/1e9:.1f}B active {(c['active_nonemb']+c['head'])/1e9:.2f}B")
