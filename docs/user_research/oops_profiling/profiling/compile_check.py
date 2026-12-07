"""Offline compile of every Triton kernel for sm_86 (no GPU needed) + static resource / SASS analysis.

For each kernel variant:
  ptxas -v        registers/thread, spill bytes, static smem   -> occupancy (CTAs/SM, warps/SM) for the 3090 Ti
  nvdisasm SASS   instruction histogram (HMMA, FFMA, LOP3, SHF, LDG, LDGSTS, LDS, ATOM, MUFU, I2F, BAR...)
                  -> static issue demand per tile, feeds the sim3 issue model before any GPU run
Writes results/static_<kernel>.jsonl. Use it to reject megakernel variants that spill or drop occupancy.
"""
import json, os, re, subprocess, sys, tempfile
from collections import Counter
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BIN = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
TGT = GPUTarget("cuda", 86, 32)
OUT = os.path.join(os.environ.get("OOPS_RESULTS", os.path.join(HERE, "results")))
os.makedirs(OUT, exist_ok=True)

REGS_SM, SMEM_SM, MAX_WARPS, MAX_CTAS = 65536, 100 * 1024, 48, 16      # GA102 per-SM limits


def occupancy(regs, smem, warps):
    by_regs = REGS_SM // max(1, (regs * 32 * warps + 255) // 256 * 256)
    by_smem = SMEM_SM // max(1, smem) if smem else MAX_CTAS
    by_warps = MAX_WARPS // warps
    ctas = max(0, min(by_regs, by_smem, by_warps, MAX_CTAS))
    return ctas, ctas * warps, dict(regs=by_regs, smem=by_smem, warps=by_warps)


def analyze(fn, sig, const, warps=4, stages=3, tag="", maxnreg=None, quiet=False):
    src = ASTSource(fn, signature={**sig, **{k: "constexpr" for k in const}}, constexprs=const)
    k = triton.compile(src, target=TGT, options=dict(num_warps=warps, num_stages=stages, **({'maxnreg': maxnreg} if maxnreg else {})))
    ptx = k.asm["ptx"]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "k.ptx")
        open(p, "w").write(ptx)
        r = subprocess.run([os.path.join(BIN, "ptxas"), "-v", "-arch=sm_86", p, "-o", os.path.join(d, "k.cubin")],
                           capture_output=True, text=True)
        info = r.stderr
        cub = os.path.join(d, "k.cubin")
        sass = subprocess.run([os.path.join(BIN, "nvdisasm"), "-c", cub], capture_output=True, text=True).stdout
    regs = int(re.search(r"Used (\d+) registers", info).group(1)) if "Used" in info else -1
    spill = sum(int(x) for x in re.findall(r"(\d+) bytes spill (?:stores|loads)", info))
    smem = k.metadata.shared
    ops = Counter()
    for line in sass.splitlines():
        m = re.search(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]+)", line)
        if m:
            ops[m.group(1)] += 1
    ctas, wps, lim = occupancy(regs, smem, warps)
    rec = dict(kernel=fn.__name__ if hasattr(fn, "__name__") else str(fn), tag=tag, warps=warps, stages=stages,
               regs=regs, spill_bytes=spill, smem=smem, ctas_per_sm=ctas, warps_per_sm=wps, limiter=min(lim, key=lim.get),
               sass_total=sum(ops.values()), sass=dict(ops.most_common()))
    with open(os.path.join(OUT, "static_kernels.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    if quiet:
        return rec
    print(f"{rec['kernel']:16s} {tag:28s} regs {regs:3d} spill {spill:5d} smem {smem:6d}  CTAs/SM {ctas:2d} "
          f"warps/SM {wps:2d} ({rec['limiter']})  SASS {rec['sass_total']}  "
          + " ".join(f"{o}:{c}" for o, c in ops.most_common(8)))
    return rec


def main():
    import micro_mem as MM, micro_ops as MO, micro_pcie as MP, mk_proto
    P32, P64, PBF, PF = "*i32", "*i64", "*bf16", "*fp32"
    analyze(MM.k_stream, dict(x=P32, out=P32, sm_out=P32, n_per="i32"), dict(BLOCK=2048, STAGES=3), 8, tag="stream")
    analyze(MM.k_tasks, dict(x=P32, out=P32, n_tasks="i32", P="i32"), dict(T=8192, BLOCK=2048, STAGES=3), 8, tag="tasks")
    analyze(MM.k_gather, dict(x=P32, idx=P32, out=P32, n_rows_per="i32"), dict(ROW=256), 4, tag="gather")
    gsig = dict(wp=P32, sp="*fp16", cbp="*fp16", x=PBF, y=PF, N="i32", K="i32", n_tok="i32", eid=P32, E_ROWS="i32")
    wtype = {0: PBF, 1: "*i8", 2: "*u8", 3: P32, 4: P32}
    for fmt, name in [(0, "bf16"), (1, "int8"), (2, "int4"), (3, "int3"), (4, "lut3")]:
        for dot, NP in [(0, 1), (0, 4), (1, 16)]:
            for sel in ([0, 1] if fmt == 4 else [0]):
                for BN in [32, 64]:
                    s = dict(gsig, wp=wtype[fmt])
                    analyze(MO.k_gemv, s, dict(BN=BN, BK=128, NP=NP, FMT=fmt, DOT=dot, LUT_SEL=sel, STAGES=3, MOE=False), 4,
                            tag=f"{name}{'_sel' if sel else ''} {'dot' if dot else 'fma'} n{NP} BN{BN}")
    analyze(MO.k_attn_part, dict(q=PBF, kc="*i8", vc="*i8", ks=PF, vs=PF, mo=PF, lo=PF, ao=PF, T="i32", chunk="i32",
                                 scale="fp32"), dict(G=8, R=16, HD=128, BT=64, KV8=1), 8, tag="attn kv8 G8")
    analyze(MO.k_attn_part, dict(q=PBF, kc=PBF, vc=PBF, ks=PF, vs=PF, mo=PF, lo=PF, ao=PF, T="i32", chunk="i32",
                                 scale="fp32"), dict(G=8, R=16, HD=128, BT=64, KV8=0), 8, tag="attn bf16 G8")
    analyze(MO.k_attn_reduce, dict(mo=PF, lo=PF, ao=PF, out=PF, NCH="i32"), dict(G=8, R=16, HD=128), 4, tag="attn reduce")
    for dk, BV, bf in [(128, 32, 1), (128, 64, 1), (256, 32, 1), (128, 32, 0)]:
        for res in [0, 1]:
            analyze(MO.k_delta, dict(S=PBF if bf else PF, q=PF, k=PF, v=PF, ab=PF, o=PF, n_steps="i32"),
                    dict(DK=dk, BV=BV, DV=dk, RESIDENT=res, BF16=bf), 4, tag=f"delta dk{dk} BV{BV} bf{bf} res{res}")
    analyze(MO.k_ring, dict(flags=P32, tout=P64, iters="i32", P="i32"), {}, 1, tag="ring")
    analyze(MO.k_barrier, dict(cnt=P32, tout=P64, iters="i32", P="i32"), {}, 1, tag="barrier")
    analyze(MP.k_gather_host, dict(tbl="*fp16", idx=P32, out="*fp16", rows_per="i32"), dict(ROW=256), 4, tag="zerocopy")
    k = mk_proto._kernel()
    msig = dict(arena=P32, xbuf=PBF, ybuf=PF, YN="i32", kind=P64, off=P64, nbytes=P64, rows=P64, alu=P64, opid=P64,
                dptr=P64, didx=P64, dtgt=P64, qstart=P64, qlen=P64, queue=P64, counters=P32, n_ops="i32", trace=P64, n_tok="i32")
    for fmt in [2, 3, 4]:
        for page in [0, 65536]:
            analyze(k, msig, dict(FMT=fmt, PAGE=page, BN=32, NP=16, K=2048, SBLOCK=2048, TRACE=1), 4,
                    tag=f"megakernel fmt{fmt} page{page}")


if __name__ == "__main__":
    main()


MK_SIG = dict(arena="*i32", xbuf="*bf16", ybuf="*fp32", YN="i32", kind="*i64", off="*i64", nbytes="*i64", rows="*i64",
              alu="*i64", opid="*i64", dptr="*i64", didx="*i64", dtgt="*i64", qstart="*i64", qlen="*i64", queue="*i64",
              counters="*i32", n_ops="i32", trace="*i64", n_tok="i32")


def mk_residency(const, warps=4, maxnreg=None):
    """CTAs/SM the megakernel variant can keep resident: lanes must not exceed it (spin-waits would deadlock)."""
    import mk_proto
    return analyze(mk_proto._kernel(), MK_SIG, const, warps, maxnreg=maxnreg, quiet=True, tag="residency")
