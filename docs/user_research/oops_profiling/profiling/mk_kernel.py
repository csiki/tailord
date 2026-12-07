"""Device side of the megakernel prototype (see mk_proto.py for the protocol and task table)."""
import triton
import triton.language as tl
from tl_hooks import globaltimer, smid
from micro_ops import _decode

@triton.jit
def prefetch_l2(ptrs):
    return tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs],
                                     dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def k_mega(arena, xbuf, ybuf, YN, kind, off, nbytes, rows, alu, opid, dptr, didx, dtgt,
           qstart, qlen, queue, counters, n_ops, trace, n_tok,
           FMT: tl.constexpr, PAGE: tl.constexpr, BN: tl.constexpr, NP: tl.constexpr, K: tl.constexpr,
           SBLOCK: tl.constexpr, TRACE: tl.constexpr):
    p = tl.program_id(0)
    q0 = tl.load(qstart + p)
    ql = tl.load(qlen + p)
    sm = smid()
    abytes = arena.to(tl.pointer_type(tl.int8))
    for qi in range(q0, q0 + ql):
        t = tl.load(queue + qi)
        kd = tl.load(kind + t)
        o = tl.load(off + t)
        nb = tl.load(nbytes + t)
        tw = globaltimer()
        if PAGE > 0:                                    # weights have no data deps: fetch before waiting
            if kd == 0:
                lines = tl.arange(0, PAGE // 128) * 128
                tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l",
                                          [abytes + o + tl.minimum(lines, nb - 1)], dtype=tl.int32, is_pure=False, pack=1)
        for d in range(tl.load(dptr + t), tl.load(dptr + t + 1)):
            ci = tl.load(didx + d)
            tg = tl.load(dtgt + d)
            v = tl.atomic_add(counters + ci, 0, sem="acquire", scope="gpu")
            while v < tg:
                v = tl.atomic_add(counters + ci, 0, sem="acquire", scope="gpu")
        t0 = globaltimer()
        if kd == 0:                                     # GEMV row tile, real decode
            nr = tl.load(rows + t)
            if FMT == 0:
                wp = (abytes + o).to(tl.pointer_type(tl.bfloat16))
            elif FMT == 1:
                wp = abytes + o
            elif FMT == 2:
                wp = (abytes + o).to(tl.pointer_type(tl.uint8))
            else:
                wp = arena + o // 4
            tok = tl.arange(0, NP)
            for rb in range(0, nr, BN):
                r = rb + tl.arange(0, BN)
                acc = tl.zeros([BN, NP], tl.float32)
                for k0 in range(0, K, 128):
                    w = _decode(wp, wp, wp, r, k0, K, BN, 128, FMT, 1)
                    xt = tl.load(xbuf + tok[None, :] * K + k0 + tl.arange(0, 128)[:, None],
                                 mask=tok[None, :] < n_tok, other=0.0)
                    acc = tl.dot(w, xt, acc)
                tl.store(ybuf + ((o // 64 + r[:, None]) % YN) * NP + tok[None, :], acc)
        elif kd == 1:                                   # stream bytes (KV / state)
            bp = arena + o // 4
            a = tl.zeros([SBLOCK], tl.int32)
            for i in range(0, nb // 4, SBLOCK):
                a ^= tl.load(bp + i + tl.arange(0, SBLOCK), mask=i + tl.arange(0, SBLOCK) < nb // 4, other=0,
                             cache_modifier=".cg")
            tl.store(ybuf + (o // 64 + tl.arange(0, SBLOCK)) % YN, a.to(tl.float32))
        na = tl.load(alu + t)
        if na > 0:                                      # CUDA-core work: 8 chains x 128 lanes FMA
            xv = tl.arange(0, 128).to(tl.float32)
            x0 = xv; x1 = xv + 1; x2 = xv + 2; x3 = xv + 3
            for _ in range(na):
                x0 = x0 * 1.0001 + 0.5; x1 = x1 * 1.0001 + 0.5; x2 = x2 * 1.0001 + 0.5; x3 = x3 * 1.0001 + 0.5
                x0 = x0 * 0.9999 + 0.1; x1 = x1 * 0.9999 + 0.1; x2 = x2 * 0.9999 + 0.1; x3 = x3 * 0.9999 + 0.1
            tl.store(ybuf + (t * 128 + tl.arange(0, 128)) % YN, x0 + x1 + x2 + x3)
        tl.debug_barrier()
        tl.atomic_add(counters + tl.load(opid + t), 1, sem="release", scope="gpu")
        tl.atomic_add(counters + n_ops + t, 1, sem="release", scope="gpu")
        t1 = globaltimer()
        if TRACE:
            b = trace + t.to(tl.int64) * 5
            tl.store(b + 0, t)
            tl.store(b + 1, sm.to(tl.int64) * 1024 + p)
            tl.store(b + 2, tw)
            tl.store(b + 3, t0)
            tl.store(b + 4, t1)
