"""Per-CTA tracing of every Triton / Gluon kernel by PTX injection (no source change, no profiler permission).

`install(capacity)` registers a Triton `add_stages_inspection_hook` that wraps the backend's `ptx` and `cubin`
stages. Every kernel compiled afterwards gets, in PTX:

  * at entry: `mov.u64 %trc_t0, %globaltimer;` (every thread; register only),
  * before every `ret`: thread (0,0,0) of the CTA reads %globaltimer and %smid, takes a slot with one
    `atom.global.add` on a device counter, and writes a 32-byte record
        u64 t_start, u64 t_end, u32 kernel_id, u32 smid, u32 linear ctaid, u32 nctas
    to a ring buffer whose address is baked into the PTX as an immediate.

The un-instrumented PTX is additionally compiled with the exact same ptxas flags and kept (`Registry.clean_cubin`)
so that SASS analysis (`oops.gpuviz.sass`) sees the production code, not the probe.

Costs per CTA: one L2 atomic + two 16-byte stores + a few ALU ops at exit (~0.3-1 us of extra tail at most on a
single kernel; measured in docs/gpuviz.md). The timings that the visualiser shows come from the un-instrumented
nsys run; the trace provides placement (which SM, which CTA, relative start/end within the launch).

Use a fresh TRITON_CACHE_DIR (the instrumented binaries must not leak into the normal cache):
`install()` sets it to a temp dir unless `cache_dir` is given and turns on always_compile.
"""
from __future__ import annotations

import copy
import itertools
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REC_BYTES = 32


@dataclass
class KernelInfo:
    kid: int
    name: str
    num_warps: int = 0
    shared: int = 0
    n_regs_traced: int = -1
    clean_cubin: bytes | None = None
    clean_ptx: str = ""
    meta: dict = field(default_factory=dict)


class Registry:
    def __init__(self):
        self.kernels: dict[int, KernelInfo] = {}
        self._ids = itertools.count(1)
        self.buf = None
        self.counter = None
        self.capacity = 0
        self.enabled = True

    # ------------------------------------------------------------------ device buffers
    def alloc(self, capacity: int):
        import torch
        assert capacity & (capacity - 1) == 0, "capacity must be a power of two"
        self.capacity = capacity
        self.buf = torch.zeros(capacity * REC_BYTES // 8, dtype=torch.int64, device="cuda")
        self.counter = torch.zeros(4, dtype=torch.int32, device="cuda")

    def reset(self):
        self.buf.zero_()
        self.counter.zero_()

    def count(self) -> int:
        return int(self.counter[0].item())

    def records(self):
        """-> numpy structured array of the records written since the last reset (ring order)."""
        import numpy as np
        n = self.count()
        if n > self.capacity:
            raise RuntimeError(f"trace ring overflow: {n} records > capacity {self.capacity}")
        raw = self.buf[: n * REC_BYTES // 8].cpu().numpy().view(np.uint8)
        dt = np.dtype([("t0", "<u8"), ("t1", "<u8"), ("kid", "<u4"), ("smid", "<u4"), ("cta", "<u4"),
                       ("ncta", "<u4")])
        return raw.view(dt).copy()

    def info_json(self):
        return {k: dict(kid=v.kid, name=v.name, num_warps=v.num_warps, shared=v.shared,
                        n_regs_traced=v.n_regs_traced, meta=v.meta) for k, v in self.kernels.items()}


REG = Registry()


# ---------------------------------------------------------------------------------------------- PTX surgery
_DECL = """
	.reg .u64 %trc_t0, %trc_t1, %trc_a, %trc_b;
	.reg .u32 %trc_i, %trc_s, %trc_x, %trc_y, %trc_z, %trc_nx, %trc_ny, %trc_nz, %trc_l, %trc_n, %trc_tid, %trc_q;
	.reg .pred %trc_p;
	mov.u64 %trc_t0, %globaltimer;
"""


def _exit_block(lbl: str, kid: int, buf: int, cnt: int, mask: int) -> str:
    return f"""
	mov.u32 %trc_tid, %tid.x;
	mov.u32 %trc_q, %tid.y;
	or.b32 %trc_tid, %trc_tid, %trc_q;
	mov.u32 %trc_q, %tid.z;
	or.b32 %trc_tid, %trc_tid, %trc_q;
	setp.ne.u32 %trc_p, %trc_tid, 0;
	@%trc_p bra {lbl};
	mov.u64 %trc_t1, %globaltimer;
	mov.u32 %trc_s, %smid;
	mov.u32 %trc_x, %ctaid.x;
	mov.u32 %trc_y, %ctaid.y;
	mov.u32 %trc_z, %ctaid.z;
	mov.u32 %trc_nx, %nctaid.x;
	mov.u32 %trc_ny, %nctaid.y;
	mov.u32 %trc_nz, %nctaid.z;
	mad.lo.u32 %trc_l, %trc_z, %trc_ny, %trc_y;
	mad.lo.u32 %trc_l, %trc_l, %trc_nx, %trc_x;
	mul.lo.u32 %trc_n, %trc_nx, %trc_ny;
	mul.lo.u32 %trc_n, %trc_n, %trc_nz;
	mov.u64 %trc_a, {cnt};
	atom.global.add.u32 %trc_i, [%trc_a], 1;
	and.b32 %trc_i, %trc_i, {mask};
	mul.wide.u32 %trc_b, %trc_i, {REC_BYTES};
	mov.u64 %trc_a, {buf};
	add.u64 %trc_a, %trc_a, %trc_b;
	st.global.v2.u64 [%trc_a], {{%trc_t0, %trc_t1}};
	st.global.v4.u32 [%trc_a+16], {{{kid}, %trc_s, %trc_l, %trc_n}};
{lbl}:
"""


_RET = re.compile(r"^(\s*)(@!?%p\w*\s+)?ret;\s*$", re.M)


def instrument_ptx(ptx: str, kid: int, buf: int, cnt: int, mask: int) -> str:
    m = re.search(r"\.visible\s+\.entry\s+\w+\s*\(", ptx)
    assert m, "no entry"
    # body opens at the first '{' after the parameter list ')'
    close = ptx.index(")", m.end())
    lb = ptx.index("{", close)
    out = ptx[: lb + 1] + _DECL + ptx[lb + 1:]
    k = itertools.count()

    def rep(mm):
        ind, pred = mm.group(1), mm.group(2)
        lbl = f"$L__trc_exit_{next(k)}"
        if pred:  # predicated ret: branch around the probe when the predicate is false
            neg = pred.strip()
            neg = neg.replace("@!", "@") if neg.startswith("@!") else neg.replace("@", "@!")
            skip = f"$L__trc_skip_{next(k)}"
            return (f"{ind}{neg} bra {skip};\n" + _exit_block(lbl, kid, buf, cnt, mask) + f"{ind}ret;\n{skip}:\n")
        return _exit_block(lbl, kid, buf, cnt, mask) + f"{ind}ret;"

    out2, n = _RET.subn(rep, out)
    assert n >= 1, "no ret found"
    return out2


# ---------------------------------------------------------------------------------------------- hook
def install(capacity: int = 1 << 22, cache_dir: str | None = None):
    import triton
    from triton import knobs

    os.environ["TRITON_CACHE_DIR"] = cache_dir or tempfile.mkdtemp(prefix="gpuviz_triton_")
    try:
        knobs.cache.dir = os.environ["TRITON_CACHE_DIR"]
    except Exception:  # noqa: BLE001
        pass
    knobs.compilation.always_compile = True
    REG.alloc(capacity)
    buf, cnt, mask = REG.buf.data_ptr(), REG.counter.data_ptr(), capacity - 1

    def hook(backend, stages, options, language, capability):
        orig_ptx, orig_cubin = stages["ptx"], stages["cubin"]
        state = {}

        def ptx_stage(src, metadata):
            ptx = orig_ptx(src, metadata)
            if not REG.enabled:
                return ptx
            kid = next(REG._ids)
            REG.kernels[kid] = KernelInfo(kid=kid, name=metadata.get("name", "?"), clean_ptx=ptx,
                                          num_warps=getattr(options, "num_warps", 0),
                                          meta={"hash": metadata.get("hash")})
            state["kid"] = kid
            return instrument_ptx(ptx, kid, buf, cnt, mask)

        def cubin_stage(src, metadata):
            cub = orig_cubin(src, metadata)
            kid = state.get("kid")
            if kid is not None:
                ki = REG.kernels[kid]
                try:
                    ki.clean_cubin = orig_cubin(ki.clean_ptx, copy.deepcopy(metadata))
                except Exception as e:  # noqa: BLE001
                    ki.meta["clean_err"] = str(e)
            return cub

        stages["ptx"] = ptx_stage
        stages["cubin"] = cubin_stage

    knobs.runtime.add_stages_inspection_hook = hook
    _patch_launch_meta()
    return REG


def _patch_launch_meta():
    """Record n_regs / shared of instrumented kernels once they are loaded (CompiledKernel._init_handles)."""
    from triton.compiler import compiler as C
    orig = C.CompiledKernel._init_handles
    if getattr(orig, "_gpuviz", False):
        return

    def _init(self):
        r = orig(self)
        try:
            h = self.metadata.hash
            for ki in REG.kernels.values():
                if ki.meta.get("hash") == h:
                    ki.n_regs_traced = int(self.n_regs)
                    ki.shared = int(self.metadata.shared)
                    ki.num_warps = int(self.metadata.num_warps)
                    break
        except Exception:  # noqa: BLE001
            pass
        return r

    _init._gpuviz = True
    C.CompiledKernel._init_handles = _init


def dump(out: Path):
    """Write kernels.json + clean cubins (for SASS analysis) to out/."""
    out = Path(out)
    (out / "cubin").mkdir(parents=True, exist_ok=True)
    for k, v in REG.kernels.items():
        if v.clean_cubin:
            (out / "cubin" / f"{k:04d}_{v.name[:80]}.cubin").write_bytes(v.clean_cubin)
            (out / "cubin" / f"{k:04d}_{v.name[:80]}.ptx").write_text(v.clean_ptx)
    (out / "kernels.json").write_text(json.dumps(REG.info_json(), indent=1))
