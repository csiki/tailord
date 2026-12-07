"""SASS analysis of a cubin for the GA10x (sm_86) SM: pipes, loops, per-source-line instruction mix.

`analyze(cubin_path)` -> dict with
  instrs      : [{addr, op, text, file, line, loop}]   (loop = id of the innermost loop containing it, or -1)
  loops       : [{id, start, end, depth, parent, n_instr, ldg_bytes_per_warp, pipes{...}}]
  static      : pipe histogram of the whole kernel (warp instructions, executed once)
  regs, shared: from the ELF section info
`dynamic(an, bytes_per_cta, warps)` estimates the dynamic warp-instruction counts per CTA by pipe: every loop's trip
count is solved from the DRAM/L2 bytes the CTA must load (innermost loop with the most load bytes carries the
budget; other loops run once). Accurate for the streaming kernels of decode (one main loop); approximate elsewhere.

Pipe model per SM sub-partition (SMSP) per clock, GA10x (whitepaper + Sun et al. + our microbench):
  fma     FFMA/FADD/FMUL/HFMA2/HADD2/HMUL2/IMAD*/FSET  : 16+16 lanes -> FP32 1 warp-instr/clk, IMAD/HFMA2 0.5/clk
  alu     IADD3/LOP3/SHF/PRMT/ISETP/FSETP/FMNMX/SEL/LEA/IMNMX/MOV/...: 16 lanes -> 0.5 warp-instr/clk
  xu      MUFU, conversions (I2F/F2I/F2F), POPC/FLO/BREV: 4 lanes -> 0.125/clk
  tensor  HMMA.16816 (2048 FMA) / IMMA.16832 (4096 MAC): 16 clk each per SMSP (unlocked tensor rate)
  lsu     LDG/STG/LDS/STS/LDSM/LDGSTS/ATOM/RED/SHFL/LD/ST: MIO queue ~0.25-0.5/clk + L1 128 B/clk/SM
  cbu     BRA/BAR/EXIT/BSSY/BSYNC/WARPSYNC/CALL/RET/YIELD/DEPBAR
  uniform U* datapath (UMOV, UIADD3, ULDC, ...): separate uniform pipe
  misc    S2R/CS2R/S2UR/NOP/MEMBAR/ERRBAR/...
"""
from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

NVDISASM = "/usr/local/cuda-13.4/bin/nvdisasm"
CUOBJDUMP = "/usr/local/cuda-13.4/bin/cuobjdump"

PIPES = ("fma", "fp16", "alu", "xu", "tensor", "lsu", "cbu", "uniform", "misc")

_TENSOR = re.compile(r"^(HMMA|IMMA|DMMA|BMMA)")
_LSU = re.compile(r"^(LDG|STG|LDS|STS|LDSM|LDGSTS|LDGDEPBAR|ATOM|ATOMG|ATOMS|RED|SHFL|LD|ST|LDL|STL|CCTL|MATCH|"
                  r"QSPC|SUST|SULD|TLD|TEX|TLDS)\b")
_CBU = re.compile(r"^(BRA|BRX|JMP|JMX|BAR|EXIT|BSSY|BSYNC|WARPSYNC|CALL|RET|YIELD|BREAK|DEPBAR|KILL|NANOSLEEP|"
                  r"BPT|VOTE|VOTEU)\b")
_XU = re.compile(r"^(MUFU|I2F|F2I|F2F|I2I|FRND|POPC|FLO|BREV|I2FP|F2IP)\b")
_FP16 = re.compile(r"^(HFMA2|HADD2|HMUL2|HSET2|HSETP2|HMNMX2)\b")
_FMA = re.compile(r"^(FFMA|FADD|FMUL|IMAD|IMUL|FSWZADD|DFMA|DADD|DMUL|FCHK)\b")
_ALU = re.compile(r"^(IADD3|IADD|LOP3|LOP|SHF|SHL|SHR|PRMT|ISETP|FSETP|FSET|FMNMX|IMNMX|SEL|FSEL|LEA|MOV|SGXT|"
                  r"BMSK|P2R|R2P|PLOP3|IABS|ISCADD|CSET|CSETP|PSETP|F2FP|VABSDIFF|IDP|IDP4A|IDP2A|FMNMX)\b")
_UNI = re.compile(r"^U[A-Z0-9]")
_MISC = re.compile(r"^(S2R|CS2R|S2UR|NOP|MEMBAR|ERRBAR|FENCE|CCTL|B2R|R2B|PMTRIG|LEPC|SETCTAID|ULDC)\b")

# issue cost in SMSP cycles per warp instruction (throughput-bound) -- see module docstring
CYCLES = {"fma": 1.0, "fp16": 2.0, "alu": 2.0, "xu": 8.0, "tensor": 16.0, "lsu": 2.0, "cbu": 1.0, "uniform": 1.0,
          "misc": 1.0}
# IMAD and friends run on the fma-heavy half only
HALF_FMA = re.compile(r"^(IMAD|IMUL)")


def pipe_of(op: str) -> str:
    base = op.split(".")[0]
    if _TENSOR.match(base):
        return "tensor"
    if _UNI.match(base) or base == "ULDC":
        return "uniform"
    if _LSU.match(base):
        return "lsu"
    if _CBU.match(base):
        return "cbu"
    if _XU.match(base):
        return "xu"
    if _FP16.match(base):
        return "fp16"
    if _FMA.match(base):
        return "fma"
    if _ALU.match(base):
        return "alu"
    return "misc"


def issue_cycles(op: str) -> float:
    p = pipe_of(op)
    if p == "fma" and HALF_FMA.match(op):
        return 2.0
    if p == "tensor":
        if op.startswith("HMMA.1688") or op.startswith("IMMA.8816"):
            return 8.0
        return 16.0
    return CYCLES[p]


def ld_bytes(op: str) -> int:
    """Bytes per thread of a global/shared load or store opcode (LDG.E.128 -> 16)."""
    m = re.search(r"\.(128|64|U16|S16|U8|S8)\b", op)
    if not m:
        return 4
    return {"128": 16, "64": 8, "U16": 2, "S16": 2, "U8": 1, "S8": 1}[m.group(1)]


def is_stream_load(op: str) -> bool:
    """L1-bypassing global loads (ld.global.cg -> LDG...STRONG.GPU, cp.async.cg -> LDGSTS...BYPASS, evict-first)."""
    return op.startswith(("LDG", "LDGSTS")) and (".STRONG.GPU" in op or "BYPASS" in op or ".EF" in op
                                                  or ".LTC" in op or ".CONSTANT" not in op and ".NA" in op)


_LINE = re.compile(r'//## File "([^"]+)", line (\d+)')
_INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?)\s*;")


@lru_cache(maxsize=512)
def disasm(path: str) -> str:
    r = subprocess.run([NVDISASM, "-g", "-c", path], capture_output=True, text=True)
    return r.stdout


def analyze(path: str | Path) -> dict:
    txt = disasm(str(path))
    instrs = []
    cur_file, cur_line = None, None
    regs = None
    m = re.search(r"SHI_REGISTERS=(\d+)", txt)
    if m:
        regs = int(m.group(1))
    for ln in txt.splitlines():
        mm = _LINE.search(ln)
        if mm:
            cur_file, cur_line = mm.group(1), int(mm.group(2))
            continue
        mi = _INS.search(ln)
        if mi:
            addr = int(mi.group(1), 16)
            op = mi.group(3)
            args = mi.group(4)
            instrs.append({"addr": addr, "op": op, "args": args, "pred": (mi.group(2) or "").strip(),
                           "file": cur_file, "line": cur_line, "pipe": pipe_of(op), "loop": -1})
    # loops = backward branches
    by_addr = {ins["addr"]: i for i, ins in enumerate(instrs)}
    loops = []
    for i, ins in enumerate(instrs):
        if ins["op"].startswith("BRA"):
            mt = re.search(r"`\(\.L_x_(\d+)\)|0x([0-9a-f]+)", ins["args"])
            tgt = None
            if mt and mt.group(2):
                tgt = int(mt.group(2), 16)
            if tgt is None:
                ml = re.search(r"\.L_x_\d+", ins["args"])
                if ml:
                    lab = ml.group(0)
                    mlab = re.search(re.escape(lab) + r":\s*\n\s*(?://##[^\n]*\n\s*)*/\*([0-9a-f]+)\*/", txt)
                    if mlab:
                        tgt = int(mlab.group(1), 16)
            if tgt is not None and tgt <= ins["addr"] and tgt in by_addr:
                loops.append({"start": by_addr[tgt], "end": i})
    # dedupe, nest
    loops = sorted({(l["start"], l["end"]) for l in loops}, key=lambda x: (x[0], -x[1]))
    L = []
    for k, (s, e) in enumerate(loops):
        parent = -1
        for j in range(len(L) - 1, -1, -1):
            if L[j]["start"] <= s and e <= L[j]["end"]:
                parent = j
                break
        depth = 0 if parent < 0 else L[parent]["depth"] + 1
        L.append({"id": k, "start": s, "end": e, "parent": parent, "depth": depth})
    for lp in sorted(L, key=lambda x: x["depth"]):
        for i in range(lp["start"], lp["end"] + 1):
            instrs[i]["loop"] = lp["id"]
    for lp in L:
        body = [ins for ins in instrs if ins["loop"] == lp["id"]]
        lp["n_instr"] = len(body)
        lp["pipes"] = _hist(body)
        lp["ldg_bytes_per_thread"] = sum(ld_bytes(x["op"]) for x in body if x["op"].startswith(("LDG", "LDGSTS")))
        lp["stream_bytes_per_thread"] = sum(ld_bytes(x["op"]) for x in body if is_stream_load(x["op"]))
        lp["first_line"] = min((x["line"] for x in body if x["line"]), default=None)
    return {"path": str(path), "regs": regs, "instrs": instrs, "loops": L, "static": _hist(instrs),
            "n_instr": len(instrs)}


def _hist(instrs):
    h = {p: 0 for p in PIPES}
    for x in instrs:
        h[x["pipe"]] += 1
    return h


def dynamic(an: dict, load_bytes_per_thread: float | None = None, trips: dict | None = None) -> dict:
    """Per-thread(=per-warp) dynamic instruction weights. Every instruction outside loops executes once; each loop's
    trip count multiplies its own body and (recursively) nested loops. trips: {loop_id: n} overrides; otherwise
    the loop with the largest ldg bytes/iteration gets the trip count that makes total LDG bytes/thread equal
    `load_bytes_per_thread` (others: 1). Returns {"w": [weight per instr], "trips": {...}, "pipes": {...},
    "cycles": {...}, "by_line": {(file,line): {...}}}."""
    loops = an["loops"]
    instrs = an["instrs"]
    trips = dict(trips or {})
    if loops and load_bytes_per_thread is not None:
        use_stream = any(l["stream_bytes_per_thread"] > 0 for l in loops)
        key = "stream_bytes_per_thread" if use_stream else "ldg_bytes_per_thread"
        isld = is_stream_load if use_stream else (lambda o: o.startswith(("LDG", "LDGSTS")))
        main = max(loops, key=lambda l: (l[key], l["n_instr"]))
        if main["id"] not in trips and main[key] > 0:
            outside = sum(ld_bytes(x["op"]) for x in instrs if isld(x["op"])
                          and x["loop"] != main["id"] and not _inside(loops, x["loop"], main["id"]))
            trips[main["id"]] = max(0.0, (load_bytes_per_thread - outside) / main[key])
    mult = {}
    for lp in sorted(loops, key=lambda x: x["depth"]):
        m = trips.get(lp["id"], 1.0)
        if lp["parent"] >= 0:
            m *= mult[lp["parent"]]
        mult[lp["id"]] = m
    w = [mult.get(x["loop"], 1.0) if x["loop"] >= 0 else 1.0 for x in instrs]
    pipes = {p: 0.0 for p in PIPES}
    cyc = {p: 0.0 for p in PIPES}
    by_line = {}
    ldg = 0.0
    for x, wi in zip(instrs, w):
        pipes[x["pipe"]] += wi
        c = issue_cycles(x["op"]) * wi
        cyc[x["pipe"]] += c
        if x["op"].startswith(("LDG", "LDGSTS")):
            ldg += ld_bytes(x["op"]) * wi
        key = (x["file"], x["line"])
        d = by_line.setdefault(key, {p: 0.0 for p in PIPES})
        d[x["pipe"]] += wi
    return {"w": w, "trips": trips, "pipes": pipes, "cycles": cyc, "by_line": by_line, "ldg_bytes_per_thread": ldg,
            "total": sum(w)}


def _inside(loops, lid, anc):
    while lid >= 0:
        if lid == anc:
            return True
        lid = loops[lid]["parent"]
    return False
