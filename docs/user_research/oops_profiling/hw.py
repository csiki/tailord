"""RTX 3090 Ti (GA102-350, sm_86) hardware model.

Every constant is tagged:
  SPEC     - published spec (NVIDIA GA102 whitepaper / reviews)
  ANCHOR   - fitted to a real 3090 Ti measurement (llama.cpp llama-bench)
  ASSUMED  - placeholder until Phase-0 microbenchmarks; see sensitivity runs
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GPU:
    name: str = "RTX 3090 Ti"
    n_sm: int = 84                      # SPEC
    clock_hz: float = 1.86e9            # SPEC boost; sustained under 450 W must be measured
    dram_peak: float = 1008e9           # SPEC 384-bit x 21 Gbps GDDR6X
    vram_bytes: float = 24 * 2**30      # SPEC
    l2_bytes: float = 6 * 2**20         # SPEC
    smem_per_sm: float = 100 * 1024     # SPEC (128 KB L1/smem, ~100 KB usable as smem)
    regs_per_sm: float = 256 * 1024     # SPEC
    tc_flops_fp32acc: float = 80e12     # SPEC GeForce half-rate FP16/BF16 w/ FP32 accumulate
    cuda_flops: float = 40e12           # SPEC FP32 (2 flops per FMA)

    # streaming efficiency of a well-written GEMV stream at full occupancy
    eta_stream: float = 0.87            # ASSUMED (typical GDDR6X read-stream 85-90%); Phase-0 item 1
    cap_sm: float = 24e9                # ASSUMED per-SM max DRAM read rate (Little's law, ~48 KB in flight)
    # megakernel primitives
    t_sync: float = 1.0e-6              # ASSUMED counter release->acquire round trip via L2
    t_task: float = 0.8e-6              # ASSUMED per-task setup + activation load from L2
    page_bytes: float = 64 * 1024       # smem weight pages per SM (rest reserved for state)
    # on-chip budget for recurrent (linear-attention) state kept resident across tokens
    resident_state_bytes: float = 84 * 32 * 1024 + 3 * 2**20   # smem leftovers + persisting-L2 window
    # kernel-per-op baseline (llama.cpp style)
    t_launch: float = 3.0e-6            # ANCHOR fitted in calibrate.py (1.8% rms vs llama.cpp 7B/13B)
    # learned residuals (fitted in validate.py, llama.cpp kernel path)
    attn_eff: float = 1.0               # fraction of eta*peak that decode attention achieves on KV
    moe_aux_kernels: int = 0            # extra kernels per MoE layer (ids, gather, scatter, topk)
    usable_vram: float = 22.0 * 2**30   # leave ~2 GB for context, workspace, activations
    # issue model for sim3: warp-instructions per CUDA flop / TC flop / byte loaded   ASSUMED -> pipe_mix bench
    iss_cuda: float = 1 / 64
    iss_tc: float = 1 / 4096
    iss_byte: float = 1 / 512

    @property
    def tc_per_sm(self):
        return self.tc_flops_fp32acc / self.n_sm

    @property
    def cuda_per_sm(self):
        return self.cuda_flops / self.n_sm

    @property
    def bw(self):
        return self.eta_stream * self.dram_peak


RTX3090TI = GPU()


def variant(**kw):
    return replace(RTX3090TI, **kw)


def measured(path=None):
    """GPU with constants replaced by profiling/fit_hw.py output (hw_measured.json), if present."""
    import json, os
    path = path or os.path.join(os.path.dirname(__file__), "profiling", "results", "hw_measured.json")
    if not os.path.exists(path):
        return RTX3090TI
    kv = {k: v for k, v in json.load(open(path))["gpu"].items() if k in GPU.__dataclass_fields__}
    return replace(RTX3090TI, **kv)
