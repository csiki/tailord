"""Structural + quantitative model of the RTX 3090 Ti (GA102-350, full die) used by the gpuviz simulator and UI.

Sources (see docs/gpuviz.md §1 for the full table with citations):
  W  = NVIDIA Ampere GA102 GPU Architecture whitepaper v2 (structure, units, rates)
  CG = CUDA C++ Programming Guide, compute capability 8.6 table (occupancy limits)
  S  = Sun et al., Dissecting Tensor Cores via Microbenchmarks (TPDS'23) (mma latency, GA10x)
  M  = our measurements on this card (hw/3090ti/constants.yaml, data/measurements/unlock, data/gpuviz/topo)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GA102 = {
    "name": "NVIDIA GeForce RTX 3090 Ti",
    "die": "GA102-350-A1 (full GA102), Samsung 8N, 628.4 mm^2, 28.3 B transistors",
    "sm_arch": "sm_86 (Ampere GA10x)",
    "gpcs": 7, "tpcs_per_gpc": 6, "sms_per_tpc": 2, "sms": 84,                                    # W
    "smsp_per_sm": 4,                                                                              # W
    "per_smsp": {                                                                                  # W fig. 3
        "warp_scheduler": 1, "dispatch_per_clk": 1, "regfile_kb": 64, "l0_icache": True,
        "fp32_lanes": 16, "fp32_or_int32_lanes": 16, "tensor_cores": 1, "ldst_units": 4, "sfu": 4,
    },
    "per_sm": {
        "cuda_cores": 128, "tensor_cores": 4, "rt_cores": 1, "tex_units": 4, "fp64_units": 2,       # W
        "regfile_kb": 256, "l1_smem_kb": 128, "smem_max_kb": 100, "smem_per_block_max_kb": 99,   # W, CG
        "smem_carveouts_kb": [0, 8, 16, 32, 64, 100],                                             # W
        "max_threads": 1536, "max_warps": 48, "max_ctas": 16, "max_regs_per_thread": 255,         # CG
        "l1_bytes_per_clk": 128, "smem_banks": 32,                                                 # S
    },
    "rates_per_sm_per_clk": {   # warp-instruction issue: 1 per SMSP per clock
        "fp32_fma": 128, "int32": 64, "fp16x2_fma": 64, "sfu": 16,
        # tensor, dense, FMA per clock per SM (x2 = FLOP); gpu-unlock removes the GeForce half rate for fp32-acc (M)
        "tensor_fp16_acc16": 512, "tensor_fp16_acc32": 512, "tensor_fp16_acc32_geforce_stock": 256,
        "tensor_bf16_acc32": 512, "tensor_tf32": 256, "tensor_int8": 1024, "tensor_int4": 2048,
    },
    "latency": {"mma_f16_acc32_cyc": 33, "mma_f16_acc16_cyc": 24, "mma_int8_cyc": 24.3,         # S
                "l1_hit_ns": 22.3, "l2_hit_ns": 193.9, "l2_near_ns": 129, "dram_ns": 264.6},     # M
    "clocks": {"base_mhz": 1560, "boost_mhz": 1860, "observed_unlocked_mhz": [1950, 2040],         # W/M
               "mem_gbps_per_pin": 21.0},
    "l2": {"kb": 6144, "partitions": 12, "kb_per_partition": 512,                                  # W
           "read_gbps_measured": 2621, "fits_footprint_mb": 6},                                     # M
    "memory": {"type": "GDDR6X (PAM4, MTA coding)", "bus_bits": 384, "controllers": 12,            # W
               "bits_per_controller": 32, "chips": 12, "chip": "16 Gb (2 GB) x32, 2 x16 channels",
               "channels": 24, "capacity_gb": 24, "peak_gbps": 1008.0,
               "read_gbps_measured": 951.5, "write_gbps_measured": 939.6, "copy_gbps_measured": 893.9,  # M
               "read_gbps_by_ctas": {1: 52.8, 2: 105.4, 4: 209.0, 8: 404.5, 16: 734.3, 32: 923.0, 42: 926.3,
                                     64: 926.3, 84: 929.6, 168: 929.6, 672: 929.6}},                    # M
    "pcie": {"spec": "PCIe 4.0 x16 (31.5 GB/s/dir)", "this_host": "gen3 x4 link", "h2d_gbps": 3.33,
             "d2h_gbps": 3.29},                                                                     # M
    "peaks_measured": {"fp16_acc32_tflops_unlocked": 141.2, "bf16_acc32_tflops_unlocked": 144.1,
                       "fp16_acc16_tflops": 164.4, "int8_tops": 248.5, "ffma_tflops": 37.4,
                       "hfma2_tflops": 43.5},                                                       # M
    "crossbar": {"gpc_port_gbps_measured": 447.0, "sm_l2_read_gbps_measured": 56.0, "sm_dram_read_gbps_measured": 59.3,
                 "note": "12 SMs of one GPC saturate at 447 GB/s of L2 reads; 12 SMs spread over GPCs reach 705"},  # M
    "launch": {"graph_node_us": 0.63, "aten_graph_node_us": 0.97, "eager_us": 5.4,
               "grid_barrier_us": 0.57, "flag_roundtrip_ns": 706},                                   # M
    "power": {"tgp_w": 450},
    "rop": {"per_gpc": 16, "total": 112}, "raster_engines": 7,
}


def sm_layout(topo: dict | None = None):
    """smid -> (gpc, tpc_in_gpc, sm_in_tpc). Default: TPC = smid // 2 (consecutive smids share a TPC), GPCs filled
    TPC-round-robin... replaced by the measured map when data/gpuviz/topo/layout.json exists."""
    p = ROOT / "data/gpuviz/topo/layout.json"
    if topo is None and p.exists():
        topo = json.loads(p.read_text())
    if topo and "smid_to_gpc" in topo:
        g = topo["smid_to_gpc"]
        out, cnt = [], {}
        for s in range(84):
            gp = g[s]
            k = cnt.get(gp, 0)
            cnt[gp] = k + 1
            out.append({"smid": s, "gpc": gp, "tpc": k // 2, "sm": k % 2})
        return out, topo.get("source", "measured")
    return [{"smid": s, "gpc": (s // 2) % 7, "tpc": (s // 2) // 7, "sm": s % 2} for s in range(84)], "assumed"


def l2_topology() -> dict | None:
    """Measured L2 structure (scripts/gpuviz/topo_l2.py): 2 halves, 256 B interleave, ~48 slices, per-GPC latency."""
    p = ROOT / "data/gpuviz/topo/l2.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text()).get("summary")
    if not s:
        return None
    return {k: s[k] for k in ("interleave_bytes", "halves", "slices_est", "slice_kb_est", "fingerprints",
                              "double_weight_fingerprints", "max_slice_load_over_fair_by_range", "lat_ns_by_gpc",
                              "lat_ns_by_gpc_side", "half_share_random")}


def export(path: Path | None = None) -> dict:
    lay, src = sm_layout()
    d = dict(GA102, sm_layout=lay, sm_layout_source=src, l2_measured=l2_topology())
    if path:
        Path(path).write_text(json.dumps(d, indent=1))
    return d
