"""P1 microbenchmark suite. Each benchmark is `fn(quick: bool, reps: int) -> pandas.DataFrame`."""
from .compute import ffma_throughput, mma_throughput
from .memory import dram_vs_ctas, dram_vs_size, l2_bw, pointer_chase
from .pcie import pcie_bw
from .sync import flag_pingpong, grid_barrier, interp_dispatch, launch_overhead

BENCHES = {
    "dram_vs_size": dram_vs_size,
    "dram_vs_ctas": dram_vs_ctas,
    "l2_bw": l2_bw,
    "pointer_chase": pointer_chase,
    "mma": mma_throughput,
    "ffma": ffma_throughput,
    "launch": launch_overhead,
    "pingpong": flag_pingpong,
    "grid_barrier": grid_barrier,
    "interp": interp_dispatch,
    "pcie": pcie_bw,
}
