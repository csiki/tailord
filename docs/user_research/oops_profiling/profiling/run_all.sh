#!/usr/bin/env bash
# Full 3090 Ti profiling campaign. ~3-5 h unattended (QUICK=1: ~30 min). Run from oops/profiling.
#   sudo ./env_setup.sh  first (clock lock, counters).  Requirements: torch+CUDA, triton>=3.3, nvidia-ml-py,
#   nvcc (for micro_cuda), Nsight Compute + Nsight Systems (for the counter passes).
set -euo pipefail
cd "$(dirname "$0")"
Q=${QUICK:+--quick}
PIN="taskset -c 2"
log(){ echo -e "\n=== $(date +%T) $*"; }

log "0. correctness + static analysis (no timing yet)"
python test_kernels.py
python compile_check.py

log "1. primitives: timers, latency ladder, smem, instruction pipes, pipe concurrency"
$PIN python micro_cuda.py $Q
log "2. memory system: stream vs SMs/in-flight, task size, gather, L2, writes"
$PIN python micro_mem.py $Q
log "3. ops: launch/sync, GEMV formats x n x tiles, MoE tiles, flash-decode, DeltaNet"
$PIN python micro_ops.py $Q
log "4. PCIe / Engram host path"
$PIN python micro_pcie.py --table-gb ${ENGRAM_GB:-8} $Q

log "5. first fit -> results/hw_measured.json (sim now uses measured constants)"
python fit_hw.py

log "6. megakernel prototype: synthetic chains (sync / fill / prefetch isolation)"
for n in 1 4 16; do for L in 1 2 3; do for P in 0 65536; do
  python mk_proto.py --synthetic $n --lanes $L --page $P || true
done; done; done
log "7. megakernel prototype: real OOpS graphs (proxy depth, then full), ctx sweep"
for m in lite main; do for ctx in 8192 131072; do
  python mk_proto.py --model $m --ctx $ctx --n-units 2 || true
done; python mk_proto.py --model $m --ctx 131072 || true; done

log "8. refit with in-situ constants, validate sim vs measured (gates L2/L3)"
python fit_hw.py
python calib.py --refresh

log "9. counter passes (exact bytes, pipe %, stalls, occupancy limiters) on the key kernels"
python ncu_tools.py ncu --set oops -- python micro_ops.py --only gemv --quick || true
python ncu_tools.py ncu --set full -- python mk_proto.py --model main --ctx 131072 --n-units 2 || true
python ncu_tools.py nsys -- python mk_proto.py --model main --ctx 131072 || true

log "10. query the model instead of the GPU: measurement priority + megakernel knob search + next experiments"
python mk_opt.py sens --units 2
python mk_opt.py search --units 2 --full-top 3
python mk_opt.py propose --units 2
log "done. Perfetto traces: traces/*.json (ui.perfetto.dev). Summary: results/hw_measured.json, results/calib.json"
