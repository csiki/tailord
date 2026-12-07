#!/bin/bash
# Wait until no other compute process is on the 3090 Ti (nvidia-smi id 1) for 60 s, then run, back to back:
# the fused persistent pass (configs) and the unfused per-GEMM baseline (same shapes), logging power/clock/throttle.
cd /u/proj/oops
free=0
while [ $free -lt 6 ]; do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .)
  if [ "$n" = "0" ]; then free=$((free+1)); else free=0; fi
  sleep 10
done
echo "idle at $(date +%H:%M)"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/hwopt/fused_pass_bench.py --rows 1,16,32,64 \
  --configs 128x256x4n,128x256x4,64x512x4,128x512x4,64x256x4,128x512x8 --secs 2 2>&1 | grep -v Warn
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/hwopt/rows_stack_bench.py --rows 1,16,32,64 --modes kn 2>&1 | grep -E "^[0-9]|GB"
echo "done at $(date +%H:%M)"
