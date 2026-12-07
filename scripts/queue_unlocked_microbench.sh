#!/bin/bash
# After the 35B pipeline: P1 microbench on the unlocked 3090 Ti (gpu-unlock active since 2026-11-04) -> hw/3090ti_unlocked/
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while systemctl --user is-active --quiet oops-v3t; do sleep 120; done
echo "=== microbench unlocked $(date) clock: $(nvidia-smi -i 1 --query-gpu=clocks.sm,clocks.mem --format=csv,noheader)"
.venv/bin/python scripts/run_microbench.py --full --out hw/3090ti_unlocked/
echo "exit $? $(date)"
