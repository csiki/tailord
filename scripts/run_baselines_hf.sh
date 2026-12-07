#!/bin/bash
# One process per (model, mode, depth): compiled graphs / static caches are not freed reliably in-process.
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
# no inductor subprocess pool: its workers open CUDA contexts that the guard would flag as foreign
export TORCHINDUCTOR_COMPILE_THREADS=1
for m in "$@"; do for mode in static_compile dynamic_eager; do for d in 0 4096 32768; do
  timeout 1800 .venv/bin/python scripts/run_baselines_hf.py "$m" --modes $mode --depths $d 2>&1 | grep -E 'tok/s|Error|error' | grep -v -i warn | tail -3
done; done; done
