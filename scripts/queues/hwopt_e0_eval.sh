#!/bin/bash
# HWOPT pilot E0: full inner-eval v3 of the Qwen3.5 Base anchors (0.8B, 2B, 9B) in bf16 on the A6000.
# Quality-only run; the 4B parent report already exists (data/evals/v3/qwen35_4b_base_bf16.json, 3090 Ti).
# Unit oops-hwopt-e0-eval. Resumable: the runner exits 3 after each --budget-min chunk; loop until rc 0.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OOPS_GPU_SHARE=1 OOPS_EVAL_GPU_ANY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
echo "=== E0 eval start $(date)"
for m in ${MODELS:-0.8B 2B 9B}; do
  d=models/hf/Qwen3.5-${m}-Base; out=data/evals/v3/qwen35_${m//./}_base_bf16.json
  [ -f $out ] && { echo "have $out"; continue; }
  until [ -f $d/model.safetensors ] || [ -f $d/model.safetensors.index.json ]; do echo "waiting for $d weights"; sleep 60; done
  for try in $(seq 1 12); do
    echo "== $m chunk $try $(date +%T)"
    $PY scripts/run_inner_eval_v3.py $d --out $out --no-ifeval --budget-min 44; rc=$?
    echo "rc $rc"
    [ $rc -eq 0 ] && break
    [ $rc -eq 3 ] || sleep 60
  done
done
echo "=== E0 eval done $(date)"
