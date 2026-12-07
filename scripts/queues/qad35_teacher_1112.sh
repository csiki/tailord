#!/bin/bash
# 11-12: 35B drop-aware QAD (plan/FINETUNE.md Q1+Q4) step 1: bf16 parent top-64 teacher store on the A6000.
cd /u/proj/oops
export CUDA_VISIBLE_DEVICES=GPU-c26fff4f-ef6e-e375-f140-9467471c41b7 OOPS_GPU_SHARE=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
echo "=== start $(date)"
for args in "--name t35M --pool poolM" "--name t35 --pool pool --n 8000 --no-val"; do
  for try in $(seq 1 20); do
    $PY scripts/qad/teacher_logits_35b.py $args --bs 64 --budget-min 600; rc=$?
    echo "== $args try $try rc $rc $(date +%T)"; [ $rc -eq 3 ] || break
  done
done
echo "=== ALL DONE $(date)"
