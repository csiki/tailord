#!/bin/bash
# HWOPT: extend the 4B teacher store (data/qad/tl_t4b.npy) from 3906 to all 15623 pool sequences (32M tokens) so
# round-2 heals can use 20M+ tokens. 3090 Ti (bf16 4B teacher, ~5.9k tok/s), yields to other users; unit oops-hwopt-teacher.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
idle() { while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 120; done; }
while systemctl --user is-active --quiet oops-hwopt-recap; do sleep 60; done
for try in $(seq 1 40); do
  done_=$($PY -c "import json;print(json.load(open('data/qad/tl_t4b.json'))['done'])")
  [ "$done_" -ge 15623 ] && { echo "teacher store complete ($done_)"; break; }
  idle; echo "[$(date +%T)] teacher chunk $try (done $done_)"
  $PY scripts/qad/teacher_logits.py --teacher models/hf/Qwen3.5-4B-Base --name t4b --n 15623 --budget-min 44 >> logs/hwopt/teacher.log 2>&1; echo "rc $?"
done
echo "=== teacher done $(date)"
