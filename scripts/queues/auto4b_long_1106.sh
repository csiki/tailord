#!/bin/bash
# 11-06 evening: 4B int8 draft depth, longer run (8 contexts x 512 new) to decide the auto_k_max cap (3 today).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106
echo "=== start $(date)"
for km in 4 5; do
OOPS_AUTO_KMAX=$km $PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 5 --depths 4096,32768 --contexts 8 --n-new 512 \
  --temps 0,1 --configs k3,k4,auto --label 4b_autolong$km > $O/4b_int8_autolong$km.log 2>&1; echo "auto$km exit $?"
done
echo "=== ALL DONE $(date)"
