#!/bin/bash
# 11-06: 4B int8 adaptive k with ceiling 4 / 5 (OOPS_AUTO_KMAX) vs fixed k3 / k4 / k5.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-k4; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106
echo "=== start $(date)"
for km in 4 5; do
OOPS_AUTO_KMAX=$km $PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 5 --depths 4096,32768 --contexts 3 --n-new 256 \
  --temps 0,1 --configs k3,k4,k5,auto --label 4b_auto$km > $O/4b_int8_auto$km.log 2>&1; echo "auto$km exit $?"
done
echo "=== ALL DONE $(date)"
