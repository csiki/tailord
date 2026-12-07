#!/bin/bash
# 11-09 X2a (plan/THROUGHPUT_NEXT.md): MoE expert cost for R independent rows (multi-stream), after X1.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-union-gate || systemctl --user is-active --quiet oops-deepk; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
echo "=== start $(date)"
$PY scripts/bench_moe_rows.py --R 1,2,4,8,16,32,64,128 --skew 0,1 --tag x2a; echo "x2a exit $?"
echo "=== ALL DONE $(date)"
