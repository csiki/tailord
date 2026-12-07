#!/bin/bash
# 11-10 X2a rerun with the engine's tuned up config (V=8, fast_moe.DEFAULT_MMA); the 11-10 09:22 run used default V=4.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-nativerr; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
echo "=== start $(date)"
.venv/bin/python scripts/bench_moe_rows.py --R 1,2,4,8,16,32,64,128 --skew 0,1 --tag x2a_v8 --up-cfg '{"V": 8}'; echo "x2a_v8 exit $?"
echo "=== ALL DONE $(date)"
