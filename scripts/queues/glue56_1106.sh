#!/bin/bash
cd /u/proj/oops
while systemctl --user is-active --quiet oops-split; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
echo "=== start $(date)"
.venv/bin/python scripts/bench_moe_glue.py --T 5,6 --part router,topk,combine > data/measurements/ab_1106/glue56.log 2>&1; echo "glue exit $?"
echo "=== ALL DONE $(date)"
