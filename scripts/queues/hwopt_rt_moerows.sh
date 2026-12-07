#!/bin/bash
# MoE expert cost at R = 1..128 rows for 8 shapes (int8, independent routing) -> data/measurements/moe_rows/rt_moe_rows.jsonl
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while systemctl --user is-active -q oops-hwopt-rt-moe; do sleep 60; done
for sh in 8,1024,1536,2,int8 16,768,2048,4,int8 32,512,1024,4,int8 64,512,1024,8,int8 128,512,896,1,int8 128,256,1536,2,int8 16,2048,2048,2,int8 64,1280,2560,4,int8; do
  echo "[$(date +%T)] shape $sh"; .venv/bin/python scripts/bench_moe_rows.py --shape $sh --R 1,4,8,16,32,64,128 --skew 0 --tag rt_moe_rows 2>&1 | grep -v Warn | tail -3
done
echo "=== moe rows done $(date)"
