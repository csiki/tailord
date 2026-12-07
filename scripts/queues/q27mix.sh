#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; QM=/u/proj/oops/models/tailord/qwen38_27b_3090ti/runs/gptq_mix/qweights_head8.pt; O=data/measurements/final_1105
echo "=== check mix $(date +%T)"
$PY models/tailord/qwen38_27b_3090ti/scripts/check_fast.py --qckpt $QM --precision int4 --ctx 4096 --n 128 --ks 1,2,3,5 --out models/tailord/qwen38_27b_3090ti/data/check_fast_mix.json > models/tailord/qwen38_27b_3090ti/logs/check_fast_mix.log 2>&1; echo "check exit $?"
grep -E "ref_vs_fast|^k|^auto" models/tailord/qwen38_27b_3090ti/logs/check_fast_mix.log | cut -c1-160
echo "=== bench mix $(date +%T)"
$PY models/tailord/qwen38_27b_3090ti/scripts/bench_27b.py --model models/hf/Qwen3.8-27B --qckpt $QM --precision int4 --depths 4096,32768 --contexts 3 --n-new 256 --temps 0,1 --configs plain,k3,auto --light-state --label 27b_mix > $O/27b_mix.log 2>&1; echo "bench exit $?"
echo "=== DONE $(date)"
