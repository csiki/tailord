#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; D=models/tailord/qwen38_27b_3090ti; Q=/u/proj/oops/$D/runs/gptq_int4/qweights_head4.pt
[ -f $Q ] || $PY $D/scripts/gptq_dense.py --run runs/gptq_int4 --finalize --head int4 --gpu-free 18 >> $D/logs/gptq_head4.log 2>&1 || { echo "finalize failed"; exit 1; }
tail -2 $D/logs/gptq_head4.log
$PY $D/scripts/check_fast.py --qckpt $Q --precision int4 --ctx 4096 --n 128 --ks 1,3 --out $D/data/check_fast_head4.json > $D/logs/check_fast_head4.log 2>&1; echo "check exit $?"
grep -E "ref_vs_fast|^k|^auto" $D/logs/check_fast_head4.log | cut -c1-140
OOPS_PREFILL=fast $PY $D/scripts/bench_27b.py --model models/hf/Qwen3.8-27B --qckpt $Q --precision int4 --depths 4096,32768 --contexts 3 --n-new 256 --temps 0,1 --configs plain,k3,auto --light-state --label 27b_int4_head4 > data/measurements/final_1105/27b_int4_head4.log 2>&1; echo "bench exit $?"
echo "=== DONE $(date)"
