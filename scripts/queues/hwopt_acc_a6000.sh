#!/bin/bash
# Runtime gap 3 (2026-11-21): MTP acceptance per draft depth, temperature, text type, model size (A6000, shared;
# acceptance is hardware independent, tok/s from these runs is NOT used). Results: data/measurements/spec_decode/ (labels acc_*).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/acc/logs
G="--configs k1,k2,k3,k5,k7 --temps 0,0.7,1 --n-new 256 --k-max 7 --sources prose,code,math,chat"
for m in 0.8B 2B 4B 9B; do
  $PY scripts/bench_spec.py --model models/hf/Qwen3.5-$m-Base --precision int8 --qckpt none --depths 4096 --contexts 24 $G --label acc_$m > $O/acc_${m}_4k.log 2>&1; echo "$m 4k rc $?"
  $PY scripts/bench_spec.py --model models/hf/Qwen3.5-$m-Base --precision int8 --qckpt none --depths 32768 --contexts 8 $G --light-state --label acc_${m}_32k > $O/acc_${m}_32k.log 2>&1; echo "$m 32k rc $?"
done
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps
C="--model models/hf/Qwen3.6-35B-A3B --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state"
$PY scripts/bench_spec.py $C --depths 4096 --contexts 24 $G --label acc_35B > $O/acc_35B_4k.log 2>&1; echo "35B 4k rc $?"
echo "=== acc done $(date)"
