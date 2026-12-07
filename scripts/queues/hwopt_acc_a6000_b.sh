#!/bin/bash
# Gap 3 follow-up: 0.8B / 2B at 32k (first pass stopped at the short chat source).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/acc/logs
G="--configs k1,k2,k3,k5,k7 --temps 0,0.7,1 --n-new 256 --k-max 7 --sources prose,code,math,chat"
while systemctl --user is-active -q hwopt-acc-a6000; do sleep 120; done
for m in 0.8B 2B; do
  $PY scripts/bench_spec.py --model models/hf/Qwen3.5-$m-Base --precision int8 --qckpt none --depths 32768 --contexts 8 $G --light-state --label acc_${m}_32k > $O/acc_${m}_32k_b.log 2>&1; echo "$m 32k rc $?"
done
