#!/bin/bash
# 11-06: int4 draft head acceptance with a larger sample (8 contexts x 512 tokens, 4k, k3 greedy + T=1).
cd /u/proj/oops
while systemctl --user is-active --quiet oops-glue56; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
C="--contexts 8 --n-new 512 --temps 0,1 --configs k3 --depths 4096"
echo "=== start $(date)"
for v in base d4; do
  E=""; [ $v = d4 ] && E="OOPS_DRAFT_FMT=int4"
  env $E $PY scripts/bench_spec.py --model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --qckpt $Q --precision int4 $C --label 35b_acc_$v > $O/35b_int4_acc_$v.log 2>&1; echo "35b $v $?"
  env $E $PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 3 $C --label 4b_acc_$v > $O/4b_int8_acc_$v.log 2>&1; echo "4b $v $?"
done
echo "=== ALL DONE $(date)"
