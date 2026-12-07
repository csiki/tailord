#!/bin/bash
# 11-06: serving-time top-k (HF MoE handbook §4, Chen & Yao denominator) on the 35B int4 build: quality, then speed.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/served_k; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
$PY scripts/served_k/quality.py > $O/quality.log 2>&1; echo "quality exit $?"
C="--contexts 3 --n-new 256 --temps 0,1 --configs k3"
for kk in 8/0 6/16 5/16 4/16; do
  k1=${kk%/*}; k2=${kk#*/}
  OOPS_MOE_K=$k1 OOPS_MOE_KDEN=$k2 $PY scripts/bench_spec.py --model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state \
    --qckpt $Q --precision int4 --depths 4096,32768 $C --label 35b_int4_k${k1}d${k2} > $O/speed_k${k1}d${k2}.log 2>&1
  echo "speed $kk exit $?"
done
echo "=== ALL DONE $(date)"
