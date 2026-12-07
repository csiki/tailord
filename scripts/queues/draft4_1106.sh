#!/bin/bash
# 11-06: int4 (RTN, re-quantized) ranked draft head (OOPS_DRAFT_FMT=int4) vs int8 rows. Lossless (verify full head).
cd /u/proj/oops
while systemctl --user is-active --quiet oops-ksweep1106; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
C="--contexts 3 --n-new 256 --temps 0,1 --configs k3,auto"
M="--model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 5 --qckpt $Q --precision int4"
echo "=== start $(date)"
for v in base d4; do
  E=""; [ $v = d4 ] && E="OOPS_DRAFT_FMT=int4"
  env $E $PY scripts/bench_spec.py $M --depths 4096,32768 $C --label 35b_$v > $O/35b_int4_draft_$v.log 2>&1; echo "35b $v exit $?"
  env $E $PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 5 --depths 4096,32768 $C --label 4b_$v > $O/4b_int8_draft_$v.log 2>&1; echo "4b $v exit $?"
done
echo "=== ALL DONE $(date)"
