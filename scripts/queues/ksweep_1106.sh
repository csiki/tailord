#!/bin/bash
# 11-06: draft depth re-sweep on the 11-06 stack (cheaper verify: GDN replay2, attention dot tile).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
C="--contexts 3 --n-new 256 --temps 0,1 --configs k2,k3,k4,k5,auto"
echo "=== start $(date)"
$PY scripts/bench_spec.py --model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 5 --qckpt $Q --precision int4 \
  --depths 4096,32768 $C --label 35b_int4_ksweep > $O/35b_int4_ksweep.log 2>&1; echo "35b exit $?"
$PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 5 --depths 4096,32768 $C --label 4b_int8_ksweep > $O/4b_int8_ksweep.log 2>&1; echo "4b exit $?"
echo "=== ALL DONE $(date)"
