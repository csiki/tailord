#!/bin/bash
# 11-06 full stack (GDN replay2 rolled, attention new-key dot tile + stages 3, combine_rows 64/64/1 everywhere,
# router configs, top-k 1 warp at T=1): bench + nsys profile. Compare with data/measurements/ab_1106/*_old.log.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--contexts 3 --n-new 256 --temps 0,1 --configs plain,k3"
M="--model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3"
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
$PY scripts/bench_spec.py $M --qckpt $Q --precision int4 --depths 4096,32768 $C --label 35b_int4_stack > $O/35b_int4_stack.log 2>&1; echo "35b exit $?"
$PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 3 --depths 4096,32768 $C --label 4b_int8_stack > $O/4b_int8_stack.log 2>&1; echo "4b exit $?"
OOPS_KV=int8 $PY scripts/bench_spec.py $M --qckpt $Q --precision int4 --depths 32768,131072 $C --label 35b_int4_kv8_stack > $O/35b_int4_kv8_stack.log 2>&1; echo "35b kv8 exit $?"
$PY scripts/profile_decode.py --tag 35b_int4_4k_stack --model $M35 --qckpt $Q --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs plain,k3 --n-new 192 --k-max 3 --min-free 22 > data/measurements/profiles/35b_int4_4k_stack.log 2>&1; echo "prof exit $?"
echo "=== ALL DONE $(date)"
