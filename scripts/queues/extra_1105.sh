#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M=models/hf/Qwen3.6-35B-A3B; O=data/measurements/final_1105
Q4=$D/runs/gptq_int4/qweights_head4_mtpq.pt
echo "=== profile 35B defaults $(date +%T)"
$PY scripts/profile_decode.py --tag 35b_int4_4k_1105 --model $M --qckpt $D/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs plain,k3 --n-new 192 --k-max 3 --min-free 22 > data/measurements/profiles/35b_int4_4k_1105.log 2>&1; echo "exit $?"
echo "=== head4 + kv8 long $(date +%T)"
OOPS_KV=int8 $PY scripts/bench_spec.py --model $M --qckpt $Q4 --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --depths 32768,131072 --contexts 3 --n-new 256 --temps 0,1 --configs plain,k3 --label 35b_head4_kv8 > $O/35b_head4_kv8_long.log 2>&1; echo "exit $?"
echo "=== DONE $(date)"
