#!/bin/bash
# 11-06: attention causal row-chunk split (G*T > 32) -> 35B k4 / k5 re-bench.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-auto4b; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
M="--model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 5 --qckpt $Q --precision int4"
echo "=== start $(date)"
KVH=2 $PY scripts/bench_attn_step.py --ctx 4096,32768 --T 4,5,6,8 > $O/attn_split.log 2>&1; echo "attn exit $?"
$PY scripts/bench_spec.py $M --depths 4096,32768 --contexts 3 --n-new 256 --temps 0,1 --configs k3,k4,k5,auto --label 35b_split > $O/35b_int4_split.log 2>&1; echo "35b exit $?"
OOPS_KV=int8 $PY scripts/bench_spec.py $M --depths 32768,131072 --contexts 3 --n-new 256 --temps 0 --configs k3,k4,auto --label 35b_kv8_split > $O/35b_int4_kv8_split.log 2>&1; echo "kv8 exit $?"
$PY scripts/profile_decode.py --tag 35b_int4_4k_k4split --model $M35 --qckpt $Q --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs k4 --n-new 192 --k-max 5 --min-free 22 > data/measurements/profiles/35b_int4_4k_k4split.log 2>&1; echo "prof exit $?"
echo "=== ALL DONE $(date)"
