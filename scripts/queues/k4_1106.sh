#!/bin/bash
# 11-06: 35B k4 cliff (T = 5 -> G*T = 40 -> GP 64 attention tile): attention config microbench + nsys profile of k4.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-tunedraft; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
KVH=2 $PY scripts/bench_attn_step.py --ctx 4096,32768 --T 4,5,6 --cfg '[{}, {"num_stages": 2}, {"block_n": 16}, {"block_n": 16, "num_stages": 2}, {"num_warps": 4}, {"num_warps": 4, "num_stages": 2}]' > $O/attn_t5.log 2>&1; echo "attn exit $?"
$PY scripts/profile_decode.py --tag 35b_int4_4k_k4 --model $M35 --qckpt $Q --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs k3,k4 --n-new 192 --k-max 5 --min-free 22 > data/measurements/profiles/35b_int4_4k_k4.log 2>&1; echo "prof exit $?"
echo "=== ALL DONE $(date)"
