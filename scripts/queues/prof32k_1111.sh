#!/bin/bash
# 11-11: k3 cycle profile at 32k context (agent turns reach ~30k; 32k tok/s is 11% below 4k). Where does the extra
# time go (attention vs everything else)?  + attention step microbench at 4k/16k/32k, T = 4.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-gemvwide; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/kernel_1111
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
$PY scripts/profile_decode.py --tag 35b_int4_32k_stack --model $M35 --qckpt $Q --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 32768 --configs k3 --n-new 192 --k-max 3 --min-free 22 > data/measurements/profiles/35b_int4_32k_stack.log 2>&1; echo "prof exit $?"
KVH=2 $PY scripts/bench_attn_step.py --ctx 4096,16384,32768 --T 4 --cfg '[{}]' > $O/attn_t4.log 2>&1; echo "attn exit $?"
echo "=== ALL DONE $(date)"
