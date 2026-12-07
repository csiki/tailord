#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
M35=models/hf/Qwen3.6-35B-A3B; Q35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt
O=data/measurements/profiles
while systemctl --user is-active --quiet oops-rerun; do sleep 60; done
OOPS_MOE_PATH=v2 .venv/bin/python scripts/profile_decode.py --tag 35b_int4_4k_v2 --model $M35 --qckpt $Q35 --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs plain,k3 --n-new 192 --k-max 3 --min-free 22 > $O/35b_int4_4k_v2.log 2>&1; echo "exit $?"
