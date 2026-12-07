#!/bin/bash
# 11-11: cost of a T = 8 verify cycle (n-gram hits verify 7 drafts) vs T = 4 (k3), 4k. MTP-k7 here = same verify width.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-prof32k || systemctl --user is-active --quiet oops-gemvwide; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
$PY scripts/profile_decode.py --tag 35b_int4_4k_k7 --model $M35 --qckpt $Q --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs k3,k7 --n-new 192 --k-max 7 --min-free 22 > data/measurements/profiles/35b_int4_4k_k7.log 2>&1; echo "prof exit $?"
echo "=== ALL DONE $(date)"
