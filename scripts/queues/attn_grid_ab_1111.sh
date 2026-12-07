#!/bin/bash
# 11-11: attention row-chunk grid (OOPS_ATTN_SPLIT=2, new default) vs sequential chunks (=1) on agent replay.
# Affects only verify widths T > 4 (n-gram cycles, k >= 4). k3 = control (T = 4: identical kernel).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/kernel_1111
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
echo "=== start $(date)"
for m in 1 2; do
  OOPS_ATTN_SPLIT=$m $PY scripts/replay_bench.py $C --turns 24 --temps 0,1 --configs k3,k3:ng=6,k4:ng=6,k4 --out $O/replay_split$m.json \
    > $O/replay_split$m.log 2>&1; echo "split $m exit $?"
done
echo "=== ALL DONE $(date)"
