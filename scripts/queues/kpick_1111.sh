#!/bin/bash
# 11-11: after the T>4 attention grid fix, pick served k with n-gram 6: k3 / k4 / k5 / auto, 48 turns, T 0 and 1.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/kernel_1111
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
echo "=== start $(date)"
$PY scripts/replay_bench.py $C --turns 48 --temps 0,1 --configs k3:ng=6,k4:ng=6,k5:ng=6,auto:ng=6 --out $O/replay_kpick.json \
  > $O/replay_kpick.log 2>&1; echo "exit $?"
echo "=== ALL DONE $(date)"
