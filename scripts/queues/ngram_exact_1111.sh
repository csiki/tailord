#!/bin/bash
# 11-11: greedy exactness of the n-gram drafter on agent replay (tokens vs plain decode), served head8 build.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-ngsweep; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ngram_1111
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
echo "=== start $(date)"
$PY scripts/replay_bench.py $C --turns 24 --temps 0 --configs plain,k3,k3:ng=6,k3:ng=4 \
  --out $O/exact_head8.json > $O/exact_head8.log 2>&1; echo "exact exit $?"
echo "=== ALL DONE $(date)"
