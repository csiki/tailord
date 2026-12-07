#!/bin/bash
# 11-11 single-agent: n-gram suffix drafter on agent replay (held-out OpenHands), head8 (served) and head4 builds.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ngram_1111; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
echo "=== start $(date)"
for h in head8 head4; do
  C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_${h}_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
  $PY scripts/replay_bench.py $C --turns 24 --temps 0,1 --configs k3,k3:ng=12,k3:ng=6,auto:ng=12 --out $O/replay_$h.json \
    > $O/replay_$h.log 2>&1; echo "replay $h exit $?"
done
echo "=== ALL DONE $(date)"
