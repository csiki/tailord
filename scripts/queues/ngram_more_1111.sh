#!/bin/bash
# 11-11: n-gram drafter (a) full-context history window on agent replay, ng 6/8; (b) non-agent text (FineWeb bench_spec)
# k3 vs k3:ng=6, so a default-on does not cost plain-text speed (n-gram mode syncs the host every cycle).
cd /u/proj/oops
while systemctl --user is-active --quiet oops-ngexact; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ngram_1111
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
echo "=== start $(date)"
OOPS_NGRAM_WINDOW=65536 $PY scripts/replay_bench.py $C --turns 24 --temps 0,1 --configs k3,k3:ng=6,k3:ng=8 \
  --out $O/window_head8.json > $O/window_head8.log 2>&1; echo "window exit $?"
$PY scripts/bench_spec.py $C --depths 4096,32768 --contexts 4 --n-new 256 --temps 0,1 --configs k3,k3:ng=6 \
  --label ngram_fw > $O/bench_spec_fw.log 2>&1; echo "bench_spec exit $?"
echo "=== ALL DONE $(date)"
