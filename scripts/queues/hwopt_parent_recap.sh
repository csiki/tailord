#!/bin/bash
# HWOPT: fresh same-day capture + bench of the parent (4B int8, 4k) as the drift baseline for the variant captures.
# Unit oops-hwopt-recap; after oops-hwopt-e3-bench; yields to other users of the 3090 Ti.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/e1
idle() { while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 120; done; }
while systemctl --user is-active --quiet oops-hwopt-e3-bench; do sleep 120; done
idle; echo "[$(date +%T)] bench parent"; $PY scripts/bench_fast.py --precisions int8 --depths 4096 --label hwopt_parent > $O/bench_4b_parent.log 2>&1; echo "bench exit $?"
idle; echo "[$(date +%T)] capture 4b_int8_r2"; $PY scripts/gpuviz/capture.py --tag 4b_int8_r2 --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_4b_parent.log 2>&1; echo "capture exit $?"
$PY scripts/gpuviz/build.py --tag 4b_int8_r2 --label "Qwen3.5-4B int8 recapture" --train-tag 4b_int8,4b_int8_d2k,4b_int8_d8k --no-write > $O/build_4b_int8_r2.log 2>&1; echo "build exit $?"
echo "=== recap done $(date)"
