#!/bin/bash
# Runtime-model calibration sweep (training only, 2026-11-19): tune + capture every models/hwopt/rtcal design at its
# context from data/hwopt/rt/sweep.json. Starts after the held-out queue; yields to other users.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs
while systemctl --user is-active -q oops-hwopt-rt-holdout; do sleep 60; done
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 60; done; }
for n in $(ls models/hwopt/rt); do     # retry held-out designs that failed (nv clamped to <= 32)
  M=models/hwopt/rt/$n; tag=rt_$n
  [ -f data/gpuviz/$tag/clean/meta.json ] && continue
  idle; echo "[$(date +%T)] bench $n (retry)"; $PY scripts/bench_fast.py --model $M --precisions int8 --depths 4096 --label rt_$n > $O/bench_$n.log 2>&1; echo "bench rc $?"
  rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done
for n in $(ls models/hwopt/rtcal); do
  M=models/hwopt/rtcal/$n; tag=rtcal_$n
  ctx=$($PY -c "import json;print([p['ctx'] for p in json.load(open('data/hwopt/rt/sweep.json')) if p['name']=='$n'][0])")
  [ -f data/gpuviz/$tag/clean/meta.json ] && { echo "skip $tag"; continue; }
  idle; echo "[$(date +%T)] bench $n ctx $ctx"; $PY scripts/bench_fast.py --model $M --precisions int8 --depths $ctx --label $tag > $O/bench_$tag.log 2>&1; echo "bench rc $?"
  rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 --depth $ctx --with-clean --min-free 21 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done
echo "=== cal done $(date)"
