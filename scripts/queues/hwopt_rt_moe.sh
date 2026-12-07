#!/bin/bash
# Runtime-model MoE + wide-GDN sets (2026-11-20): GPU·viz captures of data/hwopt/rt/moe_sets.json designs.
# Calibration -> tag rtcal_<name>, held-out -> rt_<name>. Dense ones get a GEMV tuning pass first (bench_fast). Yields to other users.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 60; done; }
$PY -c "import json;[print(p['name'],p['set'],p['dir'],p['ctx'],int('E' in p['design'])) for p in json.load(open('data/hwopt/rt/moe_sets.json'))]" > /tmp/moe_sets_$$.txt
while read name set dir ctx moe; do
  M=models/hwopt/$dir/$name; tag=$([ "$set" = cal ] && echo rtcal_$name || echo rt_$name)
  [ -f data/gpuviz/$tag/clean/meta.json ] && { echo "skip $tag"; continue; }
  xa=""
  if [ "$moe" = 1 ]; then xa="--moe-fmt int8"; else
    idle; echo "[$(date +%T)] bench $name"; $PY scripts/bench_fast.py --model $M --precisions int8 --depths $ctx --label $tag > $O/bench_$tag.log 2>&1; echo "bench rc $?"
  fi
  rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag ctx $ctx"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 $xa --depth $ctx --with-clean --min-free 21 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done < /tmp/moe_sets_$$.txt
echo "=== moe sets done $(date)"
