#!/bin/bash
# Runtime-model held-out set (2026-11-19): tune + bench, GPU·viz capture (plain + k3) at 4k for every design in
# models/hwopt/rt; 32k captures for one design per stratum; row-batched weight passes for 8 designs. Yields to other users.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 60; done; }
names=$(ls models/hwopt/rt)
for n in $names; do
  M=models/hwopt/rt/$n; tag=rt_$n
  [ -f data/gpuviz/$tag/clean/meta.json ] && { echo "skip $tag"; continue; }
  idle; echo "[$(date +%T)] bench $n"; $PY scripts/bench_fast.py --model $M --precisions int8 --depths 4096 --label rt_$n > $O/bench_$n.log 2>&1; echo "bench rc $?"
  rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done
echo "=== 4k captures done $(date)"
for n in $(ls models/hwopt/rt | grep '0$'); do
  M=models/hwopt/rt/$n; tag=rt_${n}_32k
  [ -f data/gpuviz/$tag/clean/meta.json ] && continue
  rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 --depth 32768 --with-clean --min-free 21 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done
echo "=== 32k captures done $(date)"
for n in tiny_al1 small_odd0 small_al1 mid_al0 mid_odd2 large_al1 large_odd0 large_odd2; do
  D=$($PY -c "import json;print(json.dumps([p['design'] for p in json.load(open('data/hwopt/rt/holdout.json')) if p['name']=='$n'][0]))")
  idle; echo "[$(date +%T)] rows $n"; $PY scripts/hwopt/rows_stack_bench.py --rows 1,4,16,32,64,128 --design "$D" --out data/hwopt/rt/rows_$n.json > $O/rows_$n.log 2>&1; echo "rows $n rc $?"
done
echo "=== all done $(date)"
