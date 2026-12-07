#!/bin/bash
# HWOPT search round $ROUND, 3090 Ti: bench + capture + sim build of the picked variants (data/hwopt/search/round_${ROUND}_vars.txt).
# Yields to other users (idle check before every step; each step takes the GPU lock). Unit oops-hwopt-r${ROUND}-bench.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/e1; F=data/hwopt/search/round_${ROUND}_vars.txt
idle() { while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 120; done; }
until [ -f $F ]; do sleep 120; done
for v in $(cat $F); do
  d=models/hwopt/$v; t=$v
  [ -f $O/bench_$t.log ] && grep -q "| int8 | yes | 4096" $O/bench_$t.log || { idle; echo "[$(date +%T)] bench $v"
    $PY scripts/bench_fast.py --model $d --precisions int8 --depths 4096 --label hwopt_$t > $O/bench_$t.log 2>&1; echo "bench $v exit $?"; }
  tag=hw_$t
  [ -f data/gpuviz/$tag/clean/profile.sqlite ] || { idle; echo "[$(date +%T)] capture $tag"
    $PY scripts/gpuviz/capture.py --tag $tag --model $d --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_$t.log 2>&1; echo "capture $tag exit $?"; }
  [ -f data/gpuviz/$tag/clean/profile.sqlite ] && [ ! -f data/gpuviz/$tag/sim_report.json ] && { $PY scripts/gpuviz/build.py --tag $tag --label "Qwen3.5-4B variant $v" --train-tag 4b_int8,4b_int8_d2k,4b_int8_d8k --no-write > $O/build_$tag.log 2>&1; echo "build $tag exit $?"; }
done
echo "=== round $ROUND bench done $(date)"
