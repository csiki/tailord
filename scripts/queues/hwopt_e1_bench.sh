#!/bin/bash
# HWOPT pilot E1, 3090 Ti side: int8 decode bench (4k) + GPU·viz capture of the depth variants (timing does not depend
# on the heal, so the zero-shot variant dirs are used). Unit oops-hwopt-e1-bench; runs after oops-hwopt-e0-bench and
# yields to other users of the card (idle check before every step; every step takes the GPU lock itself).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
O=data/hwopt/e1; mkdir -p $O
idle() { while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 120; done; }
while systemctl --user is-active --quiet oops-hwopt-e0-bench; do sleep 120; done
VARS=${VARS:-"4b_drop17 4b_loop17 4b_drop17-18 4b_loop16-19 4b_drop16-18,20 4b_loop8-23"}
for v in $VARS; do
  d=models/hwopt/$v; t=${v//,/_}
  [ -f $O/bench_$t.log ] && grep -q "| int8 | yes | 4096" $O/bench_$t.log || {
    idle; echo "[$(date +%T)] bench $v"
    $PY scripts/bench_fast.py --model $d --precisions int8 --depths 4096 --label hwopt_$t > $O/bench_$t.log 2>&1; echo "bench $v exit $?"; }
  tag=hw_${t}
  [ -f data/gpuviz/$tag/clean/profile.sqlite ] || {
    idle; echo "[$(date +%T)] capture $tag"
    $PY scripts/gpuviz/capture.py --tag $tag --model $d --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_$t.log 2>&1; echo "capture $tag exit $?"; }
done
for v in $VARS; do
  tag=hw_${v//,/_}
  [ -f data/gpuviz/$tag/clean/profile.sqlite ] || continue
  echo "[$(date +%T)] build $tag (train on 4B captures)"
  $PY scripts/gpuviz/build.py --tag $tag --label "Qwen3.5-4B variant $v" --train-tag 4b_int8,4b_int8_d2k,4b_int8_d8k --no-write > $O/build_$tag.log 2>&1; echo "build $tag exit $?"
done
echo "=== E1 bench queue done $(date)"
