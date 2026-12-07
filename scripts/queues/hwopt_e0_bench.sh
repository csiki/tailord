#!/bin/bash
# HWOPT pilot E0, 3090 Ti side: int8 decode bench + GPU·viz capture (4k) + aten shapes for the Qwen3.5 Base anchors
# 0.8B / 2B / 9B, then cross-model simulator builds (each anchor predicted from the other anchors + the 4B).
# Unit oops-hwopt-e0-bench. Does not start before $START (epoch s; user: another agent has the 3090 Ti first), and
# before every step waits until the card is idle (< 1 GB used by others); every step also takes the GPU lock itself.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
O=data/hwopt/e0; mkdir -p $O
idle() { while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 120; done; }
echo "=== E0 bench queue: holding until $(date -d @${START:-0})"
while [ $(date +%s) -lt ${START:-0} ]; do sleep 60; done
for m in ${MODELS:-0.8B 2B 9B}; do
  d=models/hf/Qwen3.5-${m}-Base; t=${m//./}
  until [ -f $d/model.safetensors ] || [ -f $d/model.safetensors.index.json ]; do echo "waiting for $d"; sleep 60; done
  [ -f $O/bench_$t.log ] && grep -q "| int8 | yes | 32768" $O/bench_$t.log || {
    idle; echo "[$(date +%T)] bench $m"
    $PY scripts/bench_fast.py --model $d --precisions int8 --depths 4096,32768 --label hwopt_$t > $O/bench_$t.log 2>&1; echo "bench $m exit $?"; }
  tag=hw_${t}_int8
  [ -f data/gpuviz/$tag/clean/profile.sqlite ] || {
    idle; echo "[$(date +%T)] capture $tag"
    $PY scripts/gpuviz/capture.py --tag $tag --model $d --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_$t.log 2>&1; echo "capture $tag exit $?"; }
  [ -f data/gpuviz/$tag/shapes.json ] || {
    idle; echo "[$(date +%T)] shapes $tag"
    $PY scripts/gpuviz/shapes.py --tag $tag --model $d --precision int8 --depth 4096 --min-free 21 > $O/shapes_$t.log 2>&1; echo "shapes $tag exit $?"; }
done
# cross-model simulator builds (CPU): each anchor predicted from a sim fitted on the OTHER anchors + the 4B captures
ALL="hw_08B_int8 hw_2B_int8 hw_9B_int8"
for tag in $ALL; do
  others=$(echo "$ALL 4b_int8 4b_int8_d2k 4b_int8_d8k" | tr ' ' '\n' | grep -v "^$tag$" | paste -sd,)
  echo "[$(date +%T)] build $tag (train on $others)"
  $PY scripts/gpuviz/build.py --tag $tag --label "Qwen3.5 $tag anchor" --train-tag $others > $O/build_$tag.log 2>&1; echo "build $tag exit $?"
  $PY scripts/gpuviz/build.py --tag $tag --label "Qwen3.5 $tag anchor" --train-tag 4b_int8,4b_int8_d2k,4b_int8_d8k --no-write > $O/build_${tag}_from4b.log 2>&1; echo "build-from-4b $tag exit $?"
done
echo "=== E0 bench queue done $(date)"
