#!/bin/bash
# Runtime gap 2 (2026-11-21): draft cost for k != 3. Re-capture 8 held-out designs at 4k with plain,k1,k2,k5,k7
# -> tags rt_<name>_k (held-out, never fitted unless moved to rtcal_). Yields to other users. Never deletes *.npy.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 60; done; }
for spec in rt/tiny_odd1 rt/small_al1 rt/small_odd0 rt/mid_al2 rt/mid_odd2 rt/large_al1 rt/nv1 rtmoe/moe05; do
  n=${spec#*/}; M=models/hwopt/$spec; tag=rt_${n}_k; xa=""
  [ "${spec%%/*}" = rtmoe ] && xa="--moe-fmt int8"
  [ -f data/gpuviz/$tag/clean/meta.json ] && { echo "skip $tag"; continue; }
  idle; echo "[$(date +%T)] capture $tag"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 $xa --depth 4096 --with-clean --min-free 21 --configs plain,k1,k2,k5,k7 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done
echo "=== ksweep done $(date)"
