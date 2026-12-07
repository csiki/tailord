#!/bin/bash
# Gap 1 round 3 (2026-11-21): frontier-region calibration (group_cal_sets.json, models/hwopt/rtgc/frc*):
#  GPU·viz capture (tuned, plain,k1,k3) -> rtcal_frc*, harness grid --tune -> rtcal_g_frc*; then the held-out harness
#  runs again with --tune (rt_g_*; round-2 files in data/hwopt/rt/group/old_v2).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs; G=data/hwopt/rt/group
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 60; done; }
gb() { local lab=$1; shift; [ -s $G/$lab.jsonl ] && { echo "skip $lab"; return; }; idle; echo "[$(date +%T)] $lab"; $PY scripts/hwopt/group_bench.py --tune --label $lab "$@" > $O/group_$lab.log 2>&1; echo "$lab rc $?"; }
$PY -c "import json;[print(r['name'],r['run']['P'],r['run']['K'],r['run']['k'],int('E' in r['design'])) for r in json.load(open('data/hwopt/rt/group_cal_sets.json'))]" > /tmp/gcal_$$.txt
while read n P K k moe; do
  M=models/hwopt/rtgc/$n; tag=rtcal_$n; xa=""
  if [ ! -f data/gpuviz/$tag/clean/meta.json ]; then
    if [ "$moe" = 1 ]; then xa="--moe-fmt int8"; else
      idle; $PY scripts/bench_fast.py --model $M --precisions int8 --depths 4096 --label $tag > $O/bench_$tag.log 2>&1; echo "bench $n rc $?"; fi
    rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag"
    $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 $xa --depth 4096 --with-clean --min-free 21 --configs plain,k1,k3 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
  fi
  [ "$moe" = 1 ] && xa="--moe-fmt int8"
  gb rtcal_g_$n --model $M --grid "1,1;1,2;1,4;2,2;$P,$K" --ks $k --modes plt,indep $xa
done < /tmp/gcal_$$.txt
$PY -c "import json;[print(r['name'],r['run']['P'],r['run']['K'],r['run']['k'],int('E' in r['design'])) for r in json.load(open('data/hwopt/rt/group_sets.json'))]" > /tmp/gsets_$$.txt
while read n P K k moe; do
  xa=""; [ "$moe" = 1 ] && xa="--moe-fmt int8"
  gb rt_g_$n --model models/hwopt/rtg/$n --grid "1,1;$P,$K" --ks $k --modes plt,indep $xa
done < /tmp/gsets_$$.txt
echo "=== group2 done $(date)"
