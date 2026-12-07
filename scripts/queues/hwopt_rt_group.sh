#!/bin/bash
# Runtime gap 1 (2026-11-21): grouped decode cycles (ParScale P x PLT loops K) with scripts/hwopt/group_bench.py on the 3090 Ti.
#  1. consistency: P=K=1 on 8 captured held-out designs (harness vs GPU·viz capture)      -> data/hwopt/rt/group/chk_<n>.jsonl
#  2. calibration: cal00-07 + moecal00-03, (P,K) grid x k {0,3} x {plt, indep}            -> rtcal_g_<n>.jsonl
#  3. held-out: group_sets.json (4 v2 picks + 10 frontier), own (P,K,k) + (1,1,k), both modes -> rt_g_<n>.jsonl
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs; G=data/hwopt/rt/group
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 60; done; }
gb() { local lab=$1; shift; [ -s $G/$lab.jsonl ] && { echo "skip $lab"; return; }; idle; echo "[$(date +%T)] $lab"; $PY scripts/hwopt/group_bench.py --label $lab "$@" > $O/group_$lab.log 2>&1; echo "$lab rc $?"; }
for spec in rt/tiny_odd1 rt/small_al1 rt/small_odd0 rt/mid_al2 rt/mid_odd2 rt/large_al1 rt/nv1 rtmoe/moe05; do
  n=${spec#*/}; xa=""; [ "${spec%%/*}" = rtmoe ] && xa="--moe-fmt int8"
  gb chk_$n --model models/hwopt/$spec --grid "1,1" --ks 0,3 $xa
done
GRID="1,1;1,2;1,4;2,1;4,1;2,2;2,4"
for n in cal00 cal01 cal02 cal03 cal04 cal05 cal06 cal07; do gb rtcal_g_$n --model models/hwopt/rtcal/$n --grid "$GRID" --ks 0,3 --modes plt,indep; done
for n in moecal00 moecal01 moecal02 moecal03; do gb rtcal_g_$n --model models/hwopt/rtmoecal/$n --grid "$GRID" --ks 0,3 --modes plt,indep --moe-fmt int8; done
$PY -c "import json;[print(r['name'],r['run']['P'],r['run']['K'],r['run']['k'],int('E' in r['design'])) for r in json.load(open('data/hwopt/rt/group_sets.json'))]" > /tmp/gsets_$$.txt
while read n P K k moe; do
  xa=""; [ "$moe" = 1 ] && xa="--moe-fmt int8"
  gb rt_g_$n --model models/hwopt/rtg/$n --grid "1,1;$P,$K" --ks $k --modes plt,indep $xa
done < /tmp/gsets_$$.txt
echo "=== group done $(date)"
