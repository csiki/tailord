#!/bin/bash
# Measure the v3 search picks (grouped harness, tuned) on the 3090 Ti.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
$PY -c "import json;[print(r['name'],r['run']['P'],r['run']['K'],r['run']['k'],int('E' in r['design'])) for r in json.load(open('data/hwopt/rt/v3_picks_sets.json'))]" > /tmp/v3p_$$.txt
while read n P K k moe; do
  xa=""; [ "$moe" = 1 ] && xa="--moe-fmt int8"
  $PY scripts/hwopt/group_bench.py --tune --label rt_g_$n --model models/hwopt/rtg/$n --grid "$P,$K" --ks $k --modes indep,plt $xa > data/hwopt/rt/logs/group_rt_g_$n.log 2>&1; echo "$n rc $?"
done < /tmp/v3p_$$.txt
echo "=== v3 picks done"
