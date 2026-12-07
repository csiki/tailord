#!/bin/bash
# Time the qmodel3 v2 picks (random-weight dirs of the exact architecture) on the 3090 Ti, tuned grouped-cycle harness.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
$PY -c "import json;[print(r['name'],r['run']['k']) for r in json.load(open('data/hwopt/rt/q3_picks_sets.json'))]" > /tmp/q3p_$$.txt
while read n k; do
  $PY scripts/hwopt/group_bench.py --tune --label rt_q3_$n --model models/hwopt/rtq3/$n --grid "1,1" --ks $k --modes indep > data/hwopt/rt/logs/group_rt_q3_$n.log 2>&1; echo "$n rc $?"
done < /tmp/q3p_$$.txt
echo "=== q3 picks done"
