#!/bin/bash
# 0.8B combos (DoE wave 4) first, then the long drop10 run (q3_long.sh): 3090 Ti
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OOPS_EVAL_GPU_ANY=1
while [ ! -f data/hwopt/q3/data_long/meta.json ]; do sleep 30; done      # let the long-run data build finish
systemctl --user stop q3-long
rm -rf data/hwopt/q3/runs/08B_drop10_long
.venv/bin/python scripts/hwopt/q3_run.py --wave 4 >> data/hwopt/q3/logs/wave4_3090ti.log 2>&1
echo COMBOSDONE >> data/hwopt/q3/logs/wave4_3090ti.log
exec /u/proj/oops/scripts/queues/q3_long.sh
