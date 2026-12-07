#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
while systemctl --user is-active -q q3-pickspeed; do sleep 30; done
for nk in "q3p_4B_g75_V96_k3 3" "q3p_4B_f75_V64_k3 3" "q3p_2B_g75_V64_k3 3"; do set -- $nk
  .venv/bin/python scripts/hwopt/group_bench.py --tune --label rt_q3_$1 --model models/hwopt/rtq3/$1 --grid "1,1" --ks $2 --modes indep > data/hwopt/rt/logs/group_rt_q3_$1.log 2>&1; echo "$1 rc $?"
done
echo "=== q3 picks 2 done"
