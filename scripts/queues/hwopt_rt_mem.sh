#!/bin/bash
# Runtime gap 6 (2026-11-21): product-key memory layer cost over 4 shapes x rows -> data/hwopt/rt/mem/<d>_<slots>.json
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
PY=.venv/bin/python
idle() { local u c; while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); c=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | grep -c .); [ "$u" -lt 1000 ] && [ "$c" = "0" ] && return; sleep 60; done; }
while systemctl --user is-active -q hwopt-rt-group; do sleep 120; done
for s in "896 262144" "1536 1048576" "2304 4194304" "3072 4194304"; do
  set -- $s; f=data/hwopt/rt/mem/$1_$2.json; [ -s $f ] && continue
  idle; $PY scripts/hwopt/memory_layer_bench.py --d $1 --slots $2 --rows 1,2,4,8,16,32,64 --out $f; echo "mem $1 $2 rc $?"
done
echo "=== mem done $(date)"
