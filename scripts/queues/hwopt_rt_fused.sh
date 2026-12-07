#!/bin/bash
# Fused R > 8 row path (rows_gemm epilogue: residual + SwiGLU, repacked [up; gate]) - re-measure every dense grouped run (--tune).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; O=data/hwopt/rt/logs; G=data/hwopt/rt/group
gb() { local lab=$1; shift; [ -s $G/$lab.jsonl ] && return; echo "[$(date +%T)] $lab"; $PY scripts/hwopt/group_bench.py --tune --label $lab "$@" > $O/group_$lab.log 2>&1; echo "$lab rc $?"; }
GRID="1,1;1,2;1,4;2,1;4,1;2,2;2,4"
for n in cal00 cal01 cal02 cal03 cal04 cal05 cal06 cal07; do gb rtcal_g_$n --model models/hwopt/rtcal/$n --grid "$GRID" --ks 0,3 --modes plt,indep; done
for n in frc00 frc01 frc03; do
  read P K k < <($PY -c "import json;r=[x for x in json.load(open('data/hwopt/rt/group_cal_sets.json')) if x['name']=='$n'][0]['run'];print(r['P'],r['K'],r['k'])")
  gb rtcal_g_$n --model models/hwopt/rtgc/$n --grid "1,1;1,2;1,4;2,2;$P,$K" --ks $k --modes plt,indep; done
for n in fr00 fr01 fr02 fr04 pick194h; do
  read P K k < <($PY -c "import json;r=[x for x in json.load(open('data/hwopt/rt/group_sets.json')) if x['name']=='$n'][0]['run'];print(r['P'],r['K'],r['k'])")
  gb rt_g_$n --model models/hwopt/rtg/$n --grid "1,1;$P,$K" --ks $k --modes plt,indep; done
gb rt_g_v3pick194 --model models/hwopt/rtg/v3pick194 --grid "2,4" --ks 3 --modes indep,plt
echo "=== fused done $(date)"
