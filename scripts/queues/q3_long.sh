#!/bin/bash
# long-horizon healing run (healing-curve form test): 0.8B drop10, 2B-token schedule, local 3090 Ti
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=true OOPS_EVAL_GPU_ANY=1
L=data/hwopt/q3/logs/long.log
[ -f data/hwopt/q3/data_long/meta.json ] || .venv/bin/python scripts/hwopt/q3_data_long.py --tokens 2.05e9 >> $L 2>&1 || exit 1
R=08B_drop10_long
CK=200e6,400e6,800e6,1.2e9,1.6e9,2e9
for i in 1 2 3; do
  .venv/bin/python scripts/hwopt/q3_train.py --run $R --parent models/hf/Qwen3.5-0.8B-Base --ops '[{"op":"depth_drop","frac":0.1}]' \
    --tokens 2e9 --ckpts $CK --val-every 25e6 --state-every 50e6 --data-dir data/hwopt/q3/data_long >> $L 2>&1 && break
  echo "[long] train exit $?, retry $i" >> $L; sleep 300
done
.venv/bin/python scripts/hwopt/q3_eval.py $R --ckpts 0,200M,400M,800M,1200M,1600M,2000M >> $L 2>&1
echo LONGDONE >> $L
