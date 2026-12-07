#!/bin/bash
# MTP heads v2 init (MoE -> parent dense MLP; dmodel -> parent MTP sliced to the kept channels), 12-01
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
for r in 08B_dm875 08B_dm75 08B_moe8k2 08B_moe8k4 08B_moe8k2_seed7; do
  c=data/hwopt/q3/runs/$r/ckpt_200M
  [ -f $c/mtp_v1.json ] || cp $c/mtp.json $c/mtp_v1.json
  .venv/bin/python scripts/hwopt/q3_mtp.py --ckpt $c --tokens 20e6 >> data/hwopt/q3/logs/mtp_redo2.log 2>&1 || echo "$r failed" >> data/hwopt/q3/logs/mtp_redo2.log
done
echo ALLDONE >> data/hwopt/q3/logs/mtp_redo2.log
