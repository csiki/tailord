#!/bin/bash
# 11-10 Q5 (plan/FINETUNE.md): MTP self-distillation, offline. Baseline acceptance emulation, then run1.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-mtpdump; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
echo "=== start $(date)"
$PY scripts/mtp_sd/train.py --data data/mtp_sd/v1 --eval-only --eval-quant int8,int4; echo "baseline exit $?"
$PY scripts/mtp_sd/train.py --data data/mtp_sd/v1 --out data/mtp_sd/run1 --epochs 2 --lr 3e-5 --eval-quant int8; echo "run1 exit $?"
echo "=== ALL DONE $(date)"
