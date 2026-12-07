#!/bin/bash
# 11-06: tune the ranked draft head GEMV (B = 1) for 35B (int8 / int4) and 4B (int4); runs after oops-draft4.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-draft4; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
PY=.venv/bin/python
echo "=== start $(date)"
$PY scripts/tune_gemv_wide.py --model 35b --match N24576 --B 1 --space full --out data/measurements/gemv_draft_35b.json; echo "35b exit $?"
$PY scripts/tune_gemv_wide.py --model 4b8 --match N24576 --B 1 --space full --out data/measurements/gemv_draft_4b8.json; echo "4b8 exit $?"
$PY scripts/tune_gemv_wide.py --model 4b --match "int4|g128|N24576" --B 1 --space full --out data/measurements/gemv_draft_4b.json; echo "4b exit $?"
echo "=== ALL DONE $(date)"
