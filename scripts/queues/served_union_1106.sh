#!/bin/bash
# 11-06: union-level gate drop screen (groups of 4 consecutive tokens = k3 verify), quality + union size.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-servedtau2; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
O=data/measurements/served_k
echo "=== start $(date)"
.venv/bin/python scripts/served_k/quality.py --configs 8/0,8/8/0/1e-9,7/8/0/1e-9,6/8/0/1e-9,4/8/0/1e-9,8/8/0/0.06,8/8/0/0.08,8/8/0/0.10,8/8/0/0.12,8/8/0/0.15,8/8/0/0.20 \
  --out $O/quality_union.json > $O/quality_union.log 2>&1; echo "union exit $?"
echo "=== ALL DONE $(date)"
