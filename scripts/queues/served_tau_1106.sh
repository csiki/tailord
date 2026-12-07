#!/bin/bash
# 11-06: per-token adaptive k screen (drop gates < tau, trained top-8 denominator), quality only.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-servedk3; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
O=data/measurements/served_k
echo "=== start $(date)"
.venv/bin/python scripts/served_k/quality.py --configs 8/0,8/8/0.02,8/8/0.03,8/8/0.04,8/8/0.05,8/8/0.06,8/8/0.08,8/8/0.10 \
  --out $O/quality_tau.json > $O/quality_tau.log 2>&1; echo "tau exit $?"
echo "=== ALL DONE $(date)"
