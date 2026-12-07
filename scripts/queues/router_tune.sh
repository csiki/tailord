#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
K=$(for b in 1 2 3 4 5 6 7 8; do printf "fp16|g0|N257|K2048|B$b|gate0|norm0|res0,"; done)
while systemctl --user is-active --quiet oops-q27mix-b2; do sleep 60; done
.venv/bin/python scripts/tune_fast_gemv.py --keys "${K%,}" --match 'N257' --dry > data/measurements/gemv/router_tune_dry.log 2>&1; echo "exit $?"
