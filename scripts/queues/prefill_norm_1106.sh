#!/bin/bash
# 11-06 prefill: Triton RMSNorm / gated RMSNorm (OOPS_NORM_FAST=1) TTFT A/B + correctness check.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-draftacc; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
O=data/measurements/prefill_fast; mkdir -p $O
echo "=== start $(date)"
.venv/bin/python scripts/prefill/bench_prefill.py --what ttft --depths 4096,32768 --ref-max 0 > $O/ttft_1106_base2.log 2>&1; echo "base exit $?"
OOPS_NORM_FAST=1 .venv/bin/python scripts/prefill/bench_prefill.py --what ttft --depths 4096,32768,131072 --ref-max 0 > $O/ttft_1106_norm.log 2>&1; echo "norm exit $?"
OOPS_NORM_FAST=1 .venv/bin/python scripts/prefill/bench_prefill.py --what check --ppl-tokens 32768 --prompts 8 > $O/check_1106_norm.log 2>&1; echo "check exit $?"
echo "=== ALL DONE $(date)"
