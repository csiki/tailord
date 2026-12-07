#!/bin/bash
# 11-06 prefill: Triton conv + no host syncs. TTFT fast (conv on/off) at 4k/32k, then the correctness check.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
O=data/measurements/prefill_fast; mkdir -p $O
OOPS_CONV_FAST=0 .venv/bin/python scripts/prefill/bench_prefill.py --what ttft --depths 4096,32768 --ref-max 0 > $O/ttft_1106_noconv.log 2>&1; echo "noconv exit $?"
.venv/bin/python scripts/prefill/bench_prefill.py --what ttft --depths 4096,32768,131072 --ref-max 0 > $O/ttft_1106.log 2>&1; echo "ttft exit $?"
.venv/bin/python scripts/prefill/bench_prefill.py --what check --ppl-tokens 32768 --prompts 8 > $O/check_1106.log 2>&1; echo "check exit $?"
echo "=== ALL DONE"
