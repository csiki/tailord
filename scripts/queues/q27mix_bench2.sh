#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
OOPS_PREFILL=fast .venv/bin/python models/tailord/qwen38_27b_3090ti/scripts/bench_27b.py --model models/hf/Qwen3.8-27B --qckpt /u/proj/oops/models/tailord/qwen38_27b_3090ti/runs/gptq_mix/qweights_head8.pt --precision int4 --depths 4096,32768 --contexts 3 --n-new 256 --temps 0 --configs plain,k3,auto --light-state --label 27b_mix > data/measurements/final_1105/27b_mix_t0.log 2>&1; echo "exit $?"
