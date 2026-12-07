#!/bin/bash
# DoE wave 5 (0.8B, local 3090 Ti): drop17 (4/24 layers) + vocab64k, 200M tokens each, teacher cache
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OOPS_EVAL_GPU_ANY=1
.venv/bin/python scripts/hwopt/q3_run.py --wave 5 >> data/hwopt/q3/logs/wave5_3090ti.log 2>&1
echo WAVE5DONE >> data/hwopt/q3/logs/wave5_3090ti.log
