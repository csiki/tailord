#!/bin/bash
# Gap 4: 35B routing log on the A6000 after the acceptance queue.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
while systemctl --user is-active -q hwopt-acc-a6000; do sleep 120; done
.venv/bin/python scripts/hwopt/moe_routing_log.py > data/hwopt/acc/logs/moe_routing.log 2>&1; echo "routing rc $?"
