#!/bin/bash
# Retrofit DoE wave 1 (0.8B, 20 runs x 200M tokens), local, breadth-first:
#   pass 1: every run to 50M tokens (teacher cache fill, 0 / 12.5M / 50M evals) -> first full look at damage + early healing
#   pass 2: continue every run to 200M (resumes state.pt; same LR schedule), final eval + MTP head
# GPUs: 3090 Ti always; add the A6000 by setting Q3_A6000=1 (shared: OOPS_GPU_SHARE=1).
#   systemd-run --user --unit=q3-wave1 --collect scripts/queues/q3_wave1_local.sh
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OOPS_EVAL_GPU_ANY=1
mkdir -p data/hwopt/q3/logs
worker() {   # $1 = gpu id, $2 = log tag
  CUDA_VISIBLE_DEVICES=$1 .venv/bin/python scripts/hwopt/q3_run.py --wave 1 --until 50e6 >> data/hwopt/q3/logs/wave1_$2.log 2>&1
  CUDA_VISIBLE_DEVICES=$1 .venv/bin/python scripts/hwopt/q3_run.py --wave 1 >> data/hwopt/q3/logs/wave1_$2.log 2>&1
}
worker 1 3090ti &
if [ "${Q3_A6000:-0}" = 1 ]; then OOPS_GPU_SHARE=1 worker 0 a6000 & fi
wait
