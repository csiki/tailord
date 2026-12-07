#!/bin/bash
# Exact speculative sampling: 35B int4 (gptq_int4 mtpq) bench_spec at 4k, T = 1 / 0.7. Waits for the 4B unit.
set -u
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while systemctl --user is-active --quiet oops-specs-4b; do sleep 120; done
O=data/measurements/spec_sampling
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M=models/hf/Qwen3.6-35B-A3B
echo "=== bench_spec 35B int4 $(date)"
.venv/bin/python scripts/bench_spec.py --model $M --qckpt $D/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 \
  --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --depths 4096 --contexts 3 --n-new 256 --temps 1,0.7 \
  --configs plain,k1,k3,k1:s=spec,k3:s=spec,k1:s=spec1,k3:s=spec1 --label int4_spec_sampling \
  2>&1 | grep -v "Loading\|Python\|transformers" > $O/bench_spec_35b_int4.log; echo "exit $?"
echo "=== done $(date)"
