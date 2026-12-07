#!/bin/bash
# moe_mma threshold T_min = 3 / 4 (per-layer sweep: -11 % / -9 % at T = 3 / 4) vs the default (T_min 5) on k2/k3/auto.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/moe_mma
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M=models/hf/Qwen3.6-35B-A3B
while systemctl --user is-active --quiet oops-rerun; do sleep 60; done
ARGS="--model $M --qckpt $D/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 5 --depths 4096,32768 --contexts 4 --n-new 256 --temps 0 --configs k2,k3,k4,auto"
for t in 3 4; do
  echo "=== T_min $t $(date +%T)"
  OOPS_MOE_MMA="{\"up\": {\"V\": 8}, \"T\": $t}" $PY $O/locked_bench_spec.py $ARGS --label moe_mma_t$t > $O/bench_spec_int4_mma_t$t.log 2>&1; echo "exit $?"
done
echo "=== done $(date)"
