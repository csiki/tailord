#!/bin/bash
# 11-09 X1 (plan/THROUGHPUT_NEXT.md): deep drafts (k5, k7) with the union cap OOPS_MOE_TAU_U vs k3, 35B int4,
# 4k / 32k (fp16 KV) and 32k / 128k (int8 KV). Lossy configs (tau_u > 0) are speed-only here; quality = union gate.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-union-gate; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/deepk_1109; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
M="--model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7 --qckpt $Q --precision int4"
C="--contexts 4 --n-new 256 --temps 0,1 --configs k3,k5,k7"
echo "=== start $(date)"
for t in 0 0.08 0.10; do
  OOPS_MOE_TAU_U=$t $PY scripts/bench_spec.py $M --depths 4096,32768 $C --label 35b_int4_tauu${t}_deepk \
    > $O/fp16kv_tauu$t.log 2>&1; echo "fp16kv tau_u $t exit $?"
  OOPS_KV=int8 OOPS_MOE_TAU_U=$t $PY scripts/bench_spec.py $M --depths 32768,131072 $C \
    --label 35b_int4_kv8_tauu${t}_deepk > $O/int8kv_tauu$t.log 2>&1; echo "int8kv tau_u $t exit $?"
done
echo "=== ALL DONE $(date)"
