#!/bin/bash
# 11-09: native int4 (no drop) likelihood tasks on the CURRENT engine, same flags as the union gate except
# OOPS_MOE_TAU_U. Why: tau_u 0.10 scored lm_code 0.306 bpb vs 0.336 native (11-04) and 0.338 bf16 parent,
# implausible for a lossy change -> engine/scoring drift since 11-04 or a bug. Parts: $E/parts/int4_now_<task>.json.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-union-gate || systemctl --user is-active --quiet oops-deepk \
      || systemctl --user is-active --quiet oops-moerows; do sleep 60; done
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; E=$D/data/evals_v3t
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_EVAL_SPEC_K=3
unset OOPS_MOE_TAU_U OOPS_MOE_TAU OOPS_MOE_LOWBIT_TAU
Q=$D/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
for t in lm_code lm_fineweb_edu mmlu_pro arc_challenge cll_humanevalplus cll_mbppplus; do
  [ -f $E/parts/int4_now_$t.json ] && { echo "skip $t"; continue; }
  echo "== int4_now $t $(date +%T)"
  .venv/bin/python $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $t \
    --out $E/parts/int4_now_$t.json; echo "rc $?"
done
echo "=== ALL DONE $(date)"
