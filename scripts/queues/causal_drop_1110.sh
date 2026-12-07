#!/bin/bash
# 11-10: leak check of the union-drop likelihood scores. Teacher-forced emulation lets token t's kept experts depend on
# the routing of the ground-truth tokens t+1..t+3 it predicts (lm_code 0.306 bpb under tau_u 0.10 vs 0.337 native now,
# 0.338 bf16 parent). OOPS_MOE_TAU_CAUSAL=1 = each token sees only group members <= t (pessimistic bound).
cd /u/proj/oops
while systemctl --user is-active --quiet oops-lowbit; do sleep 60; done
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; E=$D/data/evals_v3t
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_EVAL_SPEC_K=3
export OOPS_MOE_TAU_CAUSAL=1
Q=$D/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
for tu in 0.10 0.08; do for t in lm_code lm_fineweb_edu cll_mbppplus mmlu_pro; do
  o=$E/parts/int4_tu${tu}_causal_$t.json
  [ -f $o ] && { echo "skip $tu $t"; continue; }
  echo "== tu $tu causal $t $(date +%T)"
  OOPS_MOE_TAU_U=$tu .venv/bin/python $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 \
    --tasks $t --out $o; echo "rc $?"
done; done
echo "=== ALL DONE $(date)"
