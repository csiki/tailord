#!/bin/bash
# 11-11: int4 lm_head (GPTQ head4) gate on the 3090 Ti, user-approved. Build runs/gptq_int4/qweights_head4_mtpq.pt vs
# the native v3t int4 child (head8) and the bf16 parent; generation with the deployment verify (MTP-3,
# OOPS_EVAL_SPEC_K=3). Per-task parts, resumable. Same pipeline as union_gate_1108.sh.
cd /u/proj/oops
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; E=$D/data/evals_v3t
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_EVAL_SPEC_K=3
TASKS="lm_fineweb_edu lm_code cll_humanevalplus cll_mbppplus arc_challenge mmlu_pro gsm8k humanevalplus mbppplus multihop_2k multihop_4k niah_single_8k niah_multikey_8k vt_8k niah_single_32k niah_multikey_32k vt_32k ifeval lcb"
ALL=$(echo $TASKS | tr ' ' ',')
Q=$D/runs/gptq_int4/qweights_head4_mtpq.pt; tag=int4_head4
echo "=== start $(date)"
for t in $TASKS; do
  [ -f $E/parts/${tag}_$t.json ] && { echo "skip $tag $t"; continue; }
  for try in 1 2 3; do
    echo "== $tag $t try $try $(date +%T)"
    .venv/bin/python $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $t --out $E/parts/${tag}_$t.json; rc=$?
    echo "rc $rc"; [ $rc -eq 0 ] && break; sleep 30
  done
done
.venv/bin/python $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $ALL --out $E/$tag.json --compare $E/parent.json > $D/logs/head4_gate.compare.log 2>&1
echo "$tag final rc $?"
echo "=== ALL DONE $(date)"
