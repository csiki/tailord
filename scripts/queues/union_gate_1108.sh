#!/bin/bash
# 11-08: union-level expert drop (OOPS_MOE_TAU_U) gate on the 3090 Ti. Same build as the native v3t int4 child
# (runs/gptq_int4/qweights_head8_mtpq.pt), generation with the deployment verify (MTP-3, OOPS_EVAL_SPEC_K=3),
# likelihood scoring with the 4-token union emulation (ref_ops.served_drop). Per-task parts, resumable.
cd /u/proj/oops
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; E=$D/data/evals_v3t
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_EVAL_SPEC_K=3
TASKS="lm_fineweb_edu lm_code cll_humanevalplus cll_mbppplus arc_challenge mmlu_pro gsm8k humanevalplus mbppplus multihop_2k multihop_4k niah_single_8k niah_multikey_8k vt_8k niah_single_32k niah_multikey_32k vt_32k ifeval lcb"
ALL=$(echo $TASKS | tr ' ' ',')
Q=$D/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
for tu in 0.10 0.08; do
  export OOPS_MOE_TAU_U=$tu; tag=int4_tu${tu#0.}
  for t in $TASKS; do
    [ -f $E/parts/${tag}_$t.json ] && { echo "skip $tag $t"; continue; }
    for try in 1 2 3; do
      echo "== $tag $t try $try $(date +%T)"
      .venv/bin/python $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $t --out $E/parts/${tag}_$t.json; rc=$?
      echo "rc $rc"; [ $rc -eq 0 ] && break; sleep 30
    done
  done
  .venv/bin/python $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $ALL --out $E/$tag.json --compare $E/parent.json > $D/logs/union_gate_$tag.compare.log 2>&1
  echo "$tag final rc $?"
done
echo "=== ALL DONE $(date)"
