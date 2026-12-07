#!/bin/bash
# 11-12: 35B drop-aware QAD (plan/FINETUNE.md Q1+Q4) on the A6000: train (resumable chunks) -> export qckpt ->
# v3t gate of the healed child with the union drop on (tau_u 0.10) and off. Quality only (no timing) on the A6000.
cd /u/proj/oops
export CUDA_VISIBLE_DEVICES=GPU-c26fff4f-ef6e-e375-f140-9467471c41b7 OOPS_GPU_SHARE=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; RUN=${RUN:-d10}; TRAIN_ARGS=${TRAIN_ARGS:-}
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; E=$D/data/evals_v3t
echo "=== start $RUN $(date) args: $TRAIN_ARGS"
for try in $(seq 1 30); do
  $PY scripts/qad/train_35b.py --run $RUN $TRAIN_ARGS --budget-min 600; rc=$?
  echo "== train try $try rc $rc $(date +%T)"; [ $rc -eq 3 ] || break
done
Q=data/qad/runs/$RUN/qad_$RUN/qweights.pt
[ -f $Q ] || { echo "no $Q"; exit 1; }
TASKS="lm_fineweb_edu lm_code cll_humanevalplus cll_mbppplus arc_challenge mmlu_pro gsm8k humanevalplus mbppplus multihop_2k multihop_4k niah_single_8k niah_multikey_8k vt_8k niah_single_32k niah_multikey_32k vt_32k ifeval lcb"
ALL=$(echo $TASKS | tr ' ' ',')
export OOPS_EVAL_SPEC_K=3
for tu in ${GATE_TAUS:-0.10 0}; do
  export OOPS_MOE_TAU_U=$tu; tag=qad_${RUN}_tu${tu#0.}
  for t in $TASKS; do
    [ -f $E/parts/${tag}_$t.json ] && continue
    for try in 1 2 3; do
      echo "== $tag $t try $try $(date +%T)"
      $PY $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $t --out $E/parts/${tag}_$t.json; rc=$?
      echo "rc $rc"; [ $rc -eq 0 ] && break; sleep 30
    done
  done
  $PY $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --tasks $ALL --out $E/$tag.json --compare $E/parent.json > logs/qad35/gate_$tag.compare.log 2>&1
  echo "$tag gate rc $?"
done
echo "=== ALL DONE $(date)"
