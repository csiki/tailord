#!/bin/bash
# 11-12: v3t gate of an exported 35B QAD qckpt (env Q, TAG, GATE_TAUS; GPU from env, default 3090 Ti = 1).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; E=$D/data/evals_v3t
[ -f $Q ] || { echo "no $Q"; exit 1; }
TASKS="lm_fineweb_edu lm_code cll_humanevalplus cll_mbppplus arc_challenge mmlu_pro gsm8k humanevalplus mbppplus multihop_2k multihop_4k niah_single_8k niah_multikey_8k vt_8k niah_single_32k niah_multikey_32k vt_32k ifeval lcb"
ALL=$(echo $TASKS | tr ' ' ',')
[ -n "$REVERSE" ] && TASKS=$(echo $TASKS | tr ' ' '\n' | tac | tr '\n' ' ')
export OOPS_EVAL_SPEC_K=3
echo "=== gate $TAG $Q $(date)"
for tu in ${GATE_TAUS:-0.10}; do
  export OOPS_MOE_TAU_U=$tu; tag=${TAG}_tu${tu#0.}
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
