#!/bin/bash
# HWOPT search round $ROUND, A6000: quick suite zero-shot, LoRA-KD heal (8M tokens), quick suite healed, for the picked
# variants (data/hwopt/search/round_${ROUND}_vars.txt). Waits for unit $AFTER to finish. Unit oops-hwopt-r${ROUND}-heal.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 OOPS_EVAL_GPU_ANY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; E=data/hwopt/evals; F=data/hwopt/search/round_${ROUND}_vars.txt
Q=lm_fineweb_edu,lm_code,cll_humanevalplus,cll_mbppplus,arc_challenge,mmlu_pro,gsm8k,humanevalplus,mbppplus
quick() { [ -f $2 ] && { echo "have $2"; return; }
  for try in 1 2 3 4; do echo "== quick $1 -> $2 try $try $(date +%T)"
    $PY scripts/run_inner_eval_v3.py $1 --tasks $Q --no-ifeval --out $2 --budget-min 44; rc=$?; echo "rc $rc"; [ $rc -eq 0 ] && return; [ $rc -eq 3 ] || sleep 60; done; }
until [ -f $F ]; do sleep 120; done
[ -n "$AFTER" ] && while systemctl --user is-active --quiet $AFTER; do sleep 120; done
echo "=== round $ROUND heal start $(date)"
for v in $(cat $F); do
  quick models/hwopt/$v $E/${v}_zs.json
  until [ -f data/hwopt/heal/$v/DONE ]; do echo "== heal $v chunk $(date +%T)"
    $PY scripts/hwopt/heal.py models/hwopt/$v --tokens ${TOKENS:-8e6} --budget-min 44 > logs/hwopt/heal_$v.log 2>&1; rc=$?; echo "rc $rc"; [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 120; done
  quick models/hwopt/$v $E/${v}_h8m.json
done
echo "=== round $ROUND heal done $(date)"
