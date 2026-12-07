#!/bin/bash
# HWOPT pilot E2 (A6000): quick suite zero-shot of the vocab-trim variants (no heal). Unit oops-hwopt-e2; after oops-hwopt-e1.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 OOPS_EVAL_GPU_ANY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; E=data/hwopt/evals
Q=lm_fineweb_edu,lm_code,cll_humanevalplus,cll_mbppplus,arc_challenge,mmlu_pro,gsm8k,humanevalplus,mbppplus
quick() { [ -f $2 ] && { echo "have $2"; return; }
  for try in 1 2 3 4; do echo "== quick $1 -> $2 try $try $(date +%T)"
    $PY scripts/run_inner_eval_v3.py $1 --tasks $Q --no-ifeval --out $2 --budget-min 44; rc=$?; echo "rc $rc"; [ $rc -eq 0 ] && return; [ $rc -eq 3 ] || sleep 60; done; }
while systemctl --user is-active --quiet oops-hwopt-e1; do sleep 120; done
echo "=== E2 start $(date)"
for v in ${VARS:-4b_vocab96k 4b_vocab64k}; do quick models/hwopt/$v $E/${v}_zs.json; done
echo "=== E2 done $(date)"
