#!/bin/bash
# HWOPT heal round 1b (A6000): LoRA-KD heal 8M tokens (fixed recipe: kaiming A-init, lr 5e-5) of the depth and FFN
# variants, quick suite after each. Unit oops-hwopt-heal-r1; after oops-hwopt-e2.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 OOPS_EVAL_GPU_ANY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; E=data/hwopt/evals
Q=lm_fineweb_edu,lm_code,cll_humanevalplus,cll_mbppplus,arc_challenge,mmlu_pro,gsm8k,humanevalplus,mbppplus
quick() { [ -f $2 ] && { echo "have $2"; return; }
  for try in 1 2 3 4; do echo "== quick $1 -> $2 try $try $(date +%T)"
    $PY scripts/run_inner_eval_v3.py $1 --tasks $Q --no-ifeval --out $2 --budget-min 44; rc=$?; echo "rc $rc"; [ $rc -eq 0 ] && return; [ $rc -eq 3 ] || sleep 60; done; }
while systemctl --user is-active --quiet oops-hwopt-e2; do sleep 120; done
echo "=== heal r1 start $(date)"
VARS=${VARS:-"4b_drop17 4b_loop17 4b_drop17-18 4b_loop16-19 4b_ffn7680 4b_loop8-23 4b_drop16-18,20 4b_ffn6144"}
for v in $VARS; do
  until [ -f data/hwopt/heal/$v/DONE ]; do echo "== heal $v chunk $(date +%T)"
    $PY scripts/hwopt/heal.py models/hwopt/$v --tokens 8e6 --budget-min 44 > logs/hwopt/heal_$v.log 2>&1; rc=$?; echo "rc $rc"; [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 120; done
  quick models/hwopt/$v $E/${v}_h8m.json
done
echo "=== heal r1 done $(date)"
