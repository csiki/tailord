#!/bin/bash
# HWOPT: zero-shot quick suites of the FFN variants (queued on the A6000 GPU lock between heal chunks). Unit oops-hwopt-ffn-zs.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OOPS_GPU_SHARE=1 OOPS_EVAL_GPU_ANY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; E=data/hwopt/evals
Q=lm_fineweb_edu,lm_code,cll_humanevalplus,cll_mbppplus,arc_challenge,mmlu_pro,gsm8k,humanevalplus,mbppplus
for v in 4b_ffn7680 4b_ffn6144; do
  [ -f $E/${v}_zs.json ] && continue
  for try in 1 2 3 4; do echo "== quick $v try $try $(date +%T)"
    $PY scripts/run_inner_eval_v3.py models/hwopt/$v --tasks $Q --no-ifeval --out $E/${v}_zs.json --budget-min 44; rc=$?; echo "rc $rc"; [ $rc -eq 0 ] && break; [ $rc -eq 3 ] || sleep 60; done
done
echo "=== ffn zs done $(date)"
