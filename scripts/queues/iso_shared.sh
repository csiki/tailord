#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_CPU_THREADS=16
for t in lm_code lm_fineweb_edu; do
  echo "== mix2 noshared $t $(date +%T)"
  .venv/bin/python models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_mix2/qweights_head8_mtpq.pt --precision int8 --moe-fmt int4 --tasks $t --out models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/data/evals_v3t/parts/mix2_$t.json; echo "rc $?"
  echo "== mix shint8 $t $(date +%T)"
  OOPS_MOE_SHARED=int8 .venv/bin/python models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_mix/qweights_head8_mtpq.pt --precision int8 --moe-fmt int4 --tasks $t --out models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/data/evals_v3t/parts/mixs_$t.json; echo "rc $?"
done
echo DONE
