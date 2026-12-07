#!/bin/bash
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_CPU_THREADS=16 OOPS_EVAL_SALT=repro1105
.venv/bin/python models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_mix/qweights_head8_mtpq.pt --precision int8 --moe-fmt int4 --tasks lm_code --out models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/data/evals_v3t/parts/repro_mix_lm_code.json; echo "rc $?"
.venv/bin/python models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --tasks lm_code --out models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/data/evals_v3t/parts/repro_int4_lm_code.json; echo "rc $?"
echo DONE
