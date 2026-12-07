#!/bin/bash
# mix2s v3t child tasks in reverse order on the A6000 (UUID lock, alongside the 27B chain); the GPU-1 pipeline runs
# forward; each skips parts that exist. Quality only.
cd /u/proj/oops
export CUDA_VISIBLE_DEVICES=GPU-c26fff4f-ef6e-e375-f140-9467471c41b7 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_CPU_THREADS=8 OOPS_MOE_SHARED=int8 OOPS_GPU_SHARE=1
for t in lcb ifeval vt_32k niah_multikey_32k niah_single_32k vt_8k niah_multikey_8k niah_single_8k multihop_4k multihop_2k mbppplus humanevalplus gsm8k; do
  [ -f models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/data/evals_v3t/parts/mix2s_$t.json ] && continue
  pgrep -f "eval_v3_moe.py.*mix2s_$t.json" >/dev/null && { echo "skip $t (running on GPU 1)"; break; }
  echo "== a6000 mix2s $t $(date +%T)"
  .venv/bin/python models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_mix2/qweights_head8_mtpq.pt --precision int8 --moe-fmt int4 --tasks $t --out models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/data/evals_v3t/parts/mix2s_$t.json; echo "rc $?"
done
echo DONE
