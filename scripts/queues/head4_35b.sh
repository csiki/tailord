#!/bin/bash
# int4 GPTQ lm_head speed tier for the 35B int4 build: finalize on the A6000 (gptq_moe.py --head int4, Hessian of the
# final-normed calibration hidden states), then on the 3090 Ti: bench plain/k3 4k/32k vs head8, then the head-sensitive
# v3t tasks (likelihood + knowledge + math) compared to the int4 (head8) parts. Unit oops-head4.
cd /u/proj/oops
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M=models/hf/Qwen3.6-35B-A3B; E=$D/data/evals_v3t
Q=$D/runs/gptq_int4/qweights_head4_mtpq.pt; PY=.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_CPU_THREADS=16
[ -f $Q ] || CUDA_VISIBLE_DEVICES=GPU-c26fff4f-ef6e-e375-f140-9467471c41b7 $PY $D/scripts/gptq_moe.py --run runs/gptq_int4 --finalize --head int4 --suffix _mtpq || { echo "finalize failed"; exit 1; }
export CUDA_VISIBLE_DEVICES=1
while systemctl --user is-active --quiet oops-kv8; do sleep 60; done
echo "=== bench $(date +%T)"
C="--model $M --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --contexts 4 --n-new 256 --temps 0 --configs plain,k1,k3 --depths 4096,32768"
for h in 4 8; do
  $PY scripts/bench_spec.py $C --qckpt $D/runs/gptq_int4/qweights_head${h}_mtpq.pt --label int4_head$h > data/measurements/head_pruned/bench_35b_int4_head${h}_gptq.log 2>&1; echo "exit $?"
done
for t in lm_fineweb_edu lm_code cll_humanevalplus cll_mbppplus arc_challenge mmlu_pro gsm8k; do
  [ -f $E/parts/int4h4_$t.json ] && continue
  echo "=== eval $t $(date +%T)"
  $PY $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q --precision int4 --moe-fmt int4 --tasks $t --out $E/parts/int4h4_$t.json; echo "rc $?"
done
echo "=== head4 DONE $(date)"
