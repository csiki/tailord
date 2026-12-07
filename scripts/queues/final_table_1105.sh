#!/bin/bash
# Final speed table with the 11-05 defaults (mma T>=3, spec sampling at T>0), 1860 MHz locked, then the unlocked
# microbench (needs an otherwise idle GPU 1). Unit oops-final.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/final_1105; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
D27=models/tailord/qwen38_27b_3090ti; M27=models/hf/Qwen3.8-27B
while systemctl --user is-active --quiet oops-head4; do sleep 60; done
echo "=== start $(date) clock $(nvidia-smi -i 1 --query-gpu=clocks.sm,clocks.mem --format=csv,noheader)"
C="--contexts 3 --n-new 256 --temps 0,1 --configs plain,k1,k3"
$PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 3 --depths 4096,32768 $C --label 4b_int8 > $O/4b_int8.log 2>&1; echo "4b exit $?"
M="--model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3"
$PY scripts/bench_spec.py $M --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --depths 4096 $C --label 35b_int4 > $O/35b_int4_4k.log 2>&1; echo "35b int4 exit $?"
OOPS_KV=int8 $PY scripts/bench_spec.py $M --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --depths 32768,131072 $C --label 35b_int4_kv8 > $O/35b_int4_kv8_long.log 2>&1; echo "35b int4 kv8 exit $?"
$PY scripts/bench_spec.py $M --qckpt $D35/runs/gptq_int4/qweights_head4_mtpq.pt --precision int4 --depths 4096 $C --label 35b_int4_head4 > $O/35b_int4_head4_4k.log 2>&1; echo "35b head4 exit $?"
OOPS_MOE_SHARED=int8 $PY scripts/bench_spec.py $M --qckpt $D35/runs/gptq_mix2/qweights_head8_mtpq.pt --precision int8 --depths 4096 $C --label 35b_mix2s > $O/35b_mix2s_4k.log 2>&1; echo "35b mix2s exit $?"
OOPS_MOE_SHARED=int8 OOPS_KV=int8 $PY scripts/bench_spec.py $M --qckpt $D35/runs/gptq_mix2/qweights_head8_mtpq.pt --precision int8 --depths 32768,131072 $C --label 35b_mix2s_kv8 > $O/35b_mix2s_kv8_long.log 2>&1; echo "35b mix2s kv8 exit $?"
$PY $D27/scripts/bench_27b.py --model $M27 --qckpt /u/proj/oops/$D27/runs/gptq_int4/qweights_head8.pt --precision int4 --depths 4096,32768 --contexts 3 --n-new 256 --temps 0,1 --configs plain,k3,auto --light-state --label 27b_int4 > $O/27b_int4.log 2>&1; echo "27b exit $?"
echo "=== microbench unlocked $(date)"
$PY scripts/run_microbench.py --full --out hw/3090ti_unlocked/ > $O/microbench_unlocked.log 2>&1; echo "microbench exit $?"
echo "=== ALL DONE $(date)"
echo "=== 27b mix 2026. nov. 5., csütörtök, 16:05:20 CET"
$PY $D27/scripts/bench_27b.py --model $M27 --qckpt /u/proj/oops/$D27/runs/gptq_mix/qweights_head8.pt --precision int4 --depths 4096,32768 --contexts 3 --n-new 256 --temps 0 --configs plain,k3,auto --light-state --label 27b_mix > $O/27b_mix.log 2>&1; echo "27b mix exit $?"
