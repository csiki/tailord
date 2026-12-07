#!/bin/bash
# HWOPT fixes A/B on the 3090 Ti (yields to other users): tune the op-best shape (now incl. MTP-3 keys and tensor-core
# configs), then capture with all fixes, and with the attention / GDN fixes switched off for attribution.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; M=models/hwopt/rand_opbest; O=data/hwopt/e1
idle() { while :; do u=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && return; echo "[$(date +%T)] 3090 Ti busy (${u} MiB), waiting"; sleep 120; done; }
idle; echo "[$(date +%T)] tune+bench"; $PY scripts/bench_fast.py --model $M --precisions int8 --depths 4096 --label hwopt_opbest_fix > $O/bench_opbest_fix.log 2>&1; echo "bench rc $?"
for v in fix:: noattn:OOPS_ATTN_SMALLKV=0: nogdn:OOPS_GDN_BV=16:; do
  tag=hw_rand_opbest_${v%%:*}; envs=$(echo $v | cut -d: -f2)
  rm -rf data/gpuviz/$tag; idle; echo "[$(date +%T)] capture $tag ($envs)"
  env $envs $PY scripts/gpuviz/capture.py --tag $tag --model $M --precision int8 --depth 4096 --with-clean --min-free 21 > $O/capture_$tag.log 2>&1; echo "capture $tag rc $?"
done
echo "=== fixes bench done $(date)"
idle; echo "[$(date +%T)] rows stack bench"; $PY scripts/hwopt/rows_stack_bench.py > $O/rows_stack.log 2>&1; echo "rows stack rc $?"
echo "=== rows bench done $(date)"
for m in 16 64 128; do idle; echo "[$(date +%T)] row GEMM tune M=$m"; TAG=3090ti $PY scripts/hwopt/rows_gemm_tune.py $m > $O/rows_gemm_tune_M$m.log 2>&1; echo "tune rc $?"; done
idle; echo "[$(date +%T)] rows stack bench (row GEMM)"; $PY scripts/hwopt/rows_stack_bench.py --rows 1,4,8,16,32,64,128 > $O/rows_stack2.log 2>&1; echo "rows stack2 rc $?"
idle; echo "[$(date +%T)] memory layer"; $PY scripts/hwopt/memory_layer_bench.py --rows 4,16,64 > $O/memory_layer.log 2>&1; echo "memory rc $?"
echo "=== all hwopt measurements done $(date)"
