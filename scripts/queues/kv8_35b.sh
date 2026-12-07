#!/bin/bash
# int8 KV cache on the real 35B int4 build (OOPS_KV=int8): speed at 4k / 32k / 128k (fp16 KV control at the same
# time), then quality on the KV-sensitive v3t tasks (lm + long_context) vs the int4 fp16-KV parts. Unit oops-kv8.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True OOPS_CPU_THREADS=16
PY=.venv/bin/python
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M=models/hf/Qwen3.6-35B-A3B; E=$D/data/evals_v3t
Q4=$D/runs/gptq_int4/qweights_head8_mtpq.pt; O=data/measurements/kv8; mkdir -p $O
while systemctl --user is-active --quiet oops-rerun; do sleep 60; done
echo "=== kv8 start $(date)"
C="--model $M --qckpt $Q4 --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --contexts 2 --n-new 256 --temps 0 --configs plain,k1,k3"
for kv in int8 fp16; do
  echo "=== bench kv=$kv $(date +%T)"
  OOPS_KV=$kv $PY scripts/bench_spec.py $C --depths 4096,32768,131072 --label int4_kv$kv > $O/bench_int4_kv$kv.log 2>&1; echo "exit $?"
done
for t in lm_fineweb_edu lm_code niah_single_8k niah_multikey_8k vt_8k niah_single_32k niah_multikey_32k vt_32k multihop_2k multihop_4k; do
  [ -f $E/parts/int4kv8_$t.json ] && continue
  echo "=== eval int4 kv8 $t $(date +%T)"
  OOPS_KV=int8 $PY $D/scripts/eval_v3_moe.py --suite v3t --backend child --qckpt $Q4 --precision int4 --moe-fmt int4 --tasks $t --out $E/parts/int4kv8_$t.json; echo "rc $?"
done
echo "=== kv8 DONE $(date)"
