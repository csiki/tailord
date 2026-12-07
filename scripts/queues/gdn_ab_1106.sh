#!/bin/bash
# 11-06 A/B: GDN replay2 (hoisted prep, 1 warp) + attention num_stages 3 at T >= 3 vs the 11-05 kernels
# (OOPS_GDN_REPLAY=triton_v1 OOPS_ATTN_STAGES=2). 3090 Ti, 1860 MHz locked.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/ab_1106; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--contexts 3 --n-new 256 --temps 0,1 --configs plain,k3"
M="--model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3"
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
for v in ${VARIANTS:-new old}; do
  if [ $v = old ]; then E="OOPS_GDN_REPLAY=triton_v1 OOPS_ATTN_STAGES=2"; else E=""; fi
  env $E $PY scripts/bench_spec.py $M --qckpt $Q --precision int4 --depths 4096,32768 $C --label 35b_int4_$v > $O/35b_int4_$v.log 2>&1; echo "35b $v exit $?"
  env $E $PY scripts/bench_spec.py --precision int8 --qckpt none --k-max 3 --depths 4096,32768 $C --label 4b_int8_$v > $O/4b_int8_$v.log 2>&1; echo "4b $v exit $?"
done
echo "=== ALL DONE $(date)"
