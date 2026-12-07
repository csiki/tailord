#!/bin/bash
# nsys: GDN replay2 vs v1 in the real 35B k3 graph (why the microbench gain did not show e2e)
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
M35=models/hf/Qwen3.6-35B-A3B; Q35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt
O=data/measurements/profiles

for v in ${VARIANTS:-new v1}; do
  if [ $v = v1 ]; then E="OOPS_GDN_REPLAY=triton_v1 OOPS_ATTN_STAGES=2"; else E=""; fi
  env $E .venv/bin/python scripts/profile_decode.py --tag 35b_int4_4k_gdn_${v}${SUF} --model $M35 --qckpt $Q35 --precision int4 --moe-fmt int4 \
    --prefill-chunk 2048 --light-state --depth 4096 --configs k3 --n-new 192 --k-max 3 --min-free 22 > $O/35b_int4_4k_gdn_${v}${SUF}.log 2>&1; echo "$v exit $?"
done
echo "=== ALL DONE"
