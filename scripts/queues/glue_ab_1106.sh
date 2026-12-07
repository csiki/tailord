#!/bin/bash
# in-situ nsys A/B of MoE glue configs (combine_rows tiling, fp16 router GEMV config) on the 35B int4, 4k
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
M35=models/hf/Qwen3.6-35B-A3B; Q35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt
O=data/measurements/profiles
R1='{"MMA": false, "R": 1, "V": 4, "TC": 32, "TR": 1, "num_warps": 8, "SPLIT_K": 1}'
R4='{"MMA": false, "R": 1, "V": 4, "TC": 32, "TR": 1, "num_warps": 4, "SPLIT_K": 4}'
GX="{\"fp16|g0|N257|K2048|B1|gate0|norm0|res0\": $R1, \"fp16|g0|N257|K2048|B4|gate0|norm0|res0\": $R4, \"fp16|g0|N257|K2048|B3|gate0|norm0|res0\": $R4, \"fp16|g0|N257|K2048|B2|gate0|norm0|res0\": $R4}"
for v in base2 glue2; do
  if [ $v = glue2 ]; then export OOPS_COMBINE_PLAIN=rows OOPS_GEMV_EXTRA="$GX"; else unset OOPS_COMBINE_PLAIN OOPS_GEMV_EXTRA; fi
  .venv/bin/python scripts/profile_decode.py --tag 35b_int4_4k_glue_$v --model $M35 --qckpt $Q35 --precision int4 --moe-fmt int4 \
    --prefill-chunk 2048 --light-state --depth 4096 --configs plain,k3 --n-new 192 --k-max 3 --min-free 22 > $O/35b_int4_4k_glue_$v.log 2>&1; echo "$v exit $?"
done
echo "=== ALL DONE"
