#!/bin/bash
# 11-06: union-level gate drop (OOPS_MOE_TAU_U) decode speed on the 35B int4 build, then the MoE/prefill regression tests.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-servedunion; do sleep 30; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/served_k
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt
echo "=== start $(date)"
C="--contexts 3 --n-new 256 --temps 0,1 --configs k3"
for t in 0.08 0.10 0.12; do
  OOPS_MOE_TAU_U=$t $PY scripts/bench_spec.py --model $M35 --moe-fmt int4 --prefill-chunk 2048 --light-state \
    --qckpt $Q --precision int4 --depths 4096,32768 $C --label 35b_int4_tauu$t > $O/speed_tauu$t.log 2>&1
  echo "speed tau_u $t exit $?"
done
$PY -m pytest -q tests/test_served_k.py tests/test_moe_gemv.py tests/test_moe_ref.py tests/test_fast_moe.py \
  tests/test_norm_prefill_fast.py tests/test_prefill_fast.py > $O/tests_u.log 2>&1; echo "tests exit $?"
echo "=== ALL DONE $(date)"
