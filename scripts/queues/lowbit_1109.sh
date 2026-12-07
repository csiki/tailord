#!/bin/bash
# 11-09 X3 step 1 (plan/THROUGHPUT_NEXT.md): gate-weighted bit-plane expert emulation (OOPS_MOE_LOWBIT_TAU) quality
# vs the union drop, 35B int4, 65k FineWeb tokens, teacher-forced vs native top-8. After X1 and X2a.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-union-gate || systemctl --user is-active --quiet oops-deepk \
      || systemctl --user is-active --quiet oops-moerows || systemctl --user is-active --quiet oops-nativerr || systemctl --user is-active --quiet oops-moerows2; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/served_k
echo "=== start $(date)"
$PY -m pytest -q tests/test_lowbit.py tests/test_served_k.py tests/test_prefill_fast.py tests/test_moe_ref.py \
  > $O/tests_lowbit.log 2>&1; echo "tests exit $?"
$PY scripts/served_k/quality.py --tokens 65536 \
  --configs 8/0,8/0/0/0.10,8/0/0/0/0.06,8/0/0/0/0.08,8/0/0/0/0.10,8/0/0/0/0.12,8/0/0/0/0.15,8/0/0/0/0.20,8/0/0/0/0.30 \
  --out $O/quality_lowbit.json > $O/quality_lowbit.log 2>&1; echo "quality exit $?"
echo "=== ALL DONE $(date)"
