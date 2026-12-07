#!/bin/bash
# Exact speculative sampling (docs/spec_sampling.md): model tests + 4B int8 maxtps benches, T = 1 / 0.7, old vs new
# in one session. GPU lock taken by each step (tests: conftest; benches: bench_spec / replay_bench).
set -u
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
O=data/measurements/spec_sampling
F='grep -v Loading\|Python\|transformers'
echo "=== model tests $(date)"
OOPS_TEST_MODEL=1 .venv/bin/python -m pytest tests/test_spec_sampling.py -q -s -x > $O/tests_4b.log 2>&1; echo "exit $?"
echo "=== bench_spec 4B int8 $(date)"
.venv/bin/python scripts/bench_spec.py --depths 4096,32768 --contexts 3 --temps 1,0.7 --precision int8 --qckpt none \
  --configs plain,k1,k3,auto,k1:s=spec,k3:s=spec,auto:s=spec,k1:s=spec1,k3:s=spec1 --label int8_spec_sampling \
  2>&1 | grep -v "Loading\|Python\|transformers" > $O/bench_spec_int8.log; echo "exit $?"
sleep 60
echo "=== replay_bench 4B int8 T=1 $(date)"
.venv/bin/python scripts/replay_bench.py --turns 24 --temps 1 --precision int8 --qckpt none \
  --configs plain,k1,k3,auto,auto:ng=12,k1:s=spec,k3:s=spec,auto:s=spec,auto:ng=12:s=spec,k3:s=spec1 \
  --out $O/replay_int8_T1.json 2>&1 | grep -v "Loading\|Python\|transformers" > $O/replay_int8_T1.log; echo "exit $?"
echo "=== done $(date)"
