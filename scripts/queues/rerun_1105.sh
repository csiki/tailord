#!/bin/bash
# 2026-11-05 rerun of the GPU-1 queue items that crashed overnight on the half-applied mix3 edit (FastMoE._kv_mode
# missing) or on small script bugs. Each step is independent (failure does not stop the queue). Unit oops-rerun.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
D=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M=models/hf/Qwen3.6-35B-A3B
Q4=$D/runs/gptq_int4/qweights_head8_mtpq.pt; QM=$D/runs/gptq_mix/qweights_head8_mtpq.pt
O=data/measurements/moe_mma; BEST=$(cat $O/best_cfg.json)
echo "=== start $(date) BEST=$BEST"

echo "=== moe_mma e2e $(date +%T)"
$PY scripts/check_moe_mma_e2e.py --mma "$BEST" --configs 3,4,5 --contexts 4 --n-new 256 --tag int4_4k > $O/e2e_int4_4k.log 2>&1; echo "exit $?"
ARGS="--model $M --qckpt $Q4 --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 5 --depths 4096,32768 --contexts 4 --n-new 256 --temps 0,1 --configs k3,k4,k5,auto"
echo "=== bench_spec mma $(date +%T)"
OOPS_MOE_MMA="$BEST" $PY $O/locked_bench_spec.py $ARGS --label moe_mma > $O/bench_spec_int4_mma.log 2>&1; echo "exit $?"
echo "=== bench_spec graph $(date +%T)"
$PY $O/locked_bench_spec.py $ARGS --label moe_graph > $O/bench_spec_int4_graph.log 2>&1; echo "exit $?"

echo "=== spec sampling 35B $(date +%T)"
S=data/measurements/spec_sampling
$PY scripts/bench_spec.py --model $M --qckpt $Q4 --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state \
  --k-max 3 --depths 4096 --contexts 3 --n-new 256 --temps 1,0.7 \
  --configs plain,k1,k3,k1:s=spec,k3:s=spec,k1:s=spec1,k3:s=spec1 --label int4_spec_sampling \
  2>&1 | grep -v "Loading\|Python\|transformers" > $S/bench_spec_35b_int4.log; echo "exit $?"

echo "=== profile 35B $(date +%T)"
P=data/measurements/profiles
$PY scripts/profile_decode.py --tag 35b_int4_4k --model $M --qckpt $Q4 --precision int4 --moe-fmt int4 \
  --prefill-chunk 2048 --light-state --depth 4096 --configs plain,k3 --n-new 192 --k-max 3 --min-free 22 \
  > $P/35b_int4_4k.log 2>&1; echo "exit $?"

echo "=== replays + 128k $(date +%T)"
$PY scripts/replay_bench.py --model $M --qckpt $Q4 --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --turns 24 --temps 0,1 --configs plain,k1,k3,auto,auto:ng=12,k3:s=spec,auto:ng=12:s=spec --out $D/data/replay_int4_mtpq.json > $D/logs/replay_int4_mtpq.log 2>&1; echo "exit $?"
$PY scripts/replay_bench.py --model $M --qckpt $QM --precision int8 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --turns 24 --temps 0 --configs plain,k1,k3,auto,auto:ng=12 --out $D/data/replay_mix_mtpq.json > $D/logs/replay_mix_mtpq.log 2>&1; echo "exit $?"
$PY scripts/bench_spec.py --model $M --qckpt $QM --precision int8 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 3 --depths 131072 --contexts 1 --n-new 256 --temps 0 --configs plain,k1,k3 --label mix_mtpq > $D/logs/bench_spec128k_mix_mtpq.log 2>&1; echo "exit $?"

echo "=== lossless 27B pass A/B $(date +%T)"
$PY scripts/lossless/bench_pass.py --passes 2 > logs/lossless/bench_pass.log 2>&1; echo "exit $?"; tail -1 logs/lossless/bench_pass.log

echo "=== ALL DONE $(date)"
