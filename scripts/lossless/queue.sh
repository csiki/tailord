#!/bin/bash
# Lossless-stream evaluation queue (docs/lossless_stream.md §6). Each GPU step takes the GPU lock itself (blocking).
# Launch: systemd-run --user --unit=oops-ll-queue -p MemoryMax=90G -p MemorySwapMax=0 -p Nice=5 \
#   --working-directory=/u/proj/oops --setenv=PATH=$PATH bash -c "exec bash scripts/lossless/queue.sh \
#   >> logs/lossless/queue.log 2>&1 < /dev/null"
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; L=logs/lossless; M=data/measurements/lossless
while systemctl --user is-active --quiet oops-ll-comp; do sleep 60; done
# RAM: do not overlap the 35B eval (64 GB expert page cache) with 27B streaming passes (51 + 34 GB)
while systemctl --user is-active --quiet oops-v3t; do sleep 120; done
echo "== start $(date)"
psi() { awk '/some/{split($2,a,"="); print int(a[2])}' /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/memory.pressure; }
guard() { [ "$(psi)" -gt 20 ] && { echo "memory pressure $(psi) > 20: stop $(date)"; exit 2; }; return 0; }
step() { echo "== $1 $(date +%T)"; }
guard; step "pytest (small GPU)"
$PY -m pytest --noconftest -q tests/test_lossless.py > $L/pytest.log 2>&1; tail -1 $L/pytest.log
guard; step "verify cpu (stores + other tensors)"
[ -f $M/verify_cpu.done ] || { nice $PY scripts/lossless/verify.py --cpu --others --out $M/verify_cpu.json > $L/verify_cpu.log 2>&1 && touch $M/verify_cpu.done; }
tail -2 $L/verify_cpu.log
guard; step "small e2e (2 blocks, raw vs lossless; locked)"
$PY scripts/lossless/bench_pass.py --layers 2 --passes 1 --score-seqs 4 --min-free 6 --out $M/bench_pass_l2.json > $L/bench_pass_l2.log 2>&1; tail -1 $L/bench_pass_l2.log
guard; step "existing parent smoke test (default path; locked)"
$PY -c "from oops.bench.gpu_lock import gpu_lock
import runpy, sys
with gpu_lock():
    sys.argv=['smoke']; runpy.run_path('models/tailord/qwen38_27b_3090ti/scripts/smoke_parent_small.py', run_name='__main__')" > $L/smoke_parent_small.log 2>&1; echo "smoke rc $?"
guard; step "verify gpu + source (locked)"
[ -f $M/verify_gpu.done ] || { $PY scripts/lossless/verify.py --gpu --source --out $M/verify_gpu.json > $L/verify_gpu.log 2>&1 && touch $M/verify_gpu.done; }
tail -2 $L/verify_gpu.log
guard; step "decoder microbench (locked)"
$PY scripts/lossless/bench_decode.py --lock > $L/bench_decode.log 2>&1; tail -1 $L/bench_decode.log
guard; step "full 27B pass A/B (locked)"
$PY scripts/lossless/bench_pass.py --passes 2 > $L/bench_pass.log 2>&1; tail -1 $L/bench_pass.log
echo "== done $(date)"
