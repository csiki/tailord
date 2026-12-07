#!/usr/bin/env bash
# bench_suite.sh <build:stock|patched> <model.gguf> <tag> <kv:q4_0|q8_0|f16> [suites: pp,tg,tglong]
# llama-bench, one flock'ed GPU-1 job per suite (lock released between suites). JSONL to data/baselines/qwen38_27b/bench/.
set -euo pipefail
B=$1; M=$2; TAG=$3; KV=$4; SUITES=${5:-pp,tg,tglong}
ROOT=/u/proj/oops; BIN=$ROOT/third_party/qwen38/llama.cpp-$B/build/bin/llama-bench
OUT=$ROOT/data/baselines/qwen38_27b/bench; mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
COMMON=(-m "$M" -ngl 99 -fa 1 -ctk $KV -ctv $KV -b 512 -ub 256 -t 8 -o jsonl --delay 2)
run() { local s=$1; shift
  flock $ROOT/data/locks/gpu1.lock bash -c '
    o=$1; shift
    nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader > "$o.pre"
    ( while true; do nvidia-smi -i 1 --query-gpu=memory.used,clocks.sm,utilization.gpu --format=csv,noheader,nounits; sleep 1; done ) > "$o.tele" & T=$!
    "$@" > "$o.jsonl" 2> "$o.err"; rc=$?
    kill $T; nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader > "$o.post"; exit $rc' _ "$OUT/$TAG.$KV.$s" "$BIN" "${COMMON[@]}" "$@"
  python3 -I -c 'import json,sys
for l in open(sys.argv[1]):
    if l.startswith("{"): x=json.loads(l); print(sys.argv[2], x["n_prompt"], x["n_gen"], x["n_depth"], round(x["avg_ts"],2), "+-", round(x["stddev_ts"],2))' "$OUT/$TAG.$KV.$s.jsonl" "$TAG.$KV.$s"
}
[[ $SUITES == *pp* ]]     && run pp     -p 512,4096 -n 0 -d 0 -r 5
[[ $SUITES == *tg,* || $SUITES == tg || $SUITES == *,tg ]] && run tg -p 0 -n 128 -d 0,4096,32768 -r 5
[[ $SUITES == *tglong* ]] && run tglong -p 0 -n 128 -d 65536,131072 -r 2
true
