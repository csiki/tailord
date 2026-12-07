#!/usr/bin/env bash
# server_suite.sh <build:stock|patched> <model.gguf> <tag> [ctx]
# Runs (under the GPU-1 flock) llama-server with the recipe's flags + the recipe's benchmark.py / benchmark_chat.py.
# stock gets the recipe's documented stock config (MTP, 3 draft tokens, F16 draft KV): the adaptive/vocab/coupled flags don't exist there.
set -euo pipefail
B=$1; M=$2; TAG=$3; CTX=${4:-131072}
ROOT=/u/proj/oops; Q=$ROOT/third_party/qwen38; REC=$ROOT/third_party/ext/recipes-qwen3.8-27b-5070ti
BIN=$Q/llama.cpp-$B/build/bin/llama-server
OUT=$ROOT/data/baselines/qwen38_27b/server/$TAG; mkdir -p "$OUT"
PORT=18003; URL=http://127.0.0.1:$PORT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
if [[ $B == patched ]]; then
  SPEC=(--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-adaptive --spec-draft-type-k q4_0 --spec-draft-type-v q4_0
        --spec-draft-vocab "$REC/draft-vocab-generic.txt" --spec-draft-vocab-n 16384 --spec-draft-fuse-catchup --spec-coupled-sampling)
else
  SPEC=(--spec-type draft-mtp --spec-draft-n-max 3)
fi
[[ -n "${SPEC_OVERRIDE:-}" ]] && read -r -a SPEC <<< "$SPEC_OVERRIDE"   # ablations: whitespace-separated flag list
nvidia-smi -i 1 --query-gpu=memory.used,clocks.sm,clocks.mem --format=csv,noheader > "$OUT/gpu_pre.txt"
nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader >> "$OUT/gpu_pre.txt" || true
env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY "$BIN" --model "$M" --alias qwen38 \
  --host 127.0.0.1 --port $PORT --api-key llamacpp \
  --ctx-size "$CTX" --n-gpu-layers all --fit off --no-context-shift \
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 \
  --batch-size 512 --ubatch-size 256 --threads 8 --threads-batch 8 --parallel 1 \
  --cache-ram 0 --ctx-checkpoints 0 --slots --metrics \
  --jinja --reasoning on --reasoning-effort xhigh --reasoning-budget 16384 --reasoning-preserve \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 \
  "${SPEC[@]}" > "$OUT/server.log" 2>&1 &
SPID=$!
trap 'kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null || true' EXIT
for i in $(seq 600); do curl -sf -H 'Authorization: Bearer llamacpp' $URL/health >/dev/null && break; kill -0 $SPID || { echo "server died"; tail -30 "$OUT/server.log"; exit 1; }; sleep 1; done
( while kill -0 $SPID 2>/dev/null; do nvidia-smi -i 1 --query-gpu=memory.used,clocks.sm --format=csv,noheader,nounits; sleep 0.5; done ) > "$OUT/vram.csv" &
PY="python3 -I"
mark() { echo "=== MARK $1" >> "$OUT/server.log"; }
mark bench7k;  $PY $REC/benchmark.py --url $URL --pid $SPID --runs 3 --tokens 512 --label $TAG-7k --output $OUT/bench7k.json
mark short;    $PY $REC/benchmark_chat.py --url $URL --pid $SPID --runs 2 --tokens 256 --repeats 1    --label $TAG-short --output $OUT/short.json
mark mid;      $PY $REC/benchmark_chat.py --url $URL --pid $SPID --runs 1 --tokens 512 --repeats 600  --label $TAG-mid   --output $OUT/mid.json
if [[ -n "${QUICK:-}" ]]; then mark done; exit 0; fi
mark long;     $PY $REC/benchmark_chat.py --url $URL --pid $SPID --runs 1 --tokens 512 --repeats 2400 --label $TAG-long  --output $OUT/long.json
if (( CTX >= 98304 )); then
mark vlong;    $PY $REC/benchmark_chat.py --url $URL --pid $SPID --runs 1 --tokens 512 --repeats 3570 --label $TAG-vlong --output $OUT/vlong.json
fi
mark s_short;  $PY $REC/benchmark_chat.py --url $URL --pid $SPID --runs 3 --tokens 256 --repeats 1   --server-sampling --vary-seed --label $TAG-samp-short --output $OUT/samp-short.json
mark s_mid;    $PY $REC/benchmark_chat.py --url $URL --pid $SPID --runs 2 --tokens 512 --repeats 600 --server-sampling --vary-seed --label $TAG-samp-mid   --output $OUT/samp-mid.json
mark done
