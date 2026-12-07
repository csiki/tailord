#!/usr/bin/env bash
# nsys of patched/stock llama-server with recipe speculative flags, one short + one 7k request (run inside GPU-1 flock).
set -uo pipefail
B=$1
ROOT=/u/proj/oops; Q=$ROOT/third_party/qwen38; REC=$ROOT/third_party/ext/recipes-qwen3.8-27b-5070ti
M=$ROOT/models/gguf/Qwen3.8-27B-unsloth/Qwen3.8-27B-UD-IQ3_S.gguf; OUT=$ROOT/data/baselines/qwen38_27b/nsys
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
if [[ $B == patched ]]; then SPEC=(--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-adaptive --spec-draft-type-k q4_0 --spec-draft-type-v q4_0
  --spec-draft-vocab $REC/draft-vocab-generic.txt --spec-draft-vocab-n 16384 --spec-draft-fuse-catchup --spec-coupled-sampling)
else SPEC=(--spec-type draft-mtp --spec-draft-n-max 3); fi
nsys profile --trace=cuda --cuda-graph-trace=node --force-overwrite=true --sample=none --cpuctxsw=none -o $OUT/$B-server \
  $Q/llama.cpp-$B/build/bin/llama-server -m $M --port 18004 --api-key llamacpp --ctx-size 32768 -ngl all --fit off --no-context-shift \
  --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 512 --ubatch-size 256 -t 8 --parallel 1 --cache-ram 0 --ctx-checkpoints 0 \
  --jinja --reasoning on --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 "${SPEC[@]}" > $OUT/$B-server.log 2>&1 &
P=$!
for i in $(seq 300); do curl -sf -H 'Authorization: Bearer llamacpp' http://127.0.0.1:18004/health >/dev/null && break; sleep 1; done
SP=$(pgrep -P $P -f llama-server | head -1); SP=${SP:-$P}
python3 -I $REC/benchmark_chat.py --url http://127.0.0.1:18004 --pid $SP --runs 1 --tokens 256 --repeats 1 --label n --output $OUT/$B-server-short.json
python3 -I $REC/benchmark.py --url http://127.0.0.1:18004 --pid $SP --runs 1 --tokens 256 --label n --output $OUT/$B-server-7k.json
pkill -INT -f "llama-server -m $M --port 18004"; wait $P
nsys stats --report cuda_gpu_kern_sum --format csv -o $OUT/$B-server $OUT/$B-server.nsys-rep > /dev/null 2>&1
echo SRVNSYS $B done
