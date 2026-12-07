#!/usr/bin/env bash
# nsys kernel census for stock vs patched (run inside the GPU-1 flock). Graph nodes traced so kernel names inside CUDA graphs show.
set -uo pipefail
ROOT=/u/proj/oops; Q=$ROOT/third_party/qwen38; M=$ROOT/models/gguf/Qwen3.8-27B-unsloth/Qwen3.8-27B-UD-IQ3_S.gguf
OUT=$ROOT/data/baselines/qwen38_27b/nsys; mkdir -p $OUT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
NS=(nsys profile --trace=cuda --cuda-graph-trace=node --force-overwrite=true --sample=none --cpuctxsw=none)
for b in stock patched; do
  BB=$Q/llama.cpp-$b/build/bin/llama-bench
  C=(-m $M -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -b 512 -ub 256 -t 8 -r 1 --delay 0)
  "${NS[@]}" -o $OUT/$b-tg   $BB "${C[@]}" -p 0 -n 32 -d 8192      > $OUT/$b-tg.txt 2>&1
  "${NS[@]}" -o $OUT/$b-v5   $BB "${C[@]}" -p 5 -n 0 -d 8192       > $OUT/$b-v5.txt 2>&1
  "${NS[@]}" -o $OUT/$b-pp   $BB "${C[@]}" -p 512 -n 0 -d 0        > $OUT/$b-pp.txt 2>&1
  for k in tg v5 pp; do nsys stats --report cuda_gpu_kern_sum --format csv -o $OUT/$b-$k $OUT/$b-$k.nsys-rep > /dev/null 2>&1; done
done
# test suites from the patch (correctness on sm_86)
cd $Q/llama.cpp-patched/build/bin
./test-gdn-replay > $OUT/test-gdn-replay.txt 2>&1; echo "gdn-replay rc=$?" >> $OUT/test-gdn-replay.txt
./test-sampling-coupled > $OUT/test-sampling-coupled.txt 2>&1; echo "rc=$?" >> $OUT/test-sampling-coupled.txt
for op in MUL_MAT FLASH_ATTN_EXT GATED_DELTA_NET; do timeout 600 ./test-backend-ops test -b CUDA0 -o $op > $OUT/tbo-$op.txt 2>&1; echo "rc=$?" >> $OUT/tbo-$op.txt; done
echo NSYSDONE
