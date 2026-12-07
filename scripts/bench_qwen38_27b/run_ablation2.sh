#!/usr/bin/env bash
S=/u/proj/oops/scripts/bench_qwen38_27b; M=/u/proj/oops/models/gguf/Qwen3.8-27B-unsloth; V=/u/proj/oops/third_party/ext/recipes-qwen3.8-27b-5070ti/draft-vocab-generic.txt
export QUICK=1
q=UD-Q4_K_M
SPEC_OVERRIDE="--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-adaptive --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-vocab $V --spec-draft-vocab-n 16384 --spec-draft-fuse-catchup" \
  flock /u/proj/oops/data/locks/gpu1.lock $S/server_suite.sh patched $M/Qwen3.8-27B-$q.gguf abl-nocoupled-$q 32768
SPEC_OVERRIDE="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-vocab $V --spec-draft-vocab-n 16384 --spec-draft-fuse-catchup --spec-coupled-sampling" \
  flock /u/proj/oops/data/locks/gpu1.lock $S/server_suite.sh patched $M/Qwen3.8-27B-$q.gguf abl-fixed3fused-$q 32768
echo ABL2DONE
