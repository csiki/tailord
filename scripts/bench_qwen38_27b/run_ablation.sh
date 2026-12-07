#!/usr/bin/env bash
# patched build, drafting-feature ablations (bench7k x3, short x2, mid x1)
S=/u/proj/oops/scripts/bench_qwen38_27b; M=/u/proj/oops/models/gguf/Qwen3.8-27B-unsloth; V=/u/proj/oops/third_party/ext/recipes-qwen3.8-27b-5070ti/draft-vocab-generic.txt
for q in UD-Q4_K_M UD-IQ3_S; do
 export QUICK=1
 SPEC_OVERRIDE="--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-adaptive --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-coupled-sampling" \
   flock /u/proj/oops/data/locks/gpu1.lock $S/server_suite.sh patched $M/Qwen3.8-27B-$q.gguf abl-novocab-$q 32768
 SPEC_OVERRIDE="--spec-type draft-mtp --spec-draft-n-max 3" \
   flock /u/proj/oops/data/locks/gpu1.lock $S/server_suite.sh patched $M/Qwen3.8-27B-$q.gguf abl-mtp3-$q 32768
done
echo ABLDONE
