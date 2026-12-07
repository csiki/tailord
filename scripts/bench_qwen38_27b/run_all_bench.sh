#!/usr/bin/env bash
S=/u/proj/oops/scripts/bench_qwen38_27b; M=/u/proj/oops/models/gguf/Qwen3.8-27B-unsloth
for q in UD-IQ3_S UD-Q4_K_M; do for b in stock patched; do
  $S/bench_suite.sh $b $M/Qwen3.8-27B-$q.gguf $b-$q q4_0 pp,tg,tglong
done; done
for b in stock patched; do $S/bench_suite.sh $b $M/Qwen3.8-27B-UD-IQ3_S.gguf $b-UD-IQ3_S q8_0 tg,tglong; done
echo ALLDONE
