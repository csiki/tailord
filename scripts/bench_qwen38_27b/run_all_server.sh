#!/usr/bin/env bash
S=/u/proj/oops/scripts/bench_qwen38_27b; M=/u/proj/oops/models/gguf/Qwen3.8-27B-unsloth
until grep -q ALLDONE /u/proj/oops/data/baselines/qwen38_27b/run_all_bench.log; do sleep 15; done
for q in UD-IQ3_S UD-Q4_K_M; do for b in patched stock; do
  echo "START $b-$q $(date +%T)"
  flock /u/proj/oops/data/locks/gpu1.lock $S/server_suite.sh $b $M/Qwen3.8-27B-$q.gguf $b-$q 131072; echo "END $b-$q rc=$? $(date +%T)"
done; done
echo SERVERDONE
