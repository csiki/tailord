#!/bin/bash
# Fast prefill (oops.model.prefill_fast) measurements; runs as systemd user unit oops-prefill-q, after oops-v3t.
# Every python step takes the GPU lock itself (one lock hold per step, each < 44 min).
#   1. unit tests (tiny)            2. kernel sweeps -> data/tuning/qgemm.json, attn_prefill.json + per-layer tables
#   3. 35B int4 TTFT 4k/32k (ref+fast), 128k (fast) + profile   4. 35B correctness (per-layer, PPL 32k, greedy)
#   5. 35B 128k reference TTFT      6. 4B int8 TTFT + correctness   7. summary.md
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
O=data/measurements/prefill_fast; PY=.venv/bin/python; S=scripts/prefill
mkdir -p $O
echo "queued $(date)"
# start after the 35B mix-child gate result (child evals use little host RAM; GPU lock interleaves with the int4 child)
L=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/logs/overnight_v3t.log
until grep -qE "^== child int4|EVAL DONE" $L || ! systemctl --user is-active --quiet oops-v3t; do sleep 120; done
echo "=== tests $(date)"
flock data/locks/gpu1.lock $PY -m pytest --noconftest -q tests/test_prefill_fast.py > $O/tests.log 2>&1; echo "tests exit $?"
step() {  # step <tag> <args...>: skip when <tag>.json exists (resumable)
  local tag=$1; shift
  if [ -s $O/$tag.json ]; then echo "skip $tag (done)"; return; fi
  echo "=== $tag $(date)"; "$@" > $O/$tag.log 2>&1; echo "$tag exit $? $(date)"; sleep 20
}
step k_dense_int4 $PY $S/tune_qgemm.py --parts dense --fmts int4 --tag k_dense_int4
step k_dense_int8 $PY $S/tune_qgemm.py --parts dense --fmts int8 --models 35b --tag k_dense_int8
step k_grouped $PY $S/tune_qgemm.py --parts grouped,moe --fmts int4,int8 --tag k_grouped
step k_attn $PY $S/tune_qgemm.py --parts attn,gdn --tag k_attn
step e2e35_ttft $PY $S/bench_prefill.py --what ttft,profile --depths 4096,32768,131072 --ref-max 32768 --tag e2e35_ttft
step e2e35_check $PY $S/bench_prefill.py --what check --ppl-tokens 32768 --prompts 8 --tag e2e35_check
step e2e35_ref128k $PY $S/bench_prefill.py --what ttft --depths 131072 --ref-max 131072 --tag e2e35_ref128k
step e2e4b $PY $S/bench_prefill.py --model models/hf/Qwen3.5-4B-Base --qckpt '' --precision int8 --what ttft,check --depths 4096,32768 --ref-max 32768 --ppl-tokens 32768 --prompts 4 --long-prompts 0 --free-gib 16 --tag e2e4b
$PY $S/summarize.py > $O/summary.log 2>&1
echo "ALL DONE $(date)"
