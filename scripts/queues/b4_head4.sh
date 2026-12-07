#!/bin/bash
# 4B int8 RTN body + GPTQ int4 lm_head (speed tier candidate for maxtps: head = 12.9 % of the 4B step). GPTQ + v3 eval
# + maxtps_a2 gate on the A6000 (quality only), then bench on the 3090 Ti. Unit oops-4b-head4.
cd /u/proj/oops
PY=.venv/bin/python; O=models/tailord/qwen35_4b_3090ti_sa_maxtps/int8_head4; Q=$O/qweights.pt
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -f $Q ] || CUDA_VISIBLE_DEVICES=GPU-c26fff4f-ef6e-e375-f140-9467471c41b7 OOPS_GPU_SHARE=1 $PY scripts/quant/gptq.py --int8 'layers.*' --head int4 --out $Q > $O/gptq.log 2>&1 || { echo "gptq failed"; exit 1; }
tail -2 $O/gptq.log
for i in $(seq 1 10); do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $PY scripts/run_inner_eval_v3.py models/hf/Qwen3.5-4B-Base --oops int8 --qckpt $Q --out data/evals/v3/int8_head4.json --compare data/evals/v3/qwen35_4b_base_bf16.json --budget-min 44 > $O/eval.log 2>&1; rc=$?
  echo "eval rc $rc"; [ $rc -eq 0 ] && break; sleep 120
done
grep -E "ACCEPT|REJECT|pooled" $O/eval.log | head -3
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $PY scripts/bench_spec.py --precision int8 --qckpt $Q --k-max 3 --depths 4096,32768 --contexts 3 --n-new 256 --temps 0,1 --configs plain,k1,k3 --label 4b_int8_head4 > data/measurements/final_1105/4b_int8_head4.log 2>&1; echo "bench exit $?"
echo "=== DONE $(date)"
