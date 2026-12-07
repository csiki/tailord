#!/bin/bash
# 11-10 Q5: engine A/B of the self-distilled MTP head (OOPS_MTP_SD) vs the served head. k3 (+k4/k5: better chain
# acceptance may move the best depth), FineWeb 4k/32k and OpenHands replay (held-out sessions), T=0/1.
cd /u/proj/oops
while systemctl --user is-active --quiet oops-mtpsd; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/mtp_sd; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
Q=$D35/runs/gptq_int4/qweights_head8_mtpq.pt; SD=${SD:-data/mtp_sd/run1/mtp_trained.pt}
C="--model $M35 --qckpt $Q --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 5"
echo "=== start $(date) SD=$SD"
for v in sd base; do
  E=""; [ $v = sd ] && E="OOPS_MTP_SD=$SD"
  env $E $PY scripts/bench_spec.py $C --depths 4096,32768 --contexts 4 --n-new 256 --temps 0,1 --configs k3,k4,k5 \
    --label mtpsd_$v > $O/bench_spec_$v.log 2>&1; echo "bench_spec $v exit $?"
  env $E $PY scripts/replay_bench.py $C --turns 24 --temps 0,1 --configs k3,k4 --out $O/replay_$v.json \
    > $O/replay_$v.log 2>&1; echo "replay $v exit $?"
done
echo "=== ALL DONE $(date)"
