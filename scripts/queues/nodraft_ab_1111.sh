#!/bin/bash
# 11-11: n-gram verify cycles without the MTP draft chain (OOPS_NG_NODRAFT=1; drafts made later only if the next
# cycle has no n-gram proposal) vs default, agent replay, same session. Then tests.
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/kernel_1111
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
echo "=== start $(date)"
for m in 0 1 0 1; do
  OOPS_NG_NODRAFT=$m $PY scripts/replay_bench.py $C --turns 24 --temps 0,1 --configs k3:ng=6 --out $O/replay_nodraft${m}_$((++i)).json \
    > $O/replay_nodraft${m}_$i.log 2>&1; echo "nodraft $m run $i exit $?"
done
echo "=== tests $(date)"
OOPS_NG_NODRAFT=1 $PY -m pytest -q tests/test_ngram.py tests/test_fast_moe_mma.py 2>&1 | tail -5
echo "=== ALL DONE $(date)"
