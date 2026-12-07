#!/bin/bash
# 11-12: union drop tier speed on the current served engine (k3:ng=6, nodraft, attn split2): OOPS_MOE_TAU_U 0 / 0.08 /
# 0.10, agent replay 24 turns, interleaved twice, same session. Lossy: quality from the v3t union gate (int4_tu*.json).
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; O=data/measurements/tau_u_1112; mkdir -p $O
D35=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps; M35=models/hf/Qwen3.6-35B-A3B
C="--model $M35 --qckpt $D35/runs/gptq_int4/qweights_head8_mtpq.pt --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --k-max 7"
echo "=== start $(date)"
for r in 1 2; do for tu in 0 0.08 0.10; do
  OOPS_MOE_TAU_U=$tu $PY scripts/replay_bench.py $C --turns 24 --temps 0,1 --configs k3:ng=6 --out $O/replay_tu${tu}_$r.json \
    > $O/replay_tu${tu}_$r.log 2>&1; echo "tu $tu run $r exit $?"
done; done
echo "=== ALL DONE $(date)"
