#!/bin/bash
# gpuviz queue 2026-11-05 night (3090 Ti): L2 topology, 35B MoE captures (2k/4k/8k) + their aten shapes.
# Waits for the 4B shapes unit. Every step takes the GPU lock itself.
cd /u/proj/oops
PY=.venv/bin/python
while systemctl --user is-active --quiet oops-gpuviz-shapes2; do sleep 60; done
echo "[$(date +%T)] topo_l2"; $PY scripts/gpuviz/topo_l2.py; echo "topo_l2 exit $?"
M35=models/hf/Qwen3.6-35B-A3B
Q=models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt
for d in 4096 2048 8192; do
  tag=35b_int4_d$((d/1024))k; [ $d = 4096 ] && tag=35b_int4
  echo "[$(date +%T)] capture $tag"
  $PY scripts/gpuviz/capture.py --tag $tag --model $M35 --precision int4 --moe-fmt int4 --qckpt $Q --depth $d \
      --with-clean --ring-log2 24 --min-free 21; echo "capture $tag exit $?"
  $PY scripts/gpuviz/shapes.py --tag $tag --model $M35 --precision int4 --moe-fmt int4 --qckpt $Q --depth $d \
      --min-free 21; echo "shapes $tag exit $?"
done
echo "[$(date +%T)] queue done"
