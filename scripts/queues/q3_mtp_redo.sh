#!/bin/bash
# re-run MTP heads with the parent dense MLP (q3_mtp.py fix 11-30) for runs whose MTP failed or used the retrofit MLP
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
while systemctl --user is-active -q q3-wave1; do sleep 120; done
for r in 08B_ffn50 08B_ffn75 08B_moe8k2 08B_moe8k4 08B_moe8k2_seed7; do
  c=data/hwopt/q3/runs/$r/ckpt_200M
  [ -f $c/mtp.json ] && mv $c/mtp.json $c/mtp_moemlp.json
  .venv/bin/python scripts/hwopt/q3_mtp.py --ckpt $c --tokens 20e6 >> data/hwopt/q3/logs/mtp_redo.log 2>&1 || echo "$r failed" >> data/hwopt/q3/logs/mtp_redo.log
done
echo ALLDONE >> data/hwopt/q3/logs/mtp_redo.log
