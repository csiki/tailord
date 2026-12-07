#!/bin/bash
# Run a chunked GPU job until it reports completion (exit 0); exit 3 = more chunks. 2 min between chunks so other
# agents can take the GPU lock.   scripts/qad/loop.sh <log> <cmd...>
log=$1; shift
cd /u/proj/oops
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while true; do
  "$@" >> "$log" 2>&1; rc=$?
  echo "[loop] $(date -Is) rc=$rc" >> "$log"
  [ $rc -eq 0 ] && break
  [ $rc -ne 3 ] && { echo "[loop] error rc=$rc, stopping" >> "$log"; exit $rc; }
  sleep 120
done
