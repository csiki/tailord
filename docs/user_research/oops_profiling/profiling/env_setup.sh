#!/usr/bin/env bash
# One-time / per-session setup of the 3090 Ti box for reproducible profiling. Run with sudo.
# Undo: nvidia-smi -rgc; nvidia-smi -rmc; nvidia-smi -pl <default>
set -u
GPU=${GPU:-0}

echo "== persistence mode (keeps driver loaded, removes first-call init jitter)"
nvidia-smi -i $GPU -pm 1

echo "== lock SM clock. Measure at a clock the card can HOLD under 450 W for minutes."
# 3090 Ti boosts to ~1.95 GHz but sags under sustained tensor load. Lock to a sustainable value;
# the sim then scales compute rates by (locked / spec). Re-run the suite at the unlocked default once
# to get the 'what users see' factor.
SM_LOCK=${SM_LOCK:-1755}
nvidia-smi -i $GPU -lgc $SM_LOCK,$SM_LOCK || echo "  (lgc failed: needs root + Volta+ driver)"
echo "== memory clock: GeForce often refuses -lmc; try, then just log it"
nvidia-smi -i $GPU -lmc 10501,10501 2>/dev/null || echo "  (lmc not supported; mem clock logged per sample instead)"

echo "== performance counters for non-root (Nsight Compute, CUPTI). Needs reboot if changed."
if ! grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params 2>/dev/null; then
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' > /etc/modprobe.d/nvidia-prof.conf
  echo "  wrote /etc/modprobe.d/nvidia-prof.conf -> run: update-initramfs -u && reboot  (or just run ncu with sudo)"
fi

echo "== no display / compositor on this GPU (it steals SM time + L2). Prefer: headless, iGPU for display."
nvidia-smi -i $GPU --query-compute-apps=pid,name --format=csv
nvidia-smi -i $GPU --query-gpu=display_active,display_mode --format=csv

echo "== CPU side: performance governor, pin bench process (PCIe/launch latency benches care)"
command -v cpupower >/dev/null && cpupower frequency-set -g performance >/dev/null
echo "   run benches as: taskset -c 2 python ..."

echo "== record state"
nvidia-smi -i $GPU -q -d CLOCK,POWER,PERFORMANCE,TEMPERATURE | head -80
