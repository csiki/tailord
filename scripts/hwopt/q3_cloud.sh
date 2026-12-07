#!/bin/bash
# Retrofit DoE on a rented multi-GPU node (RunPod / Lambda; PyTorch >= 2.5 CUDA image). One worker per GPU, runs claimed
# atomically from the shared DoE (scripts/hwopt/q3_run.py). Usage on the pod, after copying the bundle (see below):
#   bash scripts/hwopt/q3_cloud.sh setup            # deps + parent checkpoints (~10 min)
#   bash scripts/hwopt/q3_cloud.sh run 2 3          # waves to run, all GPUs
#   bash scripts/hwopt/q3_cloud.sh pack             # results bundle (logs, evals, final ckpts, mtp.json) -> q3_results.tgz
# Bundle to copy from the workstation (~1 GB without parents):
#   tar czf q3_bundle.tgz oops scripts/hwopt scripts/run_inner_eval_v3.py data/hwopt/q3/data data/hwopt/q3/doe.json \
#       data/hwopt/vocab_counts.npy data/evals/datasets pyproject.toml
set -e
cd "$(dirname "$0")/../.."
case "$1" in
setup)
  pip install -q "transformers==5.20.2" "flash-linear-attention==0.6.0" safetensors datasets accelerate scipy xxhash numpy
  pip install -q causal-conv1d --no-build-isolation || echo "causal-conv1d build failed: GDN conv falls back to PyTorch (slower)"
  for m in Qwen3.5-0.8B-Base Qwen3.5-2B-Base Qwen3.5-4B-Base; do
    [ -f models/hf/$m/config.json ] || huggingface-cli download Qwen/$m --local-dir models/hf/$m
  done
  python -c "import torch;print(torch.cuda.device_count(), torch.cuda.get_device_name(0))";;
run)
  shift; n=$(python -c "import torch;print(torch.cuda.device_count())")
  mkdir -p data/hwopt/q3/logs
  for i in $(seq 0 $((n-1))); do
    CUDA_VISIBLE_DEVICES=$i OOPS_GPU_SHARE=1 OOPS_EVAL_GPU_ANY=1 nohup python scripts/hwopt/q3_run.py --wave "$@" \
      > data/hwopt/q3/logs/worker$i.log 2>&1 &
  done
  echo "$n workers started; tail -f data/hwopt/q3/logs/worker*.log";;
pack)
  tar czf q3_results.tgz data/hwopt/q3/runs/*/log.jsonl data/hwopt/q3/runs/*/retrofit.json data/hwopt/q3/runs/*/DONE \
      data/hwopt/q3/runs/*/ckpt_*/mtp.json data/hwopt/q3/evals $(ls -d data/hwopt/q3/runs/*/ckpt_200M 2>/dev/null)
  ls -la q3_results.tgz;;
esac
