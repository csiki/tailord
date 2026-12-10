# Baseline LLM inference speed — RTX 3090 Ti (nvidia index 1)

Measured 2026-10-28 for PLAN §4 P2 (baselines) and 06 §5 Rank-1 step 0. Data:
`data/baselines/baselines.parquet` (one row per model × runtime × quant × test × depth). Raw
llama-bench JSONL and guard verdicts: `data/baselines/raw/*.json` (superseded/contaminated reruns are in `raw/superseded/`).

## Results (batch 1; tok/s = median of 5 reps; all rows guard-clean)

`tg128 @d` = decode of 128 tokens after a d-token context. `pp` = prefill tok/s. For HF, `pp4096` is
4096 / TTFT of a 1-token generate (TTFT includes one decode step). "% DRAM BW" = effective bandwidth
divided by measured DRAM read BW **951.5 GB/s** (`hw/3090ti/constants.yaml` `dram.read_gbps`).

| Model | Runtime | Quant | Weights read/tok (GB) | pp512 | pp4096 | tg128 @0 | tg128 @4k | tg128 @32k | % DRAM BW @0 / 4k / 32k |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| MiniCPM4.1-8B | hf-transformers 4.56.1 (dynamic_eager) | BF16 | 15.77 | — | 4,194 | 37.1 | 31.4 | — | 62% / 52% / — |
| MiniCPM4.1-8B | llama.cpp b11970 (5220213) | F16 | 15.77 | 5,548 | 5,196 | 56.1 | 55.5 | 52.2 | 93% / 93% / 92% |
| MiniCPM4.1-8B | llama.cpp b11970 (5220213) | Q4_K_M | 4.79 | 5,309 | 4,992 | 150.5 | 147.3 | 126.4 | 76% / 76% / 78% |
| MiniCPM4.1-8B | llama.cpp b11970 (5220213) | Q8_0 | 8.38 | 5,825 | 5,358 | 97.0 | 95.4 | 86.1 | 85% / 85% / 86% |
| Qwen3.5-4B-Base | hf-transformers 5.20.2 (dynamic_eager) | BF16 | 8.41 | — | 7,423 | 51.5 | 53.0 | 48.5 | 46% / 48% / 49% |
| Qwen3.5-4B-Base | hf-transformers 5.20.2 (static_compile) | BF16 | 8.41 | — | 7,395 | 68.7 | 60.6 | 23.6 | 61% / 55% / 24% |
| Qwen3.5-4B-Base | llama.cpp b11970 (5220213) | F16 | 8.41 | 8,557 | 8,405 | 92.8 | 91.7 | 83.5 | 83% / 83% / 84% |
| Qwen3.5-4B-Base | llama.cpp b11970 (5220213) | Q4_K_M | 2.70 | 8,093 | 8,286 | 193.1 | 188.1 | 156.1 | 57% / 58% / 64% |
| Qwen3.5-4B-Base | llama.cpp b11970 (5220213) | Q8_0 | 4.47 | 8,762 | 8,886 | 144.7 | 141.6 | 122.9 | 70% / 70% / 73% |
HF Qwen3.5-4B pp32768 (TTFT): 6,297 tok/s (eager) and 6,330 tok/s (static). llama-bench pp512 has a
slow first rep (clock ramp); medians are reported, and means are in `tok_s_mean`.

### Effective-bandwidth model
`eff_BW = (W + KV·(d+64) + S) × tok/s`
- **W** = weight bytes read per token, summed from GGUF tensor sizes (HF: safetensors bf16 sizes).
  The MTP block (`blk.32` / `mtp.*`) and vision tower are excluded because they don't run in plain decode.
  Qwen3.5 ties embeddings, so `token_embd` counts as the LM head. MiniCPM's untied input embedding counts as 0
  because only one row is read per token.
- **KV** per token (f16/bf16): Qwen3.5 = 8 attn layers × 2 × 4 kv × 256 × 2 B = 32 KiB; MiniCPM4.1 = 32 × 2 × 2 kv × 128 × 2 B = 32 KiB.
  These are equal. d+64 is the mean KV length over the 128 generated tokens.
- **S** (Qwen3.5 only) = GDN recurrent state read+written per token = 2 × 24 × 32 × 128 × 128 × 4 B = 100.7 MB (fp32 state assumed).

### Observations
- llama.cpp gets close to the bandwidth limit only for F16 (MiniCPM 93%, Qwen3.5 83%). Quantized decode
  falls further from it: **Qwen3.5-4B Q4_K_M runs at 193 tok/s = 57% of DRAM BW** (5.2 ms/token vs a 2.9 ms
  bandwidth floor). That ~2.3 ms of non-bandwidth time per token (dequant, GDN step, ~33 layers of small kernels,
  248K-vocab LM head) is the headroom Tailord kernels/megakernel go after. MiniCPM Q4_K_M reaches 76% because its GEMVs are bigger.
- Context scaling 0→32k: Qwen3.5 Q4 −19%, MiniCPM Q4 −16%. Both have 32 KiB KV/token, so the hybrid has no
  KV advantage over MiniCPM's 2-KV-head GQA at 32k. Qwen3.5's advantage is the smaller weight stream.
- Prefill (pp4096): Qwen3.5 ≈ 8.3–8.9k tok/s, MiniCPM ≈ 5.0–5.4k tok/s. Quantization barely changes it, as expected for compute-bound prefill.
- HF naive baseline: Qwen3.5 static cache + torch.compile = 68.7 tok/s at d=0, about 0.74× llama.cpp F16. It collapses at
  32k (23.6 tok/s) because the static cache runs SDPA over the whole preallocated cache with a mask. Dynamic eager holds ~50 tok/s
  and is CPU-launch-bound: the host load average was 8–16 from other jobs, and one earlier d=4k eager run measured 24.8 with large rep spread (superseded).
- Matches 06 §1.3's estimate of "~200 tok/s practical" for Qwen3.5-4B at 4.5 bpw (measured 193 at d=0, 188 at 4k).

## Versions
| Item | Value |
|---|---|
| GPU / driver | RTX 3090 Ti (PCI 08:00.0), driver 530.30.02, unlocked clocks (SM median ≈ 1995–2025 MHz, mem 10251 MHz), power limit 450 W |
| llama.cpp | tag **b11970**, commit `522021325546ea322b0b1e58a50f9dbf03a5f197` (2026-10-28), built with system **nvcc 12.1.105**, gcc 11.4, `CMAKE_CUDA_ARCHITECTURES=86`. nvcc 12.1 was sufficient for this tag |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B-Base` @ `1001bb4d826a52d1f399e183466143f4da7b741b` (llama.cpp arch `qwen35`, natively supported) |
| MiniCPM4.1-8B | `openbmb/MiniCPM4.1-8B` @ `3a8dfed9c79a45e07dbff95bcd49d792343fa1a3` (llama.cpp arch `minicpm`). The shipped config has no `sparse_config`, so InfLLM-v2 sparse attention is **off**: dense attention in both runtimes |
| Python | `.venv`: torch 2.10.0+cu126, triton 3.6.0, transformers 5.20.2, flash-linear-attention 0.6.0 (GDN fast path), gguf-py 0.19.0 (from the llama.cpp tree) |
| MiniCPM HF | Its `trust_remote_code` model is incompatible with transformers 5.x (`is_torch_fx_available` was removed), so it runs with transformers **4.56.1** installed in `third_party/py_tf456` (`PYTHONPATH=third_party/py_tf456`) |

## Exact commands
```bash
# build
cd third_party && git clone --depth 1 --branch b11970 https://github.com/ggml-org/llama.cpp
cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
cmake --build build -j 20 --target llama-bench llama-quantize llama-cli llama-completion
# convert / quantize (F16 GGUFs deleted after benchmarking; byte counts cached in data/baselines/gguf_bytes.json)
.venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py models/hf/<M> --outtype f16 --outfile models/gguf/<M>-F16.gguf
third_party/llama.cpp/build/bin/llama-quantize models/gguf/<M>-F16.gguf models/gguf/<M>-{Q8_0,Q4_K_M}.gguf {Q8_0,Q4_K_M} 24
# llama.cpp bench (guard check -> GPU lock -> telemetry monitor -> guard check, per suite)
.venv/bin/python scripts/run_baselines_llamacpp.py models/gguf/*.gguf
#   runs: llama-bench -m M -p 512,4096 -n 0 -d 0            -ngl 99 -fa on -r 5 -o jsonl --delay 2
#         llama-bench -m M -p 0 -n 128 -d 0,4096,32768      -ngl 99 -fa on -r 5 -o jsonl --delay 2
#   (defaults: -b 2048 -ub 512, f16 KV cache, 8 threads; env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1)
# HF naive baseline (one process per mode × depth; greedy generate, decode = 127 / (t(128) - t(1)))
scripts/run_baselines_hf.sh models/hf/Qwen3.5-4B-Base
PYTHONPATH=third_party/py_tf456 scripts/run_baselines_hf.sh models/hf/MiniCPM4.1-8B
# aggregate -> parquet
.venv/bin/python scripts/build_baselines_table.py
```

## Problems / caveats
- **Unlocked GPU users.** Five timed runs were flagged by `gpu_guard` and re-run until clean. One false positive came from our own
  llama-bench child pid, which is now registered as own. The torch-inductor compile workers were also flagged as foreign until `TORCHINDUCTOR_COMPILE_THREADS=1`
  was set (re-run gave identical numbers). The remaining flags were real foreign load at 98–99% SM: another agent's GPU pytest, plus
  `tests/test_gemv.py` / `scripts/bench_gemv.py` seen at 23:40. `tests/conftest.py` locks only `test_gpu_guard.py`, `test_harness.py`
  and `kernels*` modules, so **`tests/test_gemv.py` runs on the GPU without the lock**. `bench_gemv.py` also opens a CUDA context before taking the lock.
- HF MiniCPM: static cache + compile fails (the remote code's attention mask doesn't match the static-cache length). d=32k OOMs in prefill
  (the remote code materialises full-sequence fp32 logits). Only eager d=0/4k exist.
- HF Qwen3.5 eager decode is CPU-launch-bound, so it is sensitive to host load from other jobs.
- Q4_K_M uses llama.cpp's default mixed recipe (some tensors Q6_K, e.g. the tied 248K LM head), so the "4-bit" byte stream is 2.70 GB, not 2.3.
- Base checkpoint chosen for Qwen3.5 (retrofit parent). Decode speed is architecture-identical to the instruct model.

## Disk
models/hf 24.8 GB (Qwen3.5-4B-Base 8.8, MiniCPM4.1-8B 16) + models/gguf 19.8 GB (Q8_0 + Q4_K_M) + third_party 0.9 GB
≈ **45 GB** kept. Peak was ≈ 71 GB while the F16 GGUFs existed; they were deleted after benchmarking. `/u` free is now 82 GB.
