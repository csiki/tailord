# Baseline: Qwen3.8-27B on the RTX 3090 Ti (strongest public single-GPU recipe)

Measured 2026-11-01/02, SM clock locked at 1860 MHz (clocks were unlocked after the ~01:09 reboot; all data here predates it), as the baseline for `tailord-Qwen3.8-27B-3090ti-*` (PLAN v3, D3). It reproduces the public
5070 Ti recipe (`third_party/ext/recipes-qwen3.8-27b-5070ti`, "v3": llama.cpp `4b1a27fa0` + `cuda-kernels.patch`)
on sm_86, next to stock llama.cpp at the same commit. The patch has no license file, so it is used here only for
local measurement and is not redistributed. Raw data: `data/baselines/qwen38_27b/`
(`bench/*.jsonl` llama-bench, `server/<build>-<quant>/*.json` + `server.log`, `nsys/` traces and test logs,
`summary.json`). Scripts: `scripts/bench_qwen38_27b/`.

## Headline

| (IQ3_S, q4_0 KV) | stock `4b1a27fa0` | patched (recipe v3) | patched / stock | 5070 Ti recipe v3 (their README) |
|---|---:|---:|---:|---:|
| plain decode tg128 @0 / @32k / @128k | 49.2 / 39.5 / 25.4 | **53.6 / 51.4 / 46.4** | 1.09 / 1.30 / 1.83× | — |
| prefill pp4096 | 1,387 | **1,593** | 1.15× | — |
| server + MTP, `benchmark.py` 7.3K, temp 0 | 68.5 | **88.1** | 1.29× | 122.4 |
| server + MTP, 15.7K / 62.5K / 92.9K chat, temp 0 | 62.1 / 57.0 / 47.0 | **88.9 / 91.5 / 74.1** | 1.43 / 1.61 / 1.58× | 109.6 / 99.7 / 100.2 |
| server prefill 15.7K / 92.9K | 1,207 / 849 | **1,379 / 934** | 1.14 / 1.10× | 2,200 / 1,814 |

Running the recipe as published (patched llama.cpp + unsloth UD-IQ3_S + its flags) gives **about 88–92 tok/s decode on 7–62K-token prompts at temperature 0, 74 tok/s at 93K, and prefill of 1.4K tok/s (15.7K prompt)**. That is 70–90% of the same recipe on the 5070 Ti. The strongest configuration measured on this card is the patched build with **fixed 3-token MTP drafts** (no adaptive), shown below. Prefill is the weak spot: 0.5–0.6× the 5070 Ti.

**The full recipe flags are not the best choice on sm_86.** Dropping `--spec-draft-adaptive` (fixed 3-token drafts, other flags kept) gives **92.8 / 93.0 tok/s at 7K / 15.7K with UD-Q4_K_M**, and plain MTP-3 on the patched build gives 94.5 tok/s at 7K with IQ3_S; see [Drafting ablations](#drafting-ablations).

## Build (task 1)

| Item | Value |
|---|---|
| Stock tree | `third_party/qwen38/llama.cpp-stock`, commit `4b1a27fa0eb875bbca4f6cfe936e3d65adc685c0` (build 11191) |
| Patched tree | `third_party/qwen38/llama.cpp-patched`, the same commit + `cuda-kernels.patch` v3, SHA-256 `06606651b7d801a15f77a16526c48d0cfaa943cd39c34a7209f908057b125a94` (matches the README; recipe repo HEAD `754e7ad`). `git apply --check` was clean; 58 files changed |
| Toolchain | system **nvcc 12.1.105**, gcc/g++ 11.4, driver 530.30.02 (CUDA 12.1 runtime), Ninja |
| Result | **Both trees built unmodified with nvcc 12.1 for sm_86. No source fix was needed.** The only patch-specific compiler output was `#177-D` "declared but never referenced" warnings in `fattn-mma-q4i8.cu`: its INT8 attention kernel body sits inside `#if BLACKWELL_MMA_AVAILABLE` and compiles to nothing for sm_86 |
| Patch tests (sm_86) | `test-gdn-replay`: bitwise identical over 400 batches. `test-sampling-coupled`: OK. `test-backend-ops -o MUL_MAT` 2107/2107, `-o GATED_DELTA_NET` 67/67, `-o FLASH_ATTN_EXT` **4127/4129**: 2 failures, both `hsk=hsv=256, nh=4, nr23=[6,1], kv=4096, q4_0/q4_0, v_max=1e-5` with NMSE 5.05e-4 / 6.0e-4 against a 5e-4 limit. These are marginal numeric misses on the patch's q4_0-direct MMA attention path (the one this card runs). Greedy server outputs from the two builds are coherent and share their prefixes |

Configure (`third_party/qwen38/build.sh <tree> 8`). It uses the recipe's flags minus the sm_120 / CUDA 13.1 / ccache / UI parts:
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16' \
  -DGGML_CUDA_COMPRESSION_MODE=size -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF \
  -DGGML_CUDA_NO_PEER_COPY=OFF -DGGML_CUDA_NO_VMM=OFF -DGGML_CPU=ON -DGGML_CPU_REPACK=ON -DGGML_OPENMP=ON \
  -DGGML_LLAMAFILE=ON -DGGML_BLAS=OFF -DGGML_LTO=OFF -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama-server llama-bench llama-cli -j 8     # 8 cores per tree, both in parallel
```

## Models (task 2)

Repository `unsloth/Qwen3.8-27B-GGUF`, revision `4ca720788d1e01f1bff70c033e0d0028fd02e502` (official-base quant, not
abliterated). Both files **embed the MTP/NextN head**: `qwen35.block_count = 65`, `nextn_predict_layers = 1`, and the
head is `blk.64.*`. In `models/gguf/Qwen3.8-27B-unsloth/` (`SHA256SUMS`, which matches the HF LFS oids):

| File | Bytes | SHA-256 | decode weight bytes/token* | MTP block |
|---|---:|---|---:|---:|
| `Qwen3.8-27B-UD-IQ3_S.gguf` | 12,040,883,104 | `d847e2c1…6f3864` | 11.133 GB | 0.351 GB |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 16,464,440,224 | `322e194f…123482` | 15.387 GB | 0.351 GB |

\* `scripts/bench_qwen38_27b/weight_bytes.py`: every tensor except `blk.64` (MTP) and `token_embd` (one row read per
token); `output.weight` is untied and counted. UD-IQ3_S is a mix (IQ3_S 3.7, IQ4_XS 2.6, IQ3_XXS 1.9, Q5_K 1.0 GB, …);
the recipe's Huihui GSQ-RCO IQ3_S is 12.12 GB, so the size is comparable. New downloads total 28.5 GB.

## llama-bench (task 3a)

GPU 1 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`). SM clock read 1860 MHz in every telemetry sample,
and no other compute process was on the GPU during any run (`bench/*.pre/.post/.tele`). Each suite ran under
`flock data/locks/gpu1.lock`. Flags: `-ngl 99 -fa 1 -ctk K -ctv K -b 512 -ub 256 -t 8 --delay 2` (the recipe's batch
and ubatch), `-r 5` for pp and tg@0/4k/32k, `-r 2` for 64k/128k. Values are mean tok/s; the stddev is ≤ 0.3 except
the first-rep ramp in pp512 (±47) and stock @64k (±1.5).

| build | quant | KV | pp512 | pp4096 | tg128@0 | @4k | @32k | @64k | @128k | eff. BW GB/s @0/4k/32k/64k/128k |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| stock | UD-IQ3_S | q4_0 | 1,413 | 1,387 | 49.2 | 48.1 | 39.5 | 32.4 | 25.4 | 563 / 554 / 476 / 409 / 352 |
| patched | UD-IQ3_S | q4_0 | 1,629 | 1,593 | 53.6 | 53.1 | 51.4 | 50.0 | 46.4 | 613 / 611 / 619 / 632 / 643 |
| stock | UD-IQ3_S | q8_0 | — | — | 49.3 | 48.5 | 41.5 | 35.7 | 27.9 | 563 / 561 / 522 / 490 / 447 |
| patched | UD-IQ3_S | q8_0 | — | — | 54.1 | 52.8 | 44.7 | 37.9 | 29.1 | 619 / 612 / 563 / 520 / 465 |
| stock | UD-Q4_K_M | q4_0 | 1,446 | 1,415 | 45.8 | 44.7 | 37.7 | 31.9 | 24.5 | 718 / 705 / 615 / 540 / 443 |
| patched | UD-Q4_K_M | q4_0 | 1,679 | 1,638 | 49.4 | 49.2 | 47.7 | 46.1 | 43.1 | 775 / 775 / 778 / 779 / 781 |

Effective bandwidth uses the same model as `docs/baselines_3090ti.md`: `eff_BW = (W + KV·(d+64) + S) × tok/s`, where W is
from the table above, KV per token is 16 attention layers × 2 × 4 KV heads × 256 at the cache type's bytes (q4_0 18.4 KB,
q8_0 34.8 KB), and S = 2 × 48 GDN layers × 48 v-heads × 128 × 128 × 4 B = 302 MB (fp32 state read+write). DRAM read
BW is 951.5 GB/s (`hw/3090ti/constants.yaml`). So plain decode reaches **59% (stock) / 64% (patched)** of DRAM BW for
IQ3_S and **75% / 81%** for Q4_K_M. At 128K, patched IQ3_S sits at 68% and stock falls to 37%. The IQ quant mix decodes
well below the bandwidth floor (8.4 ms floor vs 18.7 ms measured, patched @0), so there is real kernel headroom.

Notes:
- With q4_0 KV the patch holds decode almost flat with context (−13% from 0 → 128K; stock loses −48%). With q8_0 KV the
  patched advantage at long context mostly disappears (44.7 vs 41.5 @32k). The long-context gain is the patch's
  q4_0-direct attention, not a general attention speedup.
- Stock prefers q8_0 over q4_0 KV at long context (41.5 vs 39.5 @32k). Patched prefers q4_0 (51.4 vs 44.7).
- Q4_K_M plain decode is only 8% slower than IQ3_S for 38% more bytes, because IQ3_S's dequant is far from bandwidth-bound.

## llama-server with MTP speculation (task 3b)

`scripts/bench_qwen38_27b/server_suite.sh <build> <model> <tag> 131072`, under the flock. The patched build uses the
recipe's launcher flags verbatim (`pi2-llama-server`): ctx 131072, q4_0 KV, `-b 512 -ub 256 -t 8`, the reasoning
flags, `--temp 1.0 --top-p 0.95 --top-k 20`, and `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-adaptive
--spec-draft-type-k/v q4_0 --spec-draft-vocab draft-vocab-generic.txt --spec-draft-vocab-n 16384
--spec-draft-fuse-catchup --spec-coupled-sampling`. Stock does not have the last four flags. It gets the recipe's
documented stock configuration, `--spec-type draft-mtp --spec-draft-n-max 3` (F16 draft KV). Workloads are the
recipe's unmodified `benchmark.py` (7.3K `/completion`, 512 tokens, ×3) and `benchmark_chat.py` (chat, xhigh reasoning,
`ignore_eos`): short 120 tokens / 256 out ×2, mid 15.7K, long 62.5K, vlong 92.9K (512 out ×1), all at temperature 0.
`samp-*` runs use the server sampler (temperature 1.0, top-p 0.95, top-k 20, `--vary-seed`). Draft acceptance comes from
the server log (`draft acceptance = accepted / generated`, summed over the runs of a workload).

| build | quant | workload | prompt tok | decode tok/s | prefill tok/s | TTFT s | draft acc | mean len |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **patched** | UD-IQ3_S | bench7k (×3) | 7,322 | **88.1** | 1,443 | 5.1 | 0.577 | 2.65 |
| | | short (×2) | 120 | **104.7** | — | 0.1 | 0.806 | 2.97 |
| | | mid | 15,694 | **88.9** | 1,379 | 11.4 | 0.664 | 2.38 |
| | | long | 62,494 | **91.5** | 1,074 | 58.3 | 0.755 | 2.73 |
| | | vlong | 92,914 | **74.1** | 934 | 99.6 | 0.595 | 2.49 |
| | | samp-short T=1 (×3) | 120 | 80.0 | — | 0.1 | 0.646 | 3.15 |
| | | samp-mid T=1 (×2) | 15,694 | 91.0 | 1,374 | 11.4 | 0.595 | 2.66 |
| stock | UD-IQ3_S | bench7k (×3) | 7,322 | 68.5 | 1,271 | 5.8 | 0.540 | 2.62 |
| | | short (×2) | 120 | 88.1 | — | 0.1 | 0.749 | 3.23 |
| | | mid | 15,694 | 62.1 | 1,207 | 13.0 | 0.490 | 2.47 |
| | | long | 62,494 | 57.0 | 963 | 65.0 | 0.604 | 2.81 |
| | | vlong | 92,914 | 47.0 | 849 | 109.5 | 0.547 | 2.63 |
| | | samp-short T=1 (×3) | 120 | 75.1 | — | 0.1 | 0.585 | 2.75 |
| | | samp-mid T=1 (×2) | 15,694 | 57.6 | 1,218 | 12.9 | 0.429 | 2.29 |
| patched | UD-Q4_K_M | bench7k (×3) | 7,322 | 76.3 | 1,492 | 4.9 | 0.415 | 2.77 |
| | | short (×2) | 120 | 92.4 | — | 0.1 | 0.545 | 3.29 |
| | | mid | 15,694 | 69.0 | 1,420 | 11.1 | 0.357 | 2.43 |
| | | long | 62,494 | 69.0 | 1,097 | 57.1 | 0.406 | 2.70 |
| | | vlong | 92,914 | 69.1 | 957 | 97.2 | 0.434 | 2.93 |
| | | samp-short T=1 (×3) | 120 | 86.6 | — | 0.1 | 0.462 | 3.28 |
| | | samp-mid T=1 (×2) | 15,694 | 78.2 | 1,410 | 11.2 | 0.425 | 3.06 |
| stock | UD-Q4_K_M | bench7k (×3) | 7,322 | 72.4 | 1,297 | 5.7 | 0.589 | 2.76 |
| | | short (×2) | 120 | 81.6 | — | 0.1 | 0.663 | 2.97 |
| | | mid | 15,694 | 65.5 | 1,241 | 12.7 | 0.533 | 2.59 |
| | | long | 62,494 | 55.0 | 978 | 64.0 | 0.569 | 2.70 |
| | | vlong | 92,914 | 48.9 | 860 | 108.2 | 0.571 | 2.71 |
| | | samp-short T=1 (×3) | 120 | 71.8 | — | 0.1 | 0.538 | 2.61 |
| | | samp-mid T=1 (×2) | 15,694 | 54.5 | 1,239 | 12.7 | 0.385 | 2.15 |

Peak VRAM at ctx 131072 (`nvidia-smi -i 1`, 0.5 s samples): patched IQ3_S 15.0 GiB, stock IQ3_S 15.7 GiB,
patched Q4_K_M 19.1 GiB, stock Q4_K_M 20.6 GiB. 128K fits for both quants on 24 GB, with room to spare for IQ3_S.
(The scripts' own `peak_vram_mib` field reads the first GPU nvidia-smi lists, so it is not used.)

Speculation multiplies plain llama-bench decode by about 1.5–1.7× for patched IQ3_S (88.1 / 53.6 at 7K; 74.1 / ~48 at 93K) and by
1.4–1.6× for stock (68.5 / 48.5; 47.0 / ~29). Single runs at one prompt length vary by a few tok/s (the recipe README reports the same), so 1-run
cells are ±5%.

### Drafting ablations

All rows use the patched build at temperature 0. Decode tok/s for bench7k (×3) / short (×2) / mid 15.7K (×1), and draft
acceptance in the same order. Ablation rows ran at ctx 32768 with `QUICK=1` (`run_ablation*.sh`). The "full recipe" rows
are from the 131072-context runs above; context size has a negligible effect at these prompt lengths.

| quant | speculative flags | decode tok/s 7K / short / mid | draft acc 7K / short / mid |
|---|---|---:|---:|
| UD-Q4_K_M | full recipe (adaptive ≤5 + fused 16K vocab + catch-up + coupled) | 76.3 / 92.4 / 69.0 | 0.415 / 0.545 / 0.357 |
| UD-Q4_K_M | − coupled sampling (adaptive ≤5 + fused vocab + catch-up) | 83.7 / 95.2 / 77.3 | 0.541 / 0.646 / 0.503 |
| UD-Q4_K_M | − fused vocab / catch-up (adaptive ≤5 + coupled, full head) | 65.6 / 72.2 / 54.2 | 0.389 / 0.440 / 0.293 |
| UD-Q4_K_M | **fixed n=3** + fused vocab + catch-up + coupled (no adaptive) | **92.8 / 98.4 / 93.0** | 0.538 / 0.586 / 0.559 |
| UD-Q4_K_M | plain `--spec-type draft-mtp --spec-draft-n-max 3` (stock-style) | 84.5 / 84.0 / 84.7 | 0.558 / 0.577 / 0.583 |
| UD-IQ3_S | full recipe | 88.1 / **104.7** / 88.9 | 0.577 / 0.806 / 0.664 |
| UD-IQ3_S | − fused vocab / catch-up | 75.2 / 80.9 / 62.1 | 0.479 / 0.541 / 0.365 |
| UD-IQ3_S | plain MTP n=3 (stock-style) | **94.5** / 102.1 / **90.8** | 0.631 / 0.696 / 0.603 |

Findings:
- **On sm_86 the adaptive draft length (`--spec-draft-adaptive`, n_max 5) hurts.** Removing only it (fixed n=3, all
  other recipe flags kept) is the best Q4_K_M configuration: +22% at 7K and +35% at 15.7K over the full recipe, and
  +7–10% over plain MTP-3. The likely cause is that the generic 2–8-column mat-vec makes wide verify passes expensive
  on this card (see below), but adaptive still picks long drafts. Acceptance also drops noticeably whenever adaptive is
  combined with coupled sampling, even at temperature 0 (0.415 → 0.541 when coupled is removed). That interaction was
  not investigated further.
- The fused reduced-vocab drafting with catch-up is a clear win: removing it costs 14–30%.
- For IQ3_S, plain MTP-3 on the patched build beats the full recipe at 7K/mid (94.5 vs 88.1). The best Q4_K_M config
  (fixed n=3 + fused drafting) was **not measured on IQ3_S** and no long-context (62K/93K) or T=1 runs exist for the
  ablation configs: the follow-up full suite was queued but never ran because the GPU lock was held by other jobs, then
  the machine rebooted (~01:09). Expect IQ3_S + fixed-3 fused ≥ 94 tok/s at 7K; this needs one ~10-min run to confirm.
- **Recommended baseline to beat** (measured): patched build, fixed n=3 + fused vocab + catch-up + coupled, UD-Q4_K_M:
  **~93 tok/s at 7–16K, temperature 0**. Prefill 1.4–1.5K tok/s. Under the full recipe flags, UD-IQ3_S is the stronger quant
  (88–92 tok/s across 7–62K, 74 at 93K).

## What transfers to sm_86 and what doesn't (task 4)

Evidence comes from three places: (1) the patch's own arch gates; (2) nsys kernel names with `--cuda-graph-trace=node`
(`nsys/{stock,patched}-{tg,v5,pp,server}`, windowed by `scripts/bench_qwen38_27b/nsys_window.py`; `v5` = a
5-token batch at depth 8K, i.e. a verify pass); (3) A/B timings.

| Patch component | On sm_86? | Evidence |
|---|---|---|
| **Q4_0-direct MMA flash attention** (q4_0 K/V read by the mma_f16 kernel with cp.async; v1) | **Runs** | Gate is `cp_async_available` (≥ Ampere). Decode FA becomes `flash_attn_ext_f16` (+`flash_attn_stream_k_fixup_uniform`) instead of stock's `flash_attn_ext_vec` + `dequantize_block_q4_0`. FA time @8K drops from 6.5% to 2.4% of decode. Delivers the 1.83× at 128K. 2 marginal `test-backend-ops` NMSE misses |
| **GDN recurrent-state rollback by replay** (v3 #1) | **Runs** | `gated_delta_net_replay_cuda` (9,216 launches) and `gated_delta_net_seq_cuda`/`_short_cuda` replace `gated_delta_net_cuda`. GDN kernel time 12–14% → 6–7% of GPU time in prefill/decode; `test-gdn-replay` is bitwise identical |
| **Graph fusions + per-graph activation-quant cache** (v1/v2) | **Runs** | New kernels `add_rms_norm_mul[_seg]_f32`, `quantize_mmq_q8_1_silu_mul`, `quantize_mmq_q8_1_rms_silu_mul`, `gated_act_q8_kernel`, `ssm_conv_state_fused[_long]_f32`. `quantize_q8_1` launches per 32 tokens drop from 14,817 to 1,121, kernels per 32 decode tokens from 63.4K to 38.5K, and `concat`/`cpy_scalar`/`get_rows` disappear. Together with replay: decode @0 +9%, pp +15% |
| **Fused reduced-vocab MTP drafting + K/V-only catch-up** (v2) | **Runs** | Log line `init_fused: MTP drafting: 5 steps per graph over a reduced head of 16384 tokens (+8192 context rows)`; trace shows `k_get_rows_kq`, `soft_max_f32` and `argmax_f32` (650 each) |
| **Adaptive draft length 1–5 + per-width graph cache** (v3 #3) | **Runs, but mis-tuned for this card** | `mul_mat_vec_q` instances with ncols 1–7 appear in the server trace (stock: only 1, 2, 4). The cost model is learned online, but the verify cost on sm_86 is high (below), and for Q4_K_M acceptance drops; see ablations |
| **Gumbel-coupled sampling** | Compiled (guard `__CUDA_ARCH__ >= AMPERE`); `test-sampling-coupled` OK | The temperature-0 traces use `argmax_f32`; the T=1 runs ran with it on but were not traced |
| **Multi-column "s8" mat-vec for 2–8 tokens, fused mixed-type gate/up** (v3 #2; the verify-pass core) | **Does not run** | `ggml_cuda_mmvq_s8_usable()` requires `cc >= BLACKWELL && cc < DGX_SPARK`, and no `mul_mat_vec_q_s8/_s8w` appears in any trace. The 5-token pass uses the generic `mul_mat_vec_q<type,5>`, with **identical mmvq time to stock (26.1 ms in both)**. A 5-token verify costs 34.7 ms of kernel time vs ~18.5 ms for 1 token (1.9×). On the 5070 Ti this kernel cut the 8-token verify graph from 31.95 to 21.89 ms (their README); this card gets none of that |
| **Blackwell MMQ tweaks / warp-specialized prefill MMQ with `setmaxnreg`** (v3 #4) | **Does not run** | Every branch is gated by `blackwell_mma_available` / `BLACKWELL_MMA_AVAILABLE`. `mul_mat_q` instantiations are identical in both builds, and MMQ time in pp512 is the same (477 vs 480 ms). Prefill gains come only from the fusions + GDN |
| **INT8 (SageAttention-style) prefill attention `flash_attn_ext_q4i8`** | **Does not run** | Host gate `cc >= BLACKWELL && cc < RUBIN`, and the device body is compiled out (`#177-D` warnings). Large-batch FA takes the patch's ncols2 change only for Blackwell too |
| **PDL off by default** | Not applicable | PDL device code needs `__CUDA_ARCH__ >= HOPPER`; Ampere never used it |
| Mixed-type mmvq/MMQ thresholds "tuned on RTX 5090/5070 Ti" | Not applicable | `cc == BLACKWELL` branches; sm_86 keeps the stock heuristics |

**Summary.** On Ampere the patch keeps its algorithmic and fusion work: q4_0-direct attention, GDN replay, the fusions
and quant cache, and fused/adaptive MTP drafting. Those parts give **+9% plain decode, +15% prefill, 1.8× decode at
128K, and 1.3–1.6× server decode**. All of the v3 kernel work tuned for Blackwell is gated off: the 2–8-column mat-vec
that makes verification cheap, warp-specialized MMQ, and INT8 attention. The largest missing piece for a 3090 Ti build
is the verify-pass GEMV. With the generic kernel, a 5-wide verify costs ~1.9× a single-token step, which caps what
MTP can deliver. That is the obvious first target for `tailord-Qwen3.8-27B-3090ti`, together with IQ-quant decode
efficiency (59–64% of DRAM BW).

## Exact commands

```bash
# models
R=4ca720788d1e01f1bff70c033e0d0028fd02e502
curl -L --fail --continue-at - -o models/gguf/Qwen3.8-27B-unsloth/Qwen3.8-27B-UD-IQ3_S.gguf \
  https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/$R/Qwen3.8-27B-UD-IQ3_S.gguf     # same for UD-Q4_K_M
# llama-bench (per suite: flock gpu1.lock; pp / tg@0,4k,32k / tg@64k,128k)
scripts/bench_qwen38_27b/run_all_bench.sh      # -> bench_suite.sh <stock|patched> <gguf> <tag> <q4_0|q8_0> pp,tg,tglong
# llama-server + recipe benchmarks (one flock per build x quant)
scripts/bench_qwen38_27b/run_all_server.sh     # -> server_suite.sh <stock|patched> <gguf> <tag> 131072
# ablations (ctx 32768; QUICK=1 -> bench7k, short, mid only; SPEC_OVERRIDE replaces the speculative flags)
scripts/bench_qwen38_27b/run_ablation.sh; scripts/bench_qwen38_27b/run_ablation2.sh
# kernel census + patch tests
flock data/locks/gpu1.lock scripts/bench_qwen38_27b/nsys_suite.sh
flock data/locks/gpu1.lock scripts/bench_qwen38_27b/nsys_server.sh <stock|patched>
python3 scripts/bench_qwen38_27b/nsys_window.py data/baselines/qwen38_27b/nsys/patched-v5.sqlite v5
# tables
python3 scripts/bench_qwen38_27b/aggregate.py
```

## Caveats
- The recipe's `benchmark*.py` were run unmodified with `python3 -I` from the recipe directory (stdlib only; read before running).
  Nothing else from the external repo was executed. `build-draft-vocab.py` / `replay_bench.py` were not used, so there
  is no real-session replay; the generic draft vocabulary was used.
- Short-prompt and 1-run cells carry ±5% run-to-run noise. Greedy acceptance shifts with any numeric change.
- GPU 1 was shared with other agents; every timed job held `data/locks/gpu1.lock`, and pre/post process lists show no
  foreign compute processes during llama-bench suites.
