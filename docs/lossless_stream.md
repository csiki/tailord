# Lossless bf16 streaming for the PCIe-streamed parents ("idea B")

*2026-11-04. Code: `oops/lossless/` (codec, C++ CPU encoder/decoder, Triton GPU decoder, streaming helpers),
`scripts/lossless/` (entropy study, compressor, verify, microbench, end-to-end A/B, queue), `tests/test_lossless.py`.
Opt-in: `OOPS_PARENT_LOSSLESS=1` (or a store directory). Default paths are unchanged.*

## 1. Why

The bf16 parent references do not fit the 24 GB card. Their weights stream over the gen3 ×4 link (~3.3 GB/s) on
every pass:

- **27B dense parent** (`oops/model/parent_dense.py`): 51.3 GB per pass, about 15.5 s. Its v3t eval is estimated at
  13–22 h, most of it streaming.
- **35B MoE parent** (`oops/model/parent_backend.py`): prefill and scoring copy 1.6 GB of expert stacks per layer.

bf16 exponents carry only ~2.6 bits of information. Coding the exponent byte with an entropy coder and storing the
sign+mantissa byte raw (as DFloat11 does) cuts the bytes per pass by about a third, **with no change to any
weight**. The GPU decodes into the existing staging buffers, so every kernel sees the same bf16 bytes and the
outputs are bit-identical.

## 2. Plan (as executed)

1. **Entropy study** per tensor class on both models (CPU, mmap, sampled). Achievable ratio for:
   - (a) per-tensor Huffman;
   - (b) an ideal entropy coder (tANS/rANS ≈ H);
   - (c) a fixed-width dictionary with escapes.
2. **Format:** per-tensor blocks with offset tables, so the decode is massively parallel. Bit-exact, with a sha256
   check for every tensor.
3. **GPU decoder** (Triton) at ≫ 3.3 GB/s, decoding on its own stream so it overlaps the H2D of the next unit.
4. **Offline compressor:** a one-time CPU job, RAM-safe, resumable, with a CPU round-trip check before each unit is
   committed.
5. **Opt-in integration** in `parent_dense.py` (27B) and `parent_backend.py` (35B streamed-expert prefill).
6. **Eval:**
   - (i) round-trip hash of all tensors, CPU and GPU;
   - (ii) decoder microbench;
   - (iii) end-to-end pass time, old vs new;
   - (iv) projected eval saving.

## 3. Entropy study (`scripts/lossless/entropy_study.py` → `data/measurements/lossless/entropy_{27b,35b}.json`)

Method: 1 M values per tensor (16 random 64K-value chunks), every bf16 tensor ≥ 1 M values. Each value is split into
exp = bits 14..7 and sm = sign + 7 mantissa bits.

All figures are bits per value for the exponent stream; the sm byte costs 8 bits on top. "Huffman" is per-tensor and
length-limited. "fixed k" is a k-bit code for the 2^k − 1 most frequent exponents plus escapes at 40 bits each
(u32 position + u8).

| Model / class | H(exp) | Huffman | fixed 3 | fixed 4 | top-7 coverage | H(sm) |
|---|---|---|---|---|---|---|
| 27B, all classes (27.3 G values) | 2.567 | 2.608 | 4.04 | 4.007 | 0.974 | 7.972 |
| 27B mlp gate/up/down | 2.56–2.57 | 2.61 | 4.01–4.03 | 4.007 | 0.975 | 7.972 |
| 27B GDN qkv/z/out | 2.57–2.58 | 2.60–2.61 | 4.03–4.06 | 4.008 | 0.974 | 7.972 |
| 27B attention q/k/v/o | 2.59–2.64 | 2.62–2.68 | 4.06–4.22 | 4.01 | 0.97 | 7.972 |
| 27B lm_head / embed | 2.58 / 2.57 | 2.61 / 2.59 | 4.23 / 4.15 | 4.009 | 0.97 | 7.972 |
| 35B experts (32.3 G values) | 2.567 | 2.612 | 3.98 | 4.007 | 0.963–0.966 | 7.96 |

Resulting compressed / raw ratio:

| Scheme | Ratio |
|---|---|
| Ideal entropy coder | **0.660** |
| Huffman | **0.663** |
| Best fixed-width (3 or 4 bit) | 0.749 |
| fixed 4 | 0.750 |

Other findings:

- **Context does not help.** H(exp | previous exp) equals H(exp). Per-16K-chunk codebooks gain ≤ 0.015 bits.
- **The exponents are concentrated:** about 30 distinct values per tensor. The top value has p ≈ 0.30, the top 3
  cover 0.71–0.75, the top 7 cover 0.974.
- **Decision:** option (c), the fixed dictionary, saves only 25%. Huffman saves 33.7%. rANS would add 0.04 bits
  (0.25% of bytes), which is not worth the decoder complexity. **Per-tensor canonical Huffman, codes ≤ 12 bits.**

## 4. Format `oops-ll-huff-1` (`oops/lossless/codec.py`)

**Segment** = one tensor (or a row range of one), N values.

- `exp` is coded with a canonical Huffman code built from the segment's own histogram. Lengths are capped at 12 by
  halving the counts; the cost is negligible.
- `sm = ((v >> 8) & 0x80) | (v & 0x7F)` is stored raw.

**Parallel layout:**
- Groups of G = L·S values, with L = 128 lanes and S = 128 steps.
- In group g, lane j owns values g·G + s·L + j. Every decode step therefore stores L consecutive outputs, so stores
  and sm loads are coalesced.
- The lanes' bit streams are concatenated MSB-first in uint32 words. Each group starts on a word boundary.
- Offsets: `goff` (int64 bit offset per group) plus `lens` (uint16 bits per lane). The decoder takes the exclusive
  cumsum of `lens` inside the program.

**Parts**, each 256-B aligned:

| Part | Type | Contents |
|---|---|---|
| `lut` | int16 [4096] | sym \| len << 8 |
| `lut1` | int16 [256] | first-level table for codes ≤ 8 bits |
| `goff` | int64 [ng + 1] | bit offset of each group |
| `lens` | int16 [ng·L] | bits of each lane |
| `sm` | uint8 [N] | sign + mantissa |
| `words` | int32 [nw + 2] | bit streams + 2 words of tail padding |

**Overhead** beyond Huffman, per value:

| Item | Bits |
|---|---|
| lane lengths (16/S) | 0.125 |
| group offsets + word padding | ~0.006 |
| tables | ~0 |

Measured ratio: **0.6713–0.6725 per tensor**.

**S trade-off** (measured on `down_proj`):

| S | Ratio | GPU decode (contended GPU) |
|---|---|---|
| 64 | 0.680 | fastest |
| 128 | 0.6715 | ~150–190 GB/s |
| 256 | 0.6675 | 110–135 GB/s |

S = 128 is the default. S, L and LMAX are stored per segment, so a store may mix them.

**Unit** = what one streaming step moves. Its segments are concatenated in one file (one memcpy, one H2D, one launch
per segment):

| Model | Units |
|---|---|
| 27B | `L<i>`: block i's big tensors in `parent_dense._big_map` order. `H<k>`: lm_head rows [65536k, 65536(k+1)). |
| 35B | `E<i>`: layer i's stacked gate / up / down [E+1, …] (from `data/cache/parent_experts`). |

`index.json` records per segment: name, shape, N, part offsets, ratio and **sha256 of the source bytes**.

**Store:** `data/cache/parent_lossless/<model>/`.

## 5. GPU decoder (`oops/lossless/gpu.py`)

One Triton program decodes one group: 128 lanes in lock-step, 128 steps. Three kernels share the format:

| Kernel | Status | How it works |
|---|---|---|
| `window` | first version | gathers a 64-bit window (2 words) per lane per step. Slow at large S, because lanes are ~S·2.6/8 bytes apart, so each warp gather touches ~32 L1 lines. |
| `refill` | | each lane keeps a left-aligned 64-bit bit buffer and loads one word only when < 12 bits remain (~1 load per 12 steps). Fixes the large-S slowdown. |
| `2l` | **default** | `refill` plus a 256-entry first-level table (≤ 4 L1 lines per warp gather). Codes > 8 bits (~1%) do a masked second lookup. |

Integration, worker thread of `DenseStreamer.run_pass` (`_ll_stage`):
1. Unit file (page cache) → pinned `pz[b]` (memcpy).
2. → `gz[b]` (H2D, async on `cstream`).
3. → `decode_unit` on a separate `dstream` that waits for the copy event, writing into the existing `gbuf[b]`.

The event recorded after the decode replaces the H2D event, so the two-buffer protocol is unchanged. The H2D of unit
j+1 overlaps the decode of unit j, and the decode overlaps compute on the main stream.

Kernel variants are compiled on the main thread at init (`_ll_warmup`).

Extra memory: 2 × 0.515 GB of GPU `gz`. The pinned buffers are 2 × 0.515 GB instead of 2 × 0.77 GB.

The 35B parent (`parent_backend.moe_offload`, calls ≥ `STREAM_MIN` tokens) loads E<i> as 64 MB chunks. Each chunk is
memcpy'd to pinned memory and its async H2D is issued right after, so the H2D overlaps the next chunk's memcpy. Then
three decodes write into the existing `_BUF` tensors. Before, the copy was a synchronous pageable `copy_`.

## 6. Measurements

### (i) Round-trip hash

The compressor CPU-decodes every segment from the written file and checks its sha256 against the source before the
unit is committed.

| Model | Raw → compressed | Ratio | Time | Peak RSS |
|---|---|---|---|---|
| 27B | 51.24 → 34.42 GB (all 64 blocks + 4 head chunks) | 0.6717 | 307 s | < 3 GB |
| 35B | 64.68 → 43.46 GB (40 expert-stack units) | 0.6720 | 371 s | < 3 GB |

`scripts/lossless/verify.py` adds two checks:
- `--gpu --source`: every unit is GPU-decoded, D2H'd and its sha256 compared both with the index and with the
  source re-read.
- `--cpu --others`: in-memory round trip of every other bf16 tensor (27B embedding / MTP / norms / conv; 35B attention
  / GDN / router / shared / embedding / head). The 35B per-expert checkpoint tensors are skipped: their bytes are the
  store's source files.

Results:

- **`--cpu --others` (done):**
  - 27B: 500 store segments, 0 bad, plus 702 other tensors (4.3 GB), 0 bad.
  - 35B: 120 store segments, 0 bad, plus 963 other tensors (5.9 GB), 0 bad.
  - So every bf16 tensor of both models round-trips bit-exactly on the CPU.
- **`--gpu --source`:** pending (queued, GPU lock).

`tests/test_lossless.py` (11 tests, < 100 MB VRAM, `--noconftest`) passes. It covers:
- CPU and GPU round trips on edge cases: N not a multiple of a group, constant, all-bits, inf/nan/denormals;
- the store;
- `DenseStreamer.run_pass` on a tiny fake model on **both** the raw and the lossless worker path (every block and
  head chunk seen by `layer_fn` / `head_fn` equals the source, over 2 passes, plus `verify_lossless`);
- `ExpertLossless.load` with chunked copies.

### (ii) Decoder microbench

`scripts/lossless/bench_decode.py --lock` → `data/measurements/lossless/bench_decode.json`.

Unlocked numbers, with a foreign process at 100% on the GPU, so they are lower bounds. On the 89 M-value `down_proj`:
- S = 128 `2l`: 133–192 GB/s of bf16 output;
- S = 256 `refill`: 114–135 GB/s;
- S = 64: 190–360 GB/s.
- D2D copy on the same contended GPU: 650 GB/s.

Locked numbers: *pending*.

Even 100 GB/s is 0.5 s of GPU time per 51 GB pass, against ≥ 10 s of transfer: PCIe stays the bottleneck.

### (iii) End-to-end 27B pass A/B

`scripts/lossless/bench_pass.py` → `data/measurements/lossless/bench_pass.json`. Per mode:
- a warm-up pass;
- 2 empty passes (GB moved, s/pass, GB/s);
- full-vocab fp32 logits of a GSM8K-style prompt;
- a 48 × 2048-token likelihood scoring run.

The logits and scores must be bit-identical across modes.

Results: *pending*.

### (iv) Projection

Bytes per pass go from 51.24 to 34.42 GB (−32.8%). If the pass stays transfer-bound at the same link rate, the time
per pass also drops 32.8%: 15.5 → ~10.4 s.

The 27B parent eval is ~13–22 h. About 75–85% of that is pass streaming; the rest is compute hidden under transfer
plus scoring compute. The projected saving is **~25–28% of wall time (≈ 3.5–6 h)**. The measured s/pass replaces
this estimate once (iii) is in.

## 7. Usage

```bash
# one-time compression (own unit, MemoryMax 16G, nice; ~5 min for the 27B, ~7 min for the 35B experts)
systemd-run --user --unit=oops-ll-comp -p MemoryMax=16G -p MemorySwapMax=0 -p Nice=10 \
  --working-directory=/u/proj/oops --setenv=PATH=$PATH bash -c \
  "exec .venv/bin/python scripts/lossless/compress.py --model 27b >> logs/lossless/compress.log 2>&1 < /dev/null"
# use it
OOPS_PARENT_LOSSLESS=1 .venv/bin/python models/tailord/qwen38_27b_3090ti/scripts/eval_v3t_27b.py --backend parent ...
```

**Fingerprints do not change** (same weights, same outputs), so partial caches stay valid across modes.

**Page cache:** the store replaces the safetensors pages of the streamed tensors in the page cache (34 GB instead of
51 GB for the 27B). The 27B embedding is still gathered from the safetensors mapping.

## 8. Limits / next

- **SSD-bound if cold.** A cold store is read from the SATA SSD at ~0.55 GB/s, so the first pass is still disk-bound.
  It is 1.5× faster than raw because there are fewer bytes.
- **Possible decoder upgrades:** shared-memory staging of a group's stream, and S = 256 with the `2l` kernel. Only
  worth it if a locked measurement shows decode on the critical path.
- **Also applicable to** the 35B parent's CPU-expert decode (RAM bandwidth) and to any future streamed bf16 teacher
  (QAD).
