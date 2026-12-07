# int8 KV cache (2026-11-05)

Opt-in for the 35B fast path: `FastMoE(kv="int8")` or env `OOPS_KV=int8`. Default stays fp16.

## Format
- `L.kc` / `L.vc`: int8 `[1, KVH, max_len, D]`.
- `L.ks` / `L.vs`: fp16 `[1, KVH, max_len]`, one absmax scale per (kv head, token).
- Quantization: `s = fp16(max(|x|)/127)`, `q = clamp(rint(x/s), ±127)`, where x is the fp16-rounded normed and roped k
  (or v). The decode writer (`attn_decode._quant_row`, used in `step._attn_step_kernel`) and the prefill writer
  (`state.quant_kv_rows`) apply the same formula. Rows can differ by one LSB at rounding ties (fp32 division in Triton vs
  torch), measured at < 1% of elements.
- Bytes per token per layer: 2·KVH·(D + 2) instead of 2·KVH·2D. For the 35B (KVH = 2, D = 256) that is 1032 B vs 2048 B
  per attention layer.

## Paths
- **Decode / verify** (`attn_step`, T = 1..8 with G·T ≤ 64): the new rows are quantized in-kernel and written together
  with their scales. Cached tiles are converted exactly with `_i8_to_f16`. The K scale multiplies the score columns;
  the V scale is folded into P relative to the tile max, so P stays in fp16 range. BLOCK_N is 64 for int8.
- **Prefill** (reference and fast): the attention state is a `state.QKVCache`. `write` quantizes, and `.k` / `.v`
  return fp16 dequantized copies of the filled prefix. Prefill attention therefore reads the same values that decode
  will later read from the cache. Peak transient memory is one layer's dequantized prefix (268 MB at 128k for the 35B).
- **Snapshots**: `_mutable` includes the scale tensors.
- **Eval**: the fingerprint and model name include `kv8`, so eval caches never mix fp16-KV and int8-KV results.

## Tests
`tests/test_kv_int8.py`, 88 pass:
- kernel vs registry ref, T ∈ {1, 2, 3, 4, 8}, L ∈ {0, 5, 700, 5000}, plain and fused reduce, KVH 4 and 2;
- QKVCache round trip;
- FastMoE int8 alloc;
- decode-step logits close to fp16 KV with both ref and fast prefill;
- MTP-k == plain greedy for k = 1, 3, 5;
- greedy close to fp16 KV.

## Measurements
Unit `oops-kv8` (`scripts/queues/kv8_35b.sh`):
- `data/measurements/kv8/bench_int4_kv{int8,fp16}.log`: plain / k1 / k3 at 4k / 32k / 128k;
- the KV-sensitive v3t tasks (lm + long_context), `data/evals_v3t/parts/int4kv8_*.json`, compared with the
  `int4_*` parts.

Results: see the STATE.md ledger.
