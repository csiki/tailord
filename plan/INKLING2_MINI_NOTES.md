# Inkling 2 Mini (Thinking Machines, 2026-11-20): notes for the loop / HWOPT track

Written 2026-11-21. Read-only research. Tags used below:
- **[code]**: read in the reference implementation.
- **[claimed]**: vendor-reported number.
- **[3p]**: third-party measurement.
- **[inf]**: my own inference or arithmetic.

## Sources
- Blog: https://thinkingmachines.ai/news/inkling-2-mini/
- Model cards:
  - HF Inkling 2 Mini: https://huggingface.co/thinkingmachines/Inkling-2-Mini (README, `config.json`)
  - HF varloop research model: https://huggingface.co/thinkingmachines/TML-d24-varloop-research
  - The same cards are at https://thinkingmachines.ai/model-card/inkling-2-mini/ and https://thinkingmachines.ai/model-card/tml-d24-varloop-research/
- Reference code. The HF repo ships no modeling `.py`.
  - transformers PR #51050 (`inkling2_loop`, commit 6173a2f): https://github.com/huggingface/transformers/pull/51050
    - Files: `modular_inkling2_loop.py`, `docs/.../inkling2_loop.md`.
    - It builds on `models/inkling2/modeling_inkling2.py`: https://github.com/huggingface/transformers/tree/main/src/transformers/models/inkling2
  - SGLang PR #51926, which adds loop serving and the `--inkling2-loop-share-cache` option: https://github.com/sgl-project/sglang/pull/51926
  - SGLang MTP drafter `python/sglang/srt/models/inkling2_mtp.py` (DSpark).
  - NeMo Automodel training PR #4861: https://github.com/NVIDIA-NeMo/Automodel/pull/4861
- Other:
  - HF blog: https://huggingface.co/blog/inkling2mini. It has the architecture figure and the B300 MTP benchmark image.
  - Goodfire interpretability write-up: https://www.goodfire.com/research/interpreting-inkling-2-mini/
- **There is no arXiv paper or tech report for the model.** The blog cites Universal Transformers (arXiv 1807.03819) and Attention Residuals (arXiv 2603.15031). The ablations exist only as blog charts.

---

## 1. Architecture facts

### Main shape
| item | value | src |
|---|---|---|
| Total params | 26.4B, about 20 GB on disk; NVFP4 in 20 layers, MXFP8 in the last 4 | [claimed], HF file size 19.5 GB |
| Active params | 3.4B per pass-equivalent; **5.4B "effective active"** at 3 passes (+~1.0B per extra pass) | model card |
| Layers | 24 physical, 48 layer visits per token: layers 0–5 once, **6–17 ×3**, 18–23 once | [code] `loop_config {core_start 6, core_end 18, num_passes 3}` |
| d_model | 2304 | [code] |
| Attention heads | 24 query heads, 8 KV heads (GQA 3:1), head_dim 128, in both SWA and global layers | [code] |
| Attention mix | Repeating 6-layer block: **5 sliding-window layers (window 1024) + 1 global**. Global layers are 5, 11, 17, 23. | [code] `local_layer_ids` |
| Linear attention / GDN | **None.** Pure softmax attention, made hybrid by SWA. | [code] |
| Context | 1M tokens (`model_max_length` 1048576) | [code] |
| Vocab | 201,024 padded; 200,058 real. Untied embed and unembed. | [code] |

### Attention details [code]
- No RoPE in the decoder. Position comes from a **hidden-state-conditioned learned relative-position bias**: `d_rel` = 16 per head over a bank of 1024 distance profiles, zero beyond 1024 tokens.
- Global layers also use log-n query scaling from 8192 tokens on.
- Every layer has a learned per-head **attention sink** logit and a **sigmoid output gate**.
- Q and K are L2-clipped.
- **Short causal convolutions** (kernel 4) sit on K and V. In the global layers they are *dynamic* convolutions, with per-token taps.
- Each layer also has kernel-4 convolutions after attention and after the MLP. These carry per-sequence conv state like a GDN conv.

### MoE [code]
- Every layer is MoE: **128 routed experts, top-8**, expert FFN width 1152 (0.5·d), **no shared expert**.
- The router uses sigmoid scores with an aux-free bias correction. Selected weights are renormalized and ×8.
- The SwiGLU is soft-capped (gate cap 4, up cap 25). Final logits are soft-capped at 30.
- Training started at **384 experts, top-8 (sparsity 48)**. Midtraining pruned to the 128 most-used experts per layer, then healed on **1T distilled tokens** from a larger internal Inkling [claimed].

### Attention residuals [code]
Instead of one running residual sum, every 6 layers form a "block". Each layer's attention and MLP inputs are a learned softmax mix over earlier block outputs: one learned query per input, using RMSNorm on keys and values.

### Param check [inf]
- Experts: 3·2304·1152 = 7.96M each; ×128×24 = 24.5B.
- Attention, with the Q/K/V/O/gate projections: about 26M per layer, 0.62B total.
- Embedding + unembedding: 0.93B. Vision tower: about 0.3B.
- Sum: about 26.4B ✓.
- Per layer visit: 8 experts (64M) + attention (26M) ≈ 90M. 12 extra visits per extra pass ≈ **1.08B per pass** ✓.

### The loop [code]
**How it loops.**
- The middle 12 layers (blocks 2–3) run `num_passes` = 3 times. The count is fixed: no halting and no early exit.
- The research checkpoint `TML-d24-varloop-research` has the same architecture with `is_varloop: true`. Its pass count is chosen at inference time; it was trained on 1–5 passes.

**Pass input.**
- Every pass **restarts from the prelude output** (hidden state and block states after layer 5). Pass p+1 does *not* take pass p's output as its residual stream.
- Pass p's information arrives only as a **"message"**:
  - Each core layer has 4 learned queries (Q, K, V, MoE input). Each query does a softmax depth-attention over pass p's two block outputs plus its final hidden state (`Inkling2LoopMessageAttentionResidual`).
  - The message then goes through a low-rank gate (rank 64): `x ← (1 − tanh(F·z))·x + tanh(G·z)·m`, with `z = P[RMSNorm(x); RMSNorm(m)]`.
  - Gates are **per layer and shared by passes 2 and 3**. They are zero-initialized, so looping starts as a no-op, and their gain grows during training.
- K and V can therefore get different inputs from Q. That makes each pass's KV a *different function* of the token.
- The coda (layers 18–23) reads the **last pass's** blocks. It also reads the prelude blocks, which are shared.

**What is per-pass.**
- No per-pass embeddings, LoRA or norms. Weights are fully shared across passes.
- Pass-specific parameters are only the message queries and gates, which are used by passes 2 and up.
- Per-pass *state*: see the cache handling below.

**KV and state across passes (key for us).**
- **Each layer visit keeps its own KV cache and its own short-conv states.** The cache has 48 layers, not 24.
  - transformers: `cache.layers += deepcopy(loop layers) * (num_passes−1)`. Doc note: *"Every pass through the loop layers keeps its own keys, values and convolution states."*
  - Pass p of token t attends to **pass-p** K/V of earlier tokens.
- SGLang adds `--inkling2-loop-share-cache`, **only for the varloop checkpoint**:
  - *"Share one K/V cache per loop core layer across passes … Every pass writes the shared cache, so later tokens read the last pass's K/V. By default each pass keeps its own cache."*
  - Conv states stay per pass even with this option.
  - **No quality numbers are given for it.** It is an inference hack, not the training configuration (the HF and NeMo training code has per-pass caches only).
- Global-attention visits: 2 outside the loop + 2 core layers × 3 passes = **8 global KV layers**, against 4 physical global layers.
- KV size, bf16 [inf]:
  - Global: about 32 KiB per token (8 × 4 KiB).
  - SWA: 40 visits × 4 KiB × 1024 tokens ≈ 160 MiB fixed.

**Dependency structure / parallelism.**
- Pass p+1 of token t needs pass p of the **same** token (through the message) and pass-(p+1) KV of earlier tokens.
- Decoding is strictly sequential: 48 visits per token.
- **No PLT-style cross-token loop pipelining is used or claimed.** Their speed chart explicitly counts "repeated reads across loops".

**Training.**
- Looping was introduced during training with closed gates; the blog does not say at which stage for the main model.
- Varloop model: shares pretraining and the first stage of midtraining with Inkling 2 Mini. The rest of midtraining sampled **1:2:6:2:1 over 1–5 passes**; post-training (RL) used 3 passes only.
- Main model after pruning: 1T-token distillation heal, then SFT, then RL (2.2T tokens, 2,000 steps), then on-policy distillation [claimed].
- Nothing is said about truncated backprop through loops. The NeMo fine-tuning code backprops through all passes with activation checkpointing [code].
- Expert layers were trained end to end in NVFP4 on GB300 [claimed].

**Inference cost per token.**
- About 5.4B weight-activations per token, i.e. about 10.8 GFLOP plus attention.
- At batch 1, routed experts differ by pass, so **expert weights are re-read on each pass**.
- Their 614 GB/s BF16 roofline gives **54.4 theoretical tok/s** (614/54.4 = 11.3 GB per token ≈ 5.6B params × 2 B).

### MTP / speculative decoding [code + claimed]
- A separate `mtp.safetensors` (636 MB) holds a **DSpark** drafter: 3 dense layers (FFN 9216), 2 of them SWA.
  - `block_size` = 8, i.e. 7 drafted tokens per cycle.
  - A Markov/RNN head (rank 256) sits on the target LM head.
  - The drafter reads features from **layer visits 5, 23, 41 and the final state (48)**, so it sees every pass.
- SGLang gsm8k accept length [3p, PR #51926]:
  - Fixed-loop model: **3.93** (GB300) and **4.07** (H200).
  - Varloop model: 2.78.

---

## 2. Their numbers

### 2a. Headline benchmarks [claimed]
From the blog and model card, against dense 27–31B models and a 12B/124.5B MoE.

| bench | Inkling 2 Mini (5.4 eff / 26.4) | Qwen3.8-27B (dense) | Gemma 4 31B | Nemotron 3.5 Super VL (12/124.5) |
|---|---|---|---|---|
| AA Index v5 | 20.1 | 20.1 | 4.4 | 13.6 |
| DeepSWE v1.1 | 48.2 | 42.2 | 0.3 | 24.7 |
| SWE-bench Verified | 79.2 | 77.8 | 46.1 | 71.1 |
| SWE-bench Pro v2 Hard | 77.9 | 73.8 | 14.2 | 44.1 |
| Terminal Bench v2.1 | 71.6 | 73.0 | 43.4 | 60.7 |
| BrowseComp | 79.0 | 61.6 | 37.0 | 78.9 |
| HLE-Diamond | 15.2 | 15.3 | 7.2 | 8.8 |
| ARC-AGI v1/v2 | 84.5/49.3 | 87.5/42.4 | – | 22.7/1.5 |
| MRCR v2 8-needle 256–512K | 46.4 | 38.0 | – | 5.7 |
| AA-Omniscience score | −8.6 | −6.4 | −48.5 | −2.9 |
| MultiChallenge | 50.0 | (higher; not given) | | |

**Speed vs quality** (blog scatter; 614 GB/s, BF16, batch 1):

| model | theoretical tok/s | DeepSWE | SWE-Pro-Hard |
|---|---|---|---|
| Inkling 2 Mini | **54.4** | 48.2% | 77.9% |
| Qwen3.8-27B | 11.4 | 42.2% | 73.8% |
| Qwen3.6-35B-A3B | 102.3 | – | 28.1% |
| Gemma 4 26B-A4B | 80.8 | 0% | 11.8% |

- They do not give a matched non-looped twin at equal total or active parameters in the public benchmarks.
- These are not like-for-like comparisons: different training data and recipes, plus 1T tokens of distillation from a bigger model.

### 2b. Loop ablations [claimed, blog]
- **Where to loop.** At step 2,000, equal training compute, 3 passes, unpruned:
  - Looping the middle 12 layers (7–18) gave a **compute-equivalent gain of 1.51–1.91×**.
  - Looping the last 12 layers (13–24) gave **1.24–1.36×**.
  - Middle beat last on **27 of 28** evals.
- **Looped vs non-looped** (unpruned, on their scaling ladder): the non-looped model cost **7.5% less to train** but needed **140% more inference compute (2.4×)** to match the looped model's loss on **512k-token agentic traces**.
  - Note: long context is where per-pass KV helps most (see MRCR below).
- **Varloop pass sweep** (model card). The model was trained mostly at 3 passes, so 1 pass is out of distribution and **not a fair non-looped baseline**.

| bench | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| DeepSWE v1.1 | 0.7 | 28.3 | 47.4 | 46.9 | 48.2 |
| SWE-Pro v2 Hard | 39.7 | 69.1 | 78.9 | 76.0 | 78.4 |
| SWE-bench Verified | 56.3 | 76.5 | 78.7 | 79.3 | 79.6 |
| BrowseComp (no ctx mgmt) | 29.4 | 53.8 | 65.7 | 69.4 | 71.0 |
| GPQA Diamond | 69.6 | 79.2 | 84.2 | 81.9 | 83.1 |
| HLE (text) | 10.5 | 20.0 | 24.9 | 25.4 | 25.9 |
| Apex 2025 | 3.1 | 10.4 | 19.8 | 15.6 | 18.8 |
| MathVision | 74.8 | 84.9 | 86.6 | 87.8 | 88.1 |
| **MRCR v2 256–512K** | 27.2 | 65.2 | **89.2** | 93.4 | 92.1 |
| GraphWalks BFS 256K | 23.5 | 56.0 | 64.3 | 64.3 | 63.8 |
| SimpleQA Verified | 6.3 | 6.5 | 7.3 | 6.8 | 6.7 |
| AA-Omniscience acc | 15.5 | 16.3 | 18.4 | 18.0 | 17.4 |
| WorldVQA | 11.3 | 13.0 | 14.2 | 14.3 | 13.5 |

Error ratio (100 − s₃)/(100 − s₁) [inf]:
- Agentic and reasoning: about 0.35–0.55 (SWE-Pro 0.35, GPQA 0.52, DeepSWE 0.53).
- HLE: 0.84–0.97.
- Long context: MRCR 0.15, GraphWalks 0.47.
- **Knowledge recall: 0.94–0.99, i.e. flat.**
- Going from 3 to 5 passes adds roughly +0 to +2 points. Gains saturate at the trained pass count.

**N-Hop lookup, no CoT** [claimed, chart data]. Accuracy by hop count:

| passes | hop 2 | hop 3 | hop 4 | hop 5 | hop 6 |
|---|---|---|---|---|---|
| 1 | 64.9 | 33.6 | 15.5 | – | – |
| 2 | 98.6 | 70.9 | 30.9 | – | – |
| 3 | – | 95.1 | 65.9 | 33.5 | – |
| 5 | – | – | 88.1 | 58.9 | 32.1 |
| 10 | – | – | 89.2 | 64.4 | 43.4 |

- Interpolated hop count at 50% accuracy [inf]: **2.48, 3.52, 4.49, 5.33, 5.69** for 1, 2, 3, 5, 10 passes. That is about +1 hop per pass, saturating beyond the trained range.

**No-CoT time horizon** (Think Fast) [claimed]:
- Varloop: 16 s at 1 pass, 26 s at 2, 37 s at 3, 42 s at 5, 40 s at 10.
- Main model: 41 s.
- The 95% CIs are wide: 3–59 s for the main model at 3 passes.

**CoT length vs passes** (GPQA-D, questions correct at every pass count) [claimed]:
- Mean reasoning tokens: **3703** at 1 pass, **1731** at 3, **1661** at 5.
- At equal reasoning-token budgets, accuracy is higher with more passes. Loops partly trade for CoT tokens.

---

## 3. Inference and systems claims
- **Roofline:** 54.4 theoretical tok/s at 614 GB/s BF16, batch 1, counting loop re-reads [claimed]. That is about 4.8× Qwen3.8-27B at similar coding scores.
- **Measured SGLang on one B300, 1k-token input / 1k-token output** [3p, HF blog image]:

| concurrency | no MTP (tok/s, ms/token) | DSpark MTP (tok/s, ms/token) | speedup |
|---|---|---|---|
| 1 | 33.6, 29.7 ms | **147.8**, 5.2 ms | 4.4× |
| 4 | 126.8 | 534.6 | 4.2× |
| 16 | 434.5 | 1620.5 | 3.7× |
| 64 | 1319.9 | 4058.8 | 3.1× |

- The 29.7 ms per token without MTP is far below roofline on a B300 [inf]. This decode is latency/launch-bound: 48 sequential visits, eager-ish kernels. MTP hides that cost.
- **Local:**
  - Ollama on Macs with 32 GB or more; ran offline on an M5 Pro 48 GB.
  - DGX Spark with native NVFP4.
  - GGUF builds: IQ4_NL and Q8_0.
  - llama.cpp had a bug where NVFP4 scales were missing on pass 2–3 slots (PPL 130 vs 7.65), PR #32704.
- **Intelligence per watt** [3p, Stanford]: 0.703 vs 0.430 for Qwen3.6-35B-A3B. Not like-for-like: MXFP8 at low effort for Inkling against NVFP4/INT4 for the others.
- **VRAM:** 26.4B at int8 ≈ 26.4 GB, which does **not fit a 24 GB 3090 Ti** [inf]. It needs about 4.5-bit weights, i.e. the native NVFP4 (~20 GB with MXFP8 tail) or IQ4.
- **Our-card ceilings** [inf]:
  - int8 (if it fit): about 5.6 GB read per token → about 180 tok/s at 1008 GB/s before KV and overhead.
  - 4.5-bit: about 3.2 GB → about 310 tok/s.

---

## 4. Lessons for us (ranked)

**1. Our shared-KV/state-across-loops assumption is not what this model does.** Status: [code] fact, [inf] consequences.
- Inkling trains and serves with **per-pass KV and per-pass conv state**. Shared KV exists only as an untested SGLang inference flag on the varloop checkpoint.
- The biggest per-pass effect in their data is **long context: MRCR 27 → 65 → 89 → 93**. Per-pass KV turns 4 physical global layers into 8 distinct attention "views".
- Consequences for our search:
  - (a) Add `loop_kv ∈ {shared, per_loop}` to the search space. Keep shared as the cheaper, *unvalidated* option and add a quality penalty or uncertainty flag on long-context and code for shared.
  - (b) Per-loop GDN state is cheap (state is O(1) in context), so default GDN to per-loop state.
  - (c) KV *bandwidth* is K× in **both** modes, because every pass attends over the cache. Per-loop costs only KV *capacity*: K× for the looped full-attention layers. With k_attn spacing and SWA-like layers this is small.
  - Check our simulator: it must charge K× KV reads even when KV is shared.

**2. PLT cross-loop parallelism is not validated by this model, and MoE weakens its payoff.** Status: [inf].
- Inkling's loops are strictly sequential per token, and the vendor's own roofline counts re-reads.
- With routed experts in the looped layers, passes route to different experts, so **expert bytes are re-read per pass**. Even a PLT schedule only amortizes attention, router and shared-expert weights, plus whatever experts happen to overlap.
- In Inkling those amortizable parts are about 26M of the 90M per visit (~30%).
- For our simulator, mode P (LOOPING.md) on an MoE core should save only `(non-routed bytes + overlap·routed bytes)`, not the full core.
- If we want P with MoE, the core should be dense or attention/GDN-heavy, or we should prefer looping a dense or shared-expert core.

**3. The loop quality prior roughly holds for reasoning, but needs three fixes.** Status: [inf] fit to [claimed] data.
- **Use visit ratio V, not K, for partial loops:** V = 1 + f·(K−1), where f is the looped fraction of layers. Inkling has f = 0.5 and K = 3, so V = 2.
- **Loss-based fit.** Model the gain as 1 + c·ln V:
  - Middle loop: 1.51–1.91× at V = 2 gives **c ≈ 0.74–1.31**.
  - Last-layer loop: 1.24–1.36× gives c ≈ 0.35–0.52.
  - Our reasoning c = 0.9·1.08 = **0.97 sits inside the middle-loop range**. Keep it for *middle* loops and use about half for late or whole-stack-including-coda loops.
- **Serial-hop fit (N-Hop, no CoT).** hops(V)/hops(1) = 1 + c·ln V:
  - c ≈ 1.17 at V = 2 and 1.05 at V = 3 (5 passes).
  - It falls to 0.76 at V = 5.5 (10 passes, beyond the trained range).
  - Same order as our 0.97 (and biased up, because 1 pass is out of distribution for the varloop model).
- **Saturation.** Gains go flat beyond the *trained* pass count: 3 → 5 passes adds +0 to +2 points even though 5 was in training at low weight. Cap the multiplier at the trained K, or use 1 + c·ln(min(V, V_train)).
  - The ln form fits K = 1..5 well. The 10-pass N-hop point is 15% below the ln extrapolation.
- **Knowledge.** Recall benchmarks are flat: SimpleQA, WorldVQA and AA-Omniscience have error ratios of 0.94–0.99.
  - Our "storage unchanged" assumption is ✓.
  - Keep the 0.36 knowledge-*manipulation* coefficient off pure-recall categories. The data show **~0** for recall.
- **Long context.** Add a positive long-context loop term when KV is per-loop; don't apply it when KV is shared, which is unknown.

**4. Loop the middle and keep a prelude and coda.** Status: [claimed].
- Middle beats last on 27 of 28 evals; 1.51–1.91× vs 1.24–1.36×.
- Add a `loop_span` (prelude/core/coda split) to the search space instead of looping the whole stack.
- Inkling uses 25% prelude, 50% core, 25% coda, with block-aligned boundaries.

**5. Cheap cross-pass plumbing.** Status: [code]. Every pass restarts from the prelude state and receives the previous pass only through a gated message.
- Message: depth-attention over the previous pass's block outputs, with rank-64 forget/gain gates per Q, K, V and MLP input.
- The gates are zero-initialized, so loops can be retrofitted stably.
- Cost: about 4×(2d·64 + 2·64·d) ≈ 2.4M params per core layer (negligible bytes).
- This is a concrete design for the L2/L3 retrofit arms. It is closer to "restart plus message" than to our "last-state" or "UpLoop" variants, and worth an arm.
- Attention residuals (block-level depth attention) are the enabler. They are also cheap.

**6. MTP plus loops is complementary, not competing, at least on datacenter hardware.** Status: [3p].
- DSpark block-8 drafter: accept length about 4 on gsm8k, **4.4× speedup at concurrency 1**.
- The drafter reads hidden states from *every pass* (visits 5, 23, 41, 48).
- Accept length falls to 2.78 on the varloop checkpoint.
- For us: keep k ≈ 7-draft blocks in the search space for looped builds, and let the drafter take multi-visit features. Loops make the verify forward heavier, so the MTP payoff grows with loop cost.

**7. Prune-then-heal is a real recipe at scale.** Status: [claimed].
- 384 → 128 experts (−2/3) at one point in midtraining, then a 1T-token distillation heal recovered pre-prune quality.
- This supports our HWOPT "heal" step and suggests **expert pruning as a search operator** (E down, fixed top-k) to hit the VRAM budget. It needs far fewer heal tokens than 1T at our scale (unknown).

**8. General architecture data points** [code/claimed]:
- Narrow width (d = 2304) and shallow storage (24 layers) with a 2× visit loop competes with dense 27–31B models on agentic coding. On chat and instruction following it loses to Qwen3.8-27B (MultiChallenge 50.0, ComplexConstraints 33.4).
- SWA(1024):global = 5:1, NoPE plus a learned relative bias, attention sinks, output gates and K/V short convs reach 1M context. MRCR 46.4 at 256–512K beats Qwen3.8-27B's 38.0.
- Our GDN hybrids are an alternative to this softmax-only SWA design. They do not show that SWA is worse.
- Fine-grained MoE without a shared expert (128 × 1152, top-8).
- Loops shorten CoT: 3703 → 1731 reasoning tokens (1 → 3 passes) on GPQA-D at similar or higher accuracy. **At equal tok/s, a loop costs speed but saves tokens per answer.** If our objective is answer latency rather than tok/s, credit loops with roughly 2× fewer reasoning tokens on hard reasoning. Treat that as an upper bound from one benchmark.

### Contradictions with our assumptions (summary)
- **Shared KV/state across loops:** contradicted as a *trained* design. Inkling uses per-pass KV and conv state; the shared option is untested.
- **PLT cross-loop parallel decode:** not used; dependencies are sequential. Payoff is weak with a routed-MoE core [inf].
- **Unbounded ln K growth:** contradicted beyond the trained K, which plateaus.
- **Loop prior for reasoning:** consistent (c ≈ 0.74–1.31 for middle loops vs our 0.97).
- **Knowledge storage unchanged:** consistent.

### Caveats
- All quality numbers are vendor-reported, with no paper and no matched public non-looped twin.
- The varloop 1-pass rows are out of distribution, which inflates the per-pass gains.
- "Compute-equivalent gain" is measured on loss at training step 2,000 and is not param-equivalent.
- The 140% inference-compute claim is on 512k-token agentic-trace loss, where per-pass KV dominates.
