# Low-bit training and trainability: evidence for Tailord (2024 to Oct 2026)

Status: research note, 2026-10-28. Companion: `trainability_rules.yaml` (machine-readable rulebook).
Scope: (A) low-bit QAT/PTQ, kernels on Ampere sm_86; (B) training-stability techniques; (C) "proven at scale" evidence.
The emphasis is on Chinese labs (DeepSeek, Moonshot/Kimi, Qwen, Tencent Hunyuan/AngelSlim, Baidu ERNIE, OpenBMB/MiniCPM, Zhipu GLM, MiniMax), with global work included.

Tags: **[primary]** = paper, tech report, or official model card read for this note. **[secondary]** = abstract-only or third-party summary, or a primary source whose specific number was not re-read. **[estimate]** = our inference or interpolation.
Abstract-only reads are marked as such. Numbers below come from the cited page, not from memory, except where a claim is tagged [secondary].

---

## 0. TL;DR for the plan (D8, P4 QAT ladder, track A)

1. **The bits-to-quality curve for 1–10B models with QAT has a knee between 2 and 3 bits.**
   - At 3–4 b, QAT is roughly lossless: 0 to −2 points on an 8-task average.
   - At 2 b, QAT costs about −1 to −4 points.
   - At 1.58 b (ternary), it costs about −3.5 to −6 points on commonsense averages, and much more on math and code.
   - PTQ at 4 b already costs −3 to −5 points on small, well-trained models.
   Sources: ParetoQ, BitNet 2B4T, HY-1.8B-2Bit, and the torchao Qwen3-8B QAT card (§A.2).
2. **QAT token budget.**
   - ParetoQ: about 10B tokens saturates 3–4 b, and about 30B saturates ≤2 b (for ≤8B models). The best split was about 10% of a fixed budget.
   - Apple, 2025: the optimal QAT fraction *grows* with total compute.
   - BitCPM4 (OpenBMB) recommends ≥40% of total tokens for ternary.
   - Tencent's HY-1.8B-2Bit used 89B tokens.
   → For the 2–3 b ladder, plan **10–30B QAT tokens per proxy-scale (≤8B) model**, and treat ternary as needing ≥100B. [estimate]
3. **Keep these tensors in high precision:** embeddings and lm_head (≥4–8 b, and FP32 for the RL logprob head), the MoE router, norms, softmax, SSM/delta-rule state and decay parameters, and FP32 accumulation in the recurrent scan. Activations of FFN down_proj (FC2) are the W4A4 bottleneck. Keys need per-channel KV quantization (§A.4).
4. **Ampere sm_86:** the INT8 mma (m16n8k32) and INT4 mma (m16n8k64) tensor-core paths exist (2× and 4× the FP16-acc-FP16 rate). For *weight-only* 2–4 b decode, the proven fast path is dequantize-in-register to FP16/INT8 plus mma (Marlin-class; ~3.9× over FP16 on an A10 at batch ≤16–32, and A10 is the same GA102 die). A 2-bit kernel gains only ~1.2–1.3× over a 4-bit one, and only on large shapes. Ternary LUT kernels are proven on CPU (bitnet.cpp, T-MAC) but **not** on Ampere GPUs (§A.5).
5. **Trainability:** every frontier lab now ships some combination of:
   - logit control: QK-norm, or QK-Clip where QK-norm is impossible (MLA + Muon);
   - aux-loss-free MoE balancing;
   - output-gated attention, which removes sinks and massive activations and therefore *also* helps low-bit;
   - extra norms (sandwich/Peri-LN, zero-centred weight-decayed norm) or constrained residual mixing (mHC);
   - Muon with weight decay and RMS matching.
   Linear-attention hybrids are proven to 2.8T total parameters (Kimi K3), but their failure modes are numerical (training–inference mismatch) and recall-related, not loss spikes (§B).

---

## A. Low-bit training, QAT, and quantization

### A.1 Source digest (one line each)

| Work | Lab | What matters for Tailord | Tag / URL |
|---|---|---|---|
| BitNet b1.58 2B4T | MSRA | Native ternary from scratch, 2B params, 4T tokens. W1.58A8 (absmean ternary, per-token absmax INT8 activations), subLN, ReLU², RoPE, no biases. Two-stage LR (cooldown at ~midway) and two-stage WD (cosine to 0.1, then 0). Average 54.19 vs Qwen2.5-1.5B 55.23. Non-embedding memory 0.4 GB; CPU TPOT 29 ms vs 65 ms. Beats Qwen2.5-1.5B GPTQ-int4 (52.15) and AWQ-int4 (51.17). | [primary] https://arxiv.org/html/2504.12285v2 |
| bitnet.cpp | MSRA | Ternary CPU kernels: TL (ternary LUT) and I2_S (int2 + scale, "lossless"). Up to 6.25× over FP and 2.32× over low-bit baselines. | [primary, abstract] https://arxiv.org/abs/2502.11880 |
| BitBLAS / Ladder | MSRA | INT2×INT8 GEMV/GEMM for BitNet. README claims 8×/2× over cuBLAS FP16 on A100. | [secondary] https://github.com/microsoft/BitBLAS |
| LUT Tensor Core | MSRA | LUT-based mpGEMM *hardware* proposal, simulator-only (Accel-Sim). **Not usable on a 3090 Ti.** | [primary, abstract] https://arxiv.org/abs/2408.06003 |
| ParetoQ | Meta | Unified 1/1.58/2/3/4-b QAT (details in §A.2). | [primary] https://arxiv.org/html/2502.02631 |
| Tequila | Tencent (+CityU HK) | Ternary QAT that fixes "deadzone trapping" by reactivating trapped weights as precomputable dynamic biases. LLaMA-3.2: >4% over the previous ternary SOTA on ARC, within ~1% of FP. 10B tokens of UltraFineWeb. ~3× CPU speedup. ICLR 2026. Code in AngelSlim. | [primary, abstract+summary] https://arxiv.org/abs/2509.23809 |
| Sherry | Tencent | 1.25-bit ternary: 3:4 sparsity packs 4 weights into 5 bits (vs 2-bit packing waste or slow 1.67-bit packing). "Arenas" annealing residual synapse fixes sparse-ternary weight trapping and collapse. LLaMA-3.2-1B matches Tequila (avg 0.519); at 3B, 0.567 vs Tequila 0.576. ACL 2026. | [primary] https://arxiv.org/html/2601.07892 ; numbers from https://arxiv.org/html/2602.21233v3 |
| AngelSlim / HY-1.8B-2Bit | Tencent Hunyuan | Details in §A.2. Billed as "first industrially viable 2-bit" model. | [primary] https://arxiv.org/html/2602.21233v3 |
| ERNIE 4.5 2-bit (CCQ) | Baidu | Convolutional-code (trellis-family, QTIP-like) vector quantization at 2.0–2.75 b; lookup-free, bit-shift decode. ERNIE-4.5-300B-A47B shrinks to 89 GB (single GPU, TP=1); DeepSeek-V3 to 184 GB. The card claims "4-bit/2-bit lossless" but **publishes no accuracy numbers**. PTQ, not QAT. | [primary, abstract] https://arxiv.org/abs/2507.07145 ; [primary] https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-2Bits-Paddle |
| ERNIE FP8-QAT | Baidu | FP8 QAT with Hadamard rotation for stable tensor-wise static FP8. SFT of 300B fits on 16 H800-class GPUs. | [secondary] https://ernie.readthedocs.io/en/develop/fp8_qat.html |
| BitCPM4 | OpenBMB / Tsinghua | Ternary QAT from a pretrained BF16 checkpoint (weights only), 350B QAT tokens. Recommends QAT ≥40% of total tokens. BitCPM4-0.5B averages 39.84 vs MiniCPM4-0.5B BF16 52.99 (−13; GSM8K 25.6 vs 52.1). BitCPM4-1B: 56.03. | [primary] https://arxiv.org/html/2506.07900 |
| Kimi K2-Thinking INT4 | Moonshot | QAT in *post-training*, INT4 weight-only on MoE experts. Benchmarks reported at INT4. "Lossless", ~2× low-latency speedup. | [primary, model card] https://huggingface.co/moonshotai/Kimi-K2-Thinking |
| Kimi K3 | Moonshot | MXFP4 weights / MXFP8 activations, QAT from the SFT stage onward. | [primary, model card] https://huggingface.co/moonshotai/Kimi-K3 |
| DeepSeek-V3 FP8 | DeepSeek | Details in §A.3. | [primary] https://arxiv.org/html/2412.19437 |
| DeepSeek-V3.1 UE8M0 | DeepSeek | Trained with the UE8M0 (power-of-two, exponent-only, MX-compatible) FP8 *scale* format, for "home-grown chips". Elements stay E4M3. | [secondary] https://www.theregister.com/2025/08/22/deepseek_v31_chinese_chip_hints/ |
| DeepSeek-V4 | DeepSeek | Ships FP4 MoE experts + FP8 rest. Card does not state whether FP4 was trained via QAT. | [primary, model card] https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro |
| Qwen QAT | Alibaba / PyTorch | No official Qwen-team QAT checkpoints found. The PyTorch/torchao Qwen3-8B QAT-INT4 card (details in §A.2) is the main Qwen data point. Qwen *does* publish AWQ/GPTQ/FP8 PTQ checkpoints [secondary]. | [primary] https://huggingface.co/pytorch/Qwen3-8B-QAT-INT4 |
| EfficientQAT | OpenGVLab / HKU | Block-AP (blockwise, all params) then E2E-QP (step sizes only). 2-bit Llama-2-70B on one A100-80G in 41 h: 69.48 vs 72.41 FP. | [primary, abstract] https://arxiv.org/abs/2407.11062 |
| QuEST | ISTA | Hadamard + MSE-optimal clipping + "trust" gradient estimator. W4A4 is compute-optimal; stable down to W1A1. GPU kernels. | [primary, abstract] https://arxiv.org/abs/2502.05003 |
| Scaling Laws for Precision | Harvard/Stanford/MIT/CMU (Kumar et al.) | Low precision reduces "effective params". PTQ damage grows with training tokens, to the point where more data hurts. 465 runs, ≤1.7B params / 26B tokens. Implies ~7–8 b compute-optimal *training* precision [secondary for that number]. | [primary, abstract] https://arxiv.org/abs/2411.04330 |
| Low-bit Quantization Favors Undertrained LLMs | Tencent AI Lab | 1500+ checkpoints. Quantization-induced degradation rises with tokens/param and falls with size. Projects poor low-bit PTQ for 100T-token models. | [primary, abstract] https://arxiv.org/abs/2411.17691 |
| Scaling Law for QAT | HKU / Shanghai AI Lab (Chen et al.) | W4A4 QAT error ∝ D^γD (log2 G)^γG N^−γN. 268 runs, 74–595M params, 10–100B tokens. **Error source is FC2 (down_proj) activation outliers.** Weight error grows faster with D. ICML 2026. | [secondary] https://arxiv.org/abs/2505.14302 |
| Compute-Optimal QAT | Apple | Optimal QAT fraction grows with total compute. Predicted from tokens per parameter-byte; 86M–2.2B. Also picks the optimal bit width under a memory budget. ICLR 2026. | [secondary] https://arxiv.org/abs/2509.22935 |
| Spectra / Spectra 1.1 | Nolano / Mila | TriLM 99M–3.9B on 300B tokens. TriLM-3.9B ≈ FloatLM-3.9B on commonsense/knowledge. Spectra-1.1 trains 1.2T tokens; ternary benefits more from data than from params. | [secondary] https://arxiv.org/abs/2407.12327 ; https://arxiv.org/abs/2506.23025 |
| Post-training ternarisation Qwen3-8B | independent | 8-task average 64.6 vs FP16 72.4 (−7.8). PPL ratio 1.36×. Packed GEMV still slower than cuBLAS FP16. | [primary, abstract] https://arxiv.org/abs/2609.09240 |

### A.2 Quality loss vs bits (1–10B), QAT vs PTQ

Accuracy = average zero-shot accuracy (pp, percentage points), mostly commonsense tasks. **Commonsense averages understate the loss on math and code** (BitCPM4 GSM8K −26 pp).

| Bits | QAT evidence | PTQ evidence | Δ vs BF16 (typical) |
|---|---|---|---|
| 4 | ParetoQ 1B: 62.5 vs 62.1; 8B: 69.0 vs 70.2. torchao Qwen3-8B QAT-int4 MMLU 71.12 vs 73.02 (PTQ int4: 69.91). Kimi K2-Thinking INT4 experts "lossless". | Qwen2.5-1.5B GPTQ-int4 −3.6, AWQ −4.6 (BitNet 2B4T Table 2). Qwen3-8B int4 MMLU −3.1. | QAT 0 to −1.2; PTQ −3 to −5 on small, well-trained models [primary] |
| 3 | ParetoQ 1B 61.3 (−0.8); 8B 68.4 (−1.8). Above 3 b, QAT stays near the pretrained distribution. | KVQuant (KV only) 3 b <0.1 PPL. No clean weight-PTQ number collected. | QAT −1 to −2 [primary] |
| 2.5 | No direct study. CCQ 2.0–2.75 b (no numbers). Mixed 2/3-b layer allocation is the practical route. | — | Interpolated −2 to −3 [estimate] |
| 2 | ParetoQ 1B 61.0 (−1.1); 600M −1.6; 8B 67.0 (−3.2, 8-task) or −3.4 (5-task). HY-1.8B-2Bit −3.97% avg (89B tokens; ≈ int4 PTQ baseline, −0.13). EfficientQAT Llama-2-70B −2.9. | 2-b PTQ of small models generally collapses without vector/trellis codes (QTIP/CCQ-class) [secondary]. | QAT −1 to −4 [primary] |
| 1.58 | ParetoQ 1B −3.6; 8B −5.6. BitNet 2B4T from scratch ≈ Qwen2.5-1.5B (−1.0) but needed 4T tokens. Tequila "within ~1%" on commonsense. BitCPM4-0.5B −13 avg. | PT-ternarisation Qwen3-8B −7.8. | −3.5 to −6 (commonsense), up to −13 on math/code [primary] |

Key trend findings:
- **Size–accuracy frontier.** ParetoQ finds that ternary, 2-b and 3-b models sit on the *same or better* size–accuracy frontier as 4-b, and that 4-b and binary are dominated. This supports D8's {2, 2.5, 3} b emphasis. [primary]
- **Representation shift below 3 bits.** Below 3 b, QAT "reconstructs" rather than "compensates": representations move far from the pretrained model. A 2-b ladder therefore cannot be extrapolated from ≥3-b data, consistent with PLAN M1/P4. [primary] https://arxiv.org/abs/2502.02631
- **Well-trained models degrade more.** PTQ damage grows with tokens/param (Kumar; Ouyang/Tencent). Heavily over-trained small models (Qwen3-class 36T tokens) are the *worst* PTQ candidates, which strengthens the case for QAT in track A. [primary, abstract]

### A.3 How many QAT tokens

| Source | Model | QAT tokens | Note |
|---|---|---|---|
| ParetoQ | 125M–8B | ~10B (3–4 b), ~30B (≤2 b) to saturate | Best split ≈ 90% FP / 10% QAT of a 100B budget (MobileLLM-125M). [primary] |
| Apple compute-optimal QAT | 86M–2.2B | fraction ↑ with compute | Refutes a fixed 10% rule at larger budgets. [secondary] |
| BitCPM4 | 0.5B, 1B | 350B | Recommends ≥40% of total tokens, i.e. 2× the LR-decay phase. [primary] |
| HY-1.8B-2Bit | 1.8B | 89B | SEQ + distillation, math/science-heavy mix. [primary] |
| Tequila | LLaMA-3.2 1B/3B | 10B | Ternary. [primary] |
| EfficientQAT | 7–70B | small (41 GPU-h for 70B) | Blockwise reconstruction; weaker than full QAT at 2 b. [primary, abstract] |
| Ternary Mamba | Mamba-2 1.3B | 102M + KD | Weak evaluation (7-task commonsense). [primary, abstract] |
| BitNet 2B4T | 2B | 4T (from scratch) | Native. [primary] |

Rule for Tailord P4 [estimate]:
- 3–4 b: ≥10B tokens.
- 2 b: ≥30B tokens.
- ternary: ≥100B tokens plus distillation.
- Re-fit the fraction using Apple's tokens-per-parameter-byte statistic once the ladder runs.
- A6000 throughput at ~1B params is ~5–8B tokens/day [estimate], so a 2-b QAT pass at 30B tokens is about a week per 1B model.

### A.4 Which tensors must stay high precision

| Tensor | Recommendation | Evidence |
|---|---|---|
| Token embedding | 4–8 b at most (8/16-b embeddings are *off* the Pareto front in ParetoQ App. A.6; 4 b or weight-bit-matched is on it). Keep BF16 for training. | [primary] ParetoQ |
| LM head | ≥8 b for inference. **FP32 for RL logprob computation**: MiniMax-M1 found that high-magnitude lm_head activations broke train/infer probability agreement and stopped reward growth in the hybrid lightning-attention model. | [primary] https://arxiv.org/abs/2506.13585 |
| MoE router / gate | BF16/FP32. DeepSeek-V3 keeps gating out of FP8; Kimi K2-Thinking quantizes only experts. | [primary] DeepSeek-V3 §3.3 |
| Norms, softmax, attention core | BF16/FP32. DeepSeek-V3 keeps embedding, output head, gating, norms and attention in BF16/FP32 under FP8. | [primary] |
| FFN down_proj input activations | Main W4A4 error source (outliers). Use Hadamard rotation (QuEST, ERNIE FP8-QAT) or keep A8. | [secondary] Chen et al. 2505.14302 |
| GDN/KDA projections incl. decay/write gates | Robust to NVFP4 W4A4 in Qwen3.8-27B (gates are the *least* sensitive: GEMM error 11% → output 2%). Fused-projection serving needs a *shared* scale per fused group (1.8–2.75× mismatches silently broke gates). | [primary, abstract+summary] https://arxiv.org/abs/2609.04098 |
| Recurrent state (GDN/KDA/Mamba) | Keep FP16/FP32. Delta-rule state error plateaus rather than compounding (Minima), but SSM recurrences accumulate error (Quamba2, Ternary Mamba). | [primary/secondary] |
| Mamba x-input, B/C | 8-b with sort-and-cluster (x) and per-state-group (B/C) scaling. W4A8 for Mamba2 8B costs 1.6%. | [primary, summary] https://arxiv.org/abs/2503.22879 |
| Mamba A_log, dt, conv | FP32 parameters (standard practice in mamba_ssm / fla). | [secondary] |
| KV cache | Keys per-channel (pre-RoPE helps), values per-token, FP16 residual window of recent tokens. KIVI 2-b: "little to no" drop on Llama-2/Mistral. KVQuant 3-b: <0.1 PPL. QServe uses KV4; Minima uses calibrated FP8 KV at no cost. | [primary/secondary] https://arxiv.org/abs/2402.02750 ; https://arxiv.org/abs/2401.18079 ; https://arxiv.org/abs/2405.04532 |
| MTP head | Same precision as the trunk's last block. Acceptance drops at 2 b (PLAN D11). No primary low-bit MTP study found. | [estimate] |

### A.5 INT kernels that are fast on Ampere (sm_86, RTX 3090 Ti)

| Path | Peak (3090 Ti, dense) | Status | Evidence |
|---|---|---|---|
| FP16 mma, FP32 acc | ~80 TFLOPS (GeForce half rate) | baseline | [secondary] GA102 whitepaper https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf |
| FP16 mma, FP16 acc | ~160 TFLOPS | ok for GEMMs with bounded K | [secondary] same |
| INT8 mma (m16n8k32, s32 acc) | ~320 TOPS | **Workhorse for prefill W≤8/A8** (SmoothQuant/QServe-style). | [secondary] same; QServe A100 1.2–2.4× over TRT-LLM [primary, summary] |
| INT4 mma (m16n8k64) | ~640 TOPS | Needs **A4** activations (W4A4 + Hadamard, QuEST-class). Ampere-only feature: Hopper/Blackwell dropped INT4 tensor cores, so ecosystem kernels are scarce. | [secondary/estimate] |
| W4 weight-only, FP16 act (Marlin) | memory-bound | ~3.9× vs FP16 on A10 (GA102) at batch ≤16–32; 2.8× end-to-end in vLLM. sm_80+ required. | [primary, summary] https://github.com/IST-DASLab/marlin |
| W2 weight-only (dequant to FP16/INT8) | memory-bound | ParetoQ 2-b kernel: 4.14× vs FP16 and 1.24× vs 4-b Machete on H100 (16k×16k); "minimal" gain at 1–8B shapes. On Ampere, BitBLAS INT2×INT8 is the main option. | [primary] ParetoQ; [secondary] BitBLAS |
| Ternary LUT (TL1/TL2, T-MAC) | CPU only | No proven Ampere GPU LUT kernel. A packed ternary Triton GEMV was 4.6× *slower* than FP16 cuBLAS (2026 report). Sherry/Tequila speedups are CPU-only. | [secondary] https://arxiv.org/abs/2609.09240 |
| Vector/trellis codes (CCQ, QTIP) | decode-bound | Bit-shift decoding is GPU-friendly, but there is no public Ampere kernel benchmark for CCQ (PaddlePaddle FastDeploy only). | [primary, abstract] |

Implication [estimate]:
- **Decode on the 3090 Ti** (~1 TB/s) is weight-bandwidth bound. 2.5–3-b weights with register dequant to FP16 + mma (Marlin-style, extended to 2/3 b) beats INT4 mma. The INT4 mma path matters only for W4A4 prefill.
- **Ternary does not buy GPU speed over 2-bit.** Pack ternary as INT2 (I2_S-style) and run the same 2-b kernel; Sherry's 1.25-b packing only helps memory.

### A.6 Low-bit sensitivity of hybrid / linear-attention mixers

- **Gated DeltaNet:** quantized to NVFP4 W4A4 across all 48 GDN layers of a 27B hybrid, it matches BF16 within seed noise, including RULER to 64K (5-task −0.52). Reasons:
  - the delta rule overwrites state along the current key, so injected noise plateaus and impulses fade within hundreds of steps;
  - softplus/sigmoid gate parameterizations compress GEMM error.
  Community 4-b builds had kept GDN at 8/16 b by default. This is a single preprint result. [primary, abstract] https://arxiv.org/abs/2609.04098
- **Mamba-1/2:** more fragile.
  - Transformer PTQ fails on Mamba because the linear recurrence accumulates error. Quamba2 needs per-state-group B/C scaling and 8-b x-inputs; W4A8 at 8B costs −1.6%. [primary, summary]
  - Ternary Mamba-2 QAT from a pretrained checkpoint hits "zero-ratio collapse" with learnable scales, and post-hoc correction fails on recurrences. [primary, abstract] https://arxiv.org/abs/2606.18114
- **KDA (Kimi):** shipped at MXFP4 weights / MXFP8 activations in Kimi K3 via QAT from SFT onward. Low-bit KDA is therefore production-proven at the 2.8T scale *with QAT*. [primary, card]
- **Tailord rule [estimate]:** for GDN/KDA, W2–3 projections + FP16 state + FP32 scan accumulation is plausible but unmeasured at ≤3 b. Put it on the P4 ladder as a first-class axis. Prefer GDN/KDA over Mamba-2 when low-bit is required.

---

## B. Trainability and stability

### B.1 Evidence from lab reports

| Report | Scale | Stability ingredients | Reported failures / spikes |
|---|---|---|---|
| DeepSeek-V3 | 671B/37B act, 14.8T | FP8 fine-grained (1×128 activation tiles, 128×128 weight blocks, FP32 promotion every 128 elements in K). Aux-loss-free bias balancing + seq-wise aux α=1e-4. MTP λ 0.3→0.1. | "no irrecoverable loss spikes", no rollbacks. FP8 vs BF16 relative loss error <0.25%. [primary] https://arxiv.org/html/2412.19437 |
| DeepSeek mHC | 3B/9B/27B | Hyper-Connections' residual mixing projected onto doubly-stochastic matrices (Sinkhorn-Knopp) to restore identity mapping. | Unconstrained HC: "severe training instability" and memory-access overhead. [primary, abstract] https://arxiv.org/abs/2512.24880 |
| DeepSeek-V4 | 1.6T/49B act, >32T | mHC + Muon + CSA/HCA hybrid compressed attention. FP4 experts. | None disclosed on the card. [primary, card] |
| Kimi K2 | 1T/32B act, 15.5T | MuonClip = Muon (WD 0.1, update RMS 0.2·√max(n,m)) + per-head QK-Clip, τ=100. For MLA it rescales only head-specific q^C, k^C (√γ) and q^R (γ); the shared k^R is untouched. | Vanilla Muon at 9B-act/53B logits >1000 → loss spikes / divergence. K2: zero loss spikes. [primary] https://arxiv.org/html/2507.20534v2 |
| Moonlight (Muon is Scalable) | 16B/3B act, 5.7T | Muon + weight decay + per-parameter update-scale matching. ~2× compute efficiency vs AdamW. | — [primary, abstract] https://arxiv.org/abs/2502.16982 |
| Kimi Linear | 48B/3B act, 5.7T (1.4T ablations) | KDA:MLA 3:1. | — [primary, card] https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct |
| Kimi K3 | 2.8T/104B act, tokens undisclosed | 69 KDA + 24 Gated MLA, Attention Residuals (AttnRes), "Stable LatentMoE", progressive context 8K→1M, NoPE [secondary]. | Not disclosed. [primary, card] https://huggingface.co/moonshotai/Kimi-K3 |
| Qwen gated attention | 1.7B dense & 15B MoE, 3.5T, 30+ variants | Head-specific sigmoid gate on SDPA output. Removes attention sinks and massive activations, tolerates larger LR, better length extrapolation. Used in Qwen3-Next / Qwen3.5. NeurIPS 2025. | Baseline: sinks + massive activations. [primary, abstract+summary] https://arxiv.org/abs/2505.06708 |
| Qwen3 / Qwen3-Next | 235B-A22B 36T; 80B-A3B | Qwen3: QK-Norm, no QKV bias [secondary]. Qwen3-Next: zero-centred RMSNorm with weight decay on norm weights, because QK-norm γ grew abnormally in Qwen3. | Abnormally large norm weights. [secondary] https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen3_next ; https://01.me/en/2025/09/qwen3-next/ |
| GLM-4.5 | 355B/32B act, 23T | Muon (NS 5 steps, momentum 0.95, RMS 0.2) except embeddings/bias/norm. QK-Norm (not in Air). Loss-free balance, sigmoid gates, seq aux 1e-4. Cosine LR (WSD under-fit). Batch 16M→64M over 500B. | None reported. [primary] https://arxiv.org/html/2508.06471 |
| MiniMax-01 / M1 | 456B/45.9B act; 7:1 lightning:softmax | DeepNorm/post-norm [secondary]. | M1 RL: train/infer prob mismatch from lm_head precision, fixed by FP32 head. Long repetitive responses cause gradient blow-ups. [primary, summary] https://arxiv.org/abs/2506.13585 |
| MiniMax-M2 | — | Returned to full attention. | Linear hybrids failed multi-hop/retrieval at scale (PLAN D5). [secondary] |
| Hunyuan-TurboS | 560B/56B act, 16T, 128 layers | Mamba2 + attention + MoE, AMF/MF blocks. | — [primary, abstract] https://arxiv.org/abs/2505.15431 |
| Nemotron-H | 8B, 56B (→47B) | Mostly Mamba-2 hybrid. FP8 recipe on par with BF16 (56B). | — [primary, abstract] https://arxiv.org/abs/2504.03624 |
| OLMo 2 | 7B 4T, 13B 5.6T, 32B 6.6T | Init N(0,0.02) (spike score 0.40→0.03). Norm *after* sublayer output + QK-norm (0.108→0.069). Z-loss (1e-4 text / 1e-5 table). No WD on embeddings. AdamW ε 1e-8. Mask/filter repeated n-grams. | OLMo-0424: spikes grow with size, grad-norm spikes precede loss spikes, slow grad-norm growth → divergence. [primary] https://arxiv.org/html/2501.00656v3 |
| Peri-LN | ≤3.2B | Norm on both input and output of each sublayer. | Pre-LN shows massive activations and variance growth. [primary, abstract] https://arxiv.org/abs/2502.02732 |
| Gemma 2 → 3 | ≤27B | Gemma 2 used attention + final-logit softcapping; Gemma 3 replaced softcap with QK-norm. Sandwich norm. | [secondary] https://arxiv.org/abs/2408.00118 ; https://arxiv.org/abs/2503.19786 |
| MiniCPM4 | 0.5B–8B, 8T | μP + ModelTunnel v2 HP search, WSD (7T stable + 1.3T anneal). | [primary] https://arxiv.org/html/2506.07900 |
| BitNet 2B4T | 2B, 4T | subLN, ReLU², two-stage LR and WD→0 for ternary. | [primary] |
| FP8 at trillion tokens (Intel) | 7B, 2T | SwiGLU weight alignment yields outliers late in training → FP8 divergence. Fix: Smooth-SwiGLU. | [secondary] https://arxiv.org/abs/2409.12517 |

### B.2 Trainability rulebook (summary; full version in YAML)

1. **Softmax attention (MHA/GQA).**
   - Require: QK-norm (RMSNorm on q, k), or QK-Clip when Muon or MLA prevents QK-norm. Add an SDPA output gate (sigmoid, head-specific).
   - Optional: logit softcap (superseded by QK-norm).
   - Failures: logit explosion (>1000 under Muon), attention sinks, massive activations. The last two also wreck low-bit activation quantization.
2. **MLA.**
   - QK-norm cannot be applied to absorbed/cached latents, so use per-head QK-Clip (τ≈100). The shared rotary key is unclipped.
   - Proven at 1T (Kimi K2) and 1.6T (DeepSeek-V4, which uses compressed variants). Gated MLA in Kimi K3.
3. **Gated DeltaNet / KDA (linear, delta rule).**
   - Require: L2-normalized q/k, short conv, gated output norm, FP32 gate/decay math and chunk accumulation, hybrid with ≥1 full-attention layer per 3–4 linear layers.
   - Failures: training–inference numeric mismatch (RL), recall/multi-hop failure at scale (MiniMax-M2), fused-scale serving bugs at low bit.
4. **Mamba-2 / SSM.**
   - Require: FP32 A_log/dt/state, hybrid with attention (TurboS, Nemotron-H).
   - Low-bit: most fragile mixer (recurrence accumulates error). Learnable-scale QAT collapses.
5. **Lightning / plain linear attention.** DeepNorm/post-norm at 456B (MiniMax-01). Same RL precision trap.
6. **Residual stream / norms.**
   - Pre-LN + extra output norm (Peri/sandwich).
   - Zero-centred, weight-decayed norm γ.
   - mHC if widening the residual (raw HC is unstable).
   - No WD on embeddings; init 0.02 or μP.
7. **FFN.** SwiGLU (watch FP8/low-bit outliers in down_proj input: use Hadamard or Smooth-SwiGLU). ReLU² for native ternary.
8. **MoE.**
   - Aux-loss-free bias balancing (update rate 1e-3, frozen late), sigmoid scores, tiny seq-level aux (1e-4).
   - Router in high precision. Batch-size ramp.
9. **Output / loss.** Z-loss 1e-4, optional final softcap, FP32 lm_head for RL, MTP λ 0.3→0.1.
10. **Optimizer.**
    - Muon (NS-5, momentum 0.95, RMS 0.2, WD 0.1) on matrices; AdamW on embeddings/norms/bias.
    - Muon *requires* logit control (QK-norm/clip). AdamW ε 1e-8.
    - Cosine or WSD (GLM prefers cosine; MiniCPM WSD).
11. **Low-bit linear (QAT).**
    - Use SEQ (≤2 b) / LSQ (3–4 b). For native ternary, use subLN and WD→0 in stage 2.
    - Use Hadamard rotation for A4.
    - Fix deadzone trapping (Tequila) and avoid learnable-scale collapse on recurrences.
    - Start QAT from a well-trained FP checkpoint, but budget ≥10–30B tokens.
12. **Data.** Filter or mask repeated n-grams (OLMo 2). Cap pathological long repetitive RL outputs (MiniMax-M1).

---

## C. "Proven at scale": component × largest public successful run

Largest *publicly documented* run where the component was used in a successful (released) model. Sizes are total / active parameters.

| Component | Largest run | Params | Tokens | Lab | Tag / URL |
|---|---|---|---|---|---|
| Ternary weights, native from scratch | BitNet b1.58 2B4T | 2B | 4T | MSRA | [primary] 2504.12285 |
| Ternary, native (open suite) | Spectra-1.1 TriLM | 3.9B (and larger per 1.1) | 1.2T | Nolano | [secondary] 2506.23025 |
| Ternary QAT from FP checkpoint | BitCPM4-1B / PT-ternary Qwen3-8B | 1B / 8B | 350B / — | OpenBMB / indep. | [primary] |
| 2-bit QAT (released product) | HY-1.8B-2Bit | 1.8B | 89B QAT | Tencent | [primary] 2602.21233 |
| 2-bit QAT (research) | ParetoQ LLaMA-3 8B; EfficientQAT Llama-2-70B (blockwise) | 8B; 70B | ~30B; small | Meta; OpenGVLab | [primary] |
| 2–2.75-bit PTQ (vector/trellis) | ERNIE-4.5-300B-A47B CCQ | 300B / 47B | PTQ | Baidu | [primary, card] |
| INT4 weight QAT (post-training stage) | Kimi K2-Thinking | 1T / 32B | post-train | Moonshot | [primary, card] |
| MXFP4 W / MXFP8 A QAT | Kimi K3 | 2.8T / 104B | undiscl. | Moonshot | [primary, card] |
| FP4 experts (released weights) | DeepSeek-V4-Pro | 1.6T / 49B | >32T | DeepSeek | [primary, card] |
| FP8 training (fine-grained) | DeepSeek-V3 | 671B / 37B | 14.8T | DeepSeek | [primary] |
| FP8 hybrid Mamba training | Nemotron-H-56B | 56B | ~20T [secondary] | NVIDIA | [primary, abstract] |
| W4A4 NVFP4 on GDN hybrid (PTQ) | Minima Qwen3.8-27B | 27B | PTQ | indep. | [primary, abstract] |
| QK-norm | GLM-4.5 / Qwen3-235B | 355B / 32B; 235B / 22B | 23T; 36T | Zhipu; Alibaba | [primary]; [secondary] |
| QK-Clip / MuonClip | Kimi K2 | 1T / 32B | 15.5T | Moonshot | [primary] |
| Muon optimizer | DeepSeek-V4-Pro (card) / Kimi K2 | 1.6T / 49B; 1T | >32T; 15.5T | DeepSeek; Moonshot | [primary, card] |
| Z-loss | OLMo 2 32B (public); PaLM 540B | 32B; 540B | 6.6T; 780B | AI2; Google | [primary]; [secondary] |
| Logit softcapping | Gemma 2 27B | 27B | 13T | Google | [secondary] |
| Sandwich / Peri-LN / output norm | Gemma 3 27B; OLMo 2 32B (post-sublayer norm) | 27B; 32B | 14T; 6.6T | Google; AI2 | [secondary]; [primary] |
| Zero-centred weight-decayed norm | Qwen3.5-397B-A17B (inherits Qwen3-Next) | 397B / 17B | undiscl. | Alibaba | [secondary] |
| mHC | DeepSeek-V4-Pro | 1.6T / 49B | >32T | DeepSeek | [primary, card] |
| Attention Residuals (AttnRes) | Kimi K3 | 2.8T / 104B | undiscl. | Moonshot | [primary, card] |
| Gated (output-gated) attention | Kimi K3 (Gated MLA); Qwen3.5-397B | 2.8T; 397B | undiscl. | Moonshot; Alibaba | [primary, card]; [secondary] |
| Aux-loss-free MoE balancing | DeepSeek-V3/V4; GLM-4.5 | 1.6T | >32T | DeepSeek | [primary] |
| μP | MiniCPM4-8B | 8B | 8T | OpenBMB | [primary] |
| Gated DeltaNet hybrid (3:1) | Qwen3.5-397B-A17B | 397B / 17B | undiscl. ("trillions") | Alibaba | [secondary] |
| KDA hybrid (≈3:1) | Kimi K3 | 2.8T / 104B | undiscl. | Moonshot | [primary, card] |
| KDA hybrid, tokens known | Kimi Linear | 48B / 3B | 5.7T | Moonshot | [primary, card] |
| Mamba2 hybrid | Hunyuan-TurboS | 560B / 56B | 16T | Tencent | [primary, abstract] |
| Lightning (linear) attention hybrid 7:1 | MiniMax-01 / M1 | 456B / 45.9B | ~11T [secondary] | MiniMax | [secondary] |
| MLA | Kimi K2 / DeepSeek-V3 | 1T; 671B | 15.5T; 14.8T | Moonshot; DeepSeek | [primary] |
| MTP (training objective) | DeepSeek-V3; GLM-4.5; Qwen3.5 | 671B; 355B | 14.8T; 23T | | [primary] |
| KV-cache 2-b (inference) | KIVI on Llama-2/Mistral | ≤13B | — | Rice/TAMU | [primary, summary] |

**Gaps that matter for Tailord** [estimate]:
- No public run combines *native* ≤3-b weights with a linear-attention hybrid above ~1–3B; Kimi K3 is FP4 *after* SFT.
- No public run trains 2–3-b QAT on MoE routers or experts at 5–20B active.
- No public Ampere GPU ternary/2-b kernel shows end-to-end wins over Marlin-class 4-b at 1–8B shapes.
These are exactly the cells the P4 QAT ladder must measure before D8 trusts them.

---

## D. Concrete recommendations for PLAN.md

1. **D8 precision search space.**
   - Weights: {2, 2.5 (mixed 2/3 per layer), 3, 4} b, group 64–128, with symmetric SEQ for 2 b and LSQ for 3–4 b.
   - Embeddings/head: 4–8 b (inference) and FP32 head for any RL.
   - Router and norms: BF16.
   - KV: K per-channel / V per-token, INT4–INT8 with an FP16 recent window (no FP8 on sm_86).
   - Recurrent state: FP16 storage, FP32 accumulate.
2. **P4 ladder axes:**
   - bits × mixer {softmax-gated, GDN, KDA, Mamba-2} × QAT tokens {10B, 30B} at 1B scale;
   - commonsense, **plus math/code and RULER** (ternary hides a −13-pp GSM8K loss behind commonsense averages);
   - fit Apple's tokens-per-parameter-byte QAT fraction law.
3. **Trainability hard constraints** (genome filter):
   - softmax attention ⇒ QK-norm or QK-Clip, plus output gate;
   - Muon ⇒ logit control;
   - linear mixer ⇒ hybrid ratio ≤ 4:1 with full or gated attention;
   - hyper-connections ⇒ mHC only;
   - native ternary ⇒ subLN + ReLU² + 2-stage LR/WD;
   - MoE ⇒ aux-free bias + high-precision router.
4. **Kernels (P1.5):** build Marlin-style W{2,3,4}A16 dequant GEMV/GEMM and W{4,8}A8 INT8-mma prefill first. Treat INT4-mma W4A4 and LUT ternary as later or optional.

