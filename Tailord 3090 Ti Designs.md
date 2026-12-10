Tailord family · RTX 3090 Ti · simulated

# Tailord 3090 Ti designs

Hardware-tailored models for one RTX 3090 Ti (24 GB) plus 128 GB host RAM, decoding at 128k context on a persistent megakernel. All derive from the Qwen3.5/3.6-35B-A3B layer family.

|  |  | Capacity | Speed, tok/s at 128k | Memory | Heal from parent |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | Architecture | Knowledge | Bench-eq. | 1 agent | + n-gram | 8 agents | VRAM | Host RAM | Tokens | 8× (4×A100) | Evidence |
| Tailord-3090Ti-Litebuild first: validates the pipeline | Parent layout kept: MoE 256/top-8, int 3-bit, DeltaNet 4:1 (dk 128, bf16 state), 7 global attention (8q/1kv), pre-gated, MTP-3 | 11.1B | 11.1B | 1,153 | 1,622 | 1,054 | 11.5 GB | 0 | \~50B | \~2 days | solid |
| Tailord-3090Timain model · 1 agent | MoE 512/top-8, LUT 3-bit, DeltaNet 4:1 (dk 128, bf16 state), Engram 25B, pre-gated, MTP-3 | 23.5B | 23.5B | 1,190 | 1,643 | 1,005 | 20.8 GB | 25 GB | \~180B | \~8 days | paper-anchored |
| Tailord-3090Ti-XLmore knowledge, slower | MoE 512/top-10, LUT 3-bit, DeltaNet 3:1 (dk 256, bf16 state), Engram 50B, MTP-3 | 28.1B | 28.1B | 1,101 | 1,431 | 964 | 21.2 GB | 50 GB | \~250B | \~11 days | Engram past tested size |
| Tailord-3090Ti-Poolmain model · 8-agent pool | Width 2560, MoE 256/top-4, LUT 3-bit, DeltaNet 5:1 (dk 192), Engram 50B, adaptive MTP | 26.4B | 26.4B | 828 | 1,529 | 1,196 | 20.3 GB | 50 GB | \~300B | \~15 days | paper-anchored |
| Tailord-3090Ti-Deepexperimental | MoE 512/top-16, LUT 3-bit, DeltaNet 2:1 (dk 256), 2× loops on half the model, 30M core × 8, Engram 50B | 32.3B | 72.1B | 437 | 551 | 459 | 21.6 GB | 50 GB | \~400B | \~38 days | speculative |
| Qwen3-30B-A3Breference, int4 | MoE 128/top-8, full attention in every layer | 14.1B | 14.1B | — | — | — | 27 GB | 0 | — | — | no fit at 128k |

Qwen3-30B-A3B for scale: llama.cpp measures 153 tok/s at 4k and 58 at 64k on an RTX 3090; its KV cache does not fit 128k in 24 GB. H100 training cost: \~$1k (Lite), \~$4k (Tailord-3090Ti), \~$6k (XL), \~$8k (Pool), \~$20k (Deep). All models also get parallel blocks, negative-eigenvalue DeltaNet and n-gram drafting at no cost.

## Build order

1. **Tailord-3090Ti-Lite.** Cheapest end-to-end test of heal, 3-bit QAT and the megakernel, and the first real 3090 Ti speed check against the simulator.
2. **Tailord-3090Ti.** Adds the paper-backed gains (bigger DeltaNet state, LUT weights, Engram within its tested size): twice Lite's knowledge at the same speed.
3. **XL or Pool**, by how you run it. XL for one agent with more knowledge; Pool if eight agents share the card.
4. **Deep** only after a proxy run shows loop and core gains.

## How to read the columns

Knowledge

Size of a standard dense transformer this model should match on loss and stored facts.

Bench-eq.

Knowledge × the reasoning gain of loops and core. Equals knowledge when there are none.

1 agent

Batch-1 decode, exact per-SM simulation, calibrated on llama.cpp 3090/3090 Ti runs.

\+ n-gram

With suffix-match drafting (k = 8) on coding-agent output.

8 agents

Total tok/s with 8 agents pausing on tools, including prefill of tool output.

8× (4×A100)

Wall time on eight 4×A100-40GB instances, experts mostly frozen.

## Still to measure

- 3090 Ti primitives: streaming efficiency, per-SM read rate, sync cost (all assumed today).
- Engram value above \~19B table parameters, which decides XL and Pool against the main model.
- Prefill ratio and n-gram match rate on real agent traces.
- Whether 6–7 global attention layers hold retrieval at 128k.