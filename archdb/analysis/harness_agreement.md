# Harness agreement (same model, same benchmark)

Pairs with >= 3 shared models: 37. Value = best variant per harness (max over effort settings).

| benchmark | A | B | n | mean(B-A) | sd | median abs | pearson | spearman |
|---|---|---|---|---|---|---|---|---|
| arc_c | OLL v1 (lm-eval) | paper table (lab report) | 66 | +2.7 | 9.7 | 4.0 | 0.90 | 0.92 |
| arc_c | Epoch hub | OLL v1 (lm-eval) | 39 | -4.6 | 12.3 | 6.0 | 0.84 | 0.86 |
| arc_c | Epoch hub | paper table (lab report) | 24 | -0.1 | 5.1 | 2.0 | 0.97 | 0.98 |
| arc_c | HF card (self-reported) | paper table (lab report) | 4 | +0.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| bbh | OLL v2 (lm-eval) | paper table (lab report) | 104 | +4.4 | 7.0 | 0.2 | 0.94 | 0.96 |
| bbh | Epoch hub | paper table (lab report) | 25 | +0.5 | 3.8 | 0.3 | 0.97 | 0.96 |
| bbh | Epoch hub | OLL v2 (lm-eval) | 19 | -8.1 | 6.8 | 10.6 | 0.95 | 0.97 |
| bbh | HF card (self-reported) | OLL v2 (lm-eval) | 8 | +0.1 | 1.3 | 0.4 | 0.99 | 0.98 |
| bbh | HF card (self-reported) | paper table (lab report) | 4 | +0.6 | 1.2 | 0.1 | 0.99 | 1.00 |
| gpqa_diamond | Artificial Analysis | Epoch hub | 14 | -3.1 | 3.9 | 2.1 | 0.99 | 0.97 |
| gpqa_diamond | Epoch hub | lab blog (self-reported) | 5 | +2.0 | 0.4 | 2.0 | 0.99 | 0.97 |
| gpqa_diamond | Artificial Analysis | lab blog (self-reported) | 3 | +3.0 | 4.6 | 1.9 | 0.98 | 1.00 |
| gpqa_main | HELM | OLL v2 (lm-eval) | 8 | -1.1 | 4.7 | 4.5 | 0.84 | 0.83 |
| gpqa_unspecified | HF card (self-reported) | paper table (lab report) | 4 | +0.3 | 0.2 | 0.3 | 1.00 | 1.00 |
| gsm8k | OLL v1 (lm-eval) | paper table (lab report) | 63 | +8.5 | 9.3 | 5.7 | 0.94 | 0.93 |
| gsm8k | Epoch hub | OLL v1 (lm-eval) | 31 | -11.9 | 12.6 | 8.5 | 0.83 | 0.80 |
| gsm8k | Epoch hub | paper table (lab report) | 26 | -2.1 | 6.5 | 0.0 | 0.96 | 0.95 |
| gsm8k | HF card (self-reported) | paper table (lab report) | 4 | +0.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| hellaswag | OLL v1 (lm-eval) | paper table (lab report) | 68 | -0.7 | 2.8 | 0.6 | 0.98 | 0.98 |
| hellaswag | Epoch hub | OLL v1 (lm-eval) | 35 | +2.5 | 11.8 | 2.2 | 0.63 | 0.85 |
| hellaswag | Epoch hub | paper table (lab report) | 25 | +4.0 | 6.2 | 0.7 | 0.94 | 0.96 |
| hellaswag | HF card (self-reported) | paper table (lab report) | 4 | +0.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| hle | Artificial Analysis | lab blog (self-reported) | 3 | +2.2 | 4.8 | 0.8 | 0.90 | 1.00 |
| ifeval | HELM | OLL v2 (lm-eval) | 8 | -5.3 | 15.4 | 4.7 | 0.79 | 0.79 |
| ifeval | HF card (self-reported) | OLL v2 (lm-eval) | 4 | +1.9 | 2.3 | 0.9 | 0.97 | 1.00 |
| math_l5 | OLL v2 (lm-eval) | paper table (lab report) | 92 | -0.2 | 2.3 | 0.0 | 0.97 | 1.00 |
| math_l5 | Epoch hub | OLL v2 (lm-eval) | 26 | -3.4 | 13.6 | 2.5 | 0.84 | 0.94 |
| math_l5 | Epoch hub | paper table (lab report) | 3 | -12.2 | 21.5 | 0.9 | 0.98 | 1.00 |
| mmlu | OLL v1 (lm-eval) | paper table (lab report) | 74 | +0.2 | 1.7 | 0.4 | 1.00 | 0.99 |
| mmlu | Epoch hub | OLL v1 (lm-eval) | 43 | -0.5 | 6.0 | 1.1 | 0.94 | 0.96 |
| mmlu | Epoch hub | paper table (lab report) | 34 | +0.5 | 3.2 | 0.5 | 0.98 | 0.98 |
| mmlu | HF card (self-reported) | paper table (lab report) | 4 | +0.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| mmlu_pro | OLL v2 (lm-eval) | paper table (lab report) | 94 | +0.8 | 1.7 | 0.0 | 0.99 | 1.00 |
| mmlu_pro | HELM | OLL v2 (lm-eval) | 8 | -4.4 | 5.4 | 3.4 | 0.98 | 0.90 |
| mmlu_pro | HF card (self-reported) | OLL v2 (lm-eval) | 8 | +0.2 | 0.3 | 0.1 | 1.00 | 1.00 |
| mmlu_pro | HF card (self-reported) | paper table (lab report) | 4 | +0.1 | 0.1 | 0.0 | 1.00 | 1.00 |
| mmmu_pro | Artificial Analysis | lab blog (self-reported) | 3 | +3.1 | 3.4 | 2.0 | 0.35 | 0.50 |

## Spread across sources per (model, benchmark)

| benchmark | models with >=2 sources | median range | p90 range |
|---|---|---|---|
| aa_lcr | 1 | 8.6 | 8.6 |
| arc_c | 93 | 4.6 | 21.8 |
| bbh | 129 | 0.4 | 16.6 |
| gpqa_diamond | 18 | 2.1 | 7.2 |
| gpqa_main | 8 | 4.5 | 6.9 |
| gpqa_unspecified | 5 | 0.3 | 0.4 |
| gsm8k | 87 | 5.4 | 19.6 |
| hellaswag | 93 | 1.2 | 11.2 |
| hle | 3 | 0.8 | 6.3 |
| ifbench | 1 | 2.3 | 2.3 |
| ifeval | 13 | 4.6 | 21.2 |
| math_l5 | 115 | 0.0 | 2.8 |
| mmlu | 104 | 0.5 | 4.0 |
| mmlu_pro | 108 | 0.0 | 4.4 |
| mmmu_pro | 3 | 2.0 | 5.9 |
