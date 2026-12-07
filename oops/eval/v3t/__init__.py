"""Suite v3t = suite v3 + thinking-model generation handling (user decision 2026-11-03).

* Models flagged `thinking` (THINKING_MODELS, e.g. the post-trained Qwen3.6-35B-A3B) get THINK_PREFIX
  ("<think>\\n\\n</think>\\n\\n": an empty think block, i.e. non-thinking mode) appended to every generation prompt.
* For all models, a leading "\\s*<think>.*?</think>\\s*" is stripped from generations before stop strings are
  checked / cut (backends honour `ThinkGenRequest.strip_think`; see `visible`).
Likelihood requests are untouched (their cache entries are shared with v3). Separate package: the v3 suite
fingerprint (oops/eval/{,v2/,v3/}*.py, non-recursive) is unchanged.
"""
