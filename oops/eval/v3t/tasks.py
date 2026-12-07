"""v3t tasks (= suite v3 task list) and the generation-request transform."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..model import GenRequest
from ..v3.tasks import suite_v3  # noqa: F401  (same task list and configs)

SUITE_ID = "inner-v3t"
THINK_PREFIX = "<think>\n\n</think>\n\n"
THINKING_MODELS = {"Qwen3.6-35B-A3B"}   # HF dir names of post-trained models with think blocks
_LEAD = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
# Thinking models write multi-paragraph answers: where a task has a few-shot boundary stop, the bare blank-line stop
# is dropped (audit of the v3 generation tasks: only GSM8K has both, ("Q:", "\n\n", ...); long-context keeps its
# lone "\n\n" (no boundary stop, one-line answers); HE+/MBPP+/LCB/IFEval have no bare "\n\n").
BOUNDARY_STOPS = ("Q:",)
# Thinking models answer verbosely ("The special magic number for X ... is 78"): tiny long-context budgets (12-40)
# cut the answer itself, so generation budgets get a floor. End tokens: both <|im_end|> and <|endoftext|> end a
# generation (backends honour ThinkGenRequest.think_prefix).
THINK_MIN_NEW = 96
THINK_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


def thinking_stops(stop: tuple) -> tuple:
    if "\n\n" in stop and any(b in stop for b in BOUNDARY_STOPS):
        return tuple(x for x in stop if x != "\n\n")
    return tuple(stop)


def is_thinking(path) -> bool:
    return Path(str(path)).name in THINKING_MODELS


_FENCE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n")


def visible(text: str, fence: bool = False) -> str:
    """Generation text after a leading think block (unchanged when there is none). While a leading think block is
    still open the visible text is "" (so stop strings inside it never fire). fence (thinking models only): also drop
    one leading markdown code-fence line: after the empty think block the model re-opens a code block even when the
    prompt already sits inside one (HE+/MBPP+/LCB); the closing fence is a stop string of those tasks."""
    if text.lstrip().startswith("<think>"):
        m = _LEAD.match(text)
        if not m:
            return ""
        text = text[m.end():]
    if fence:
        if text.lstrip().startswith("```") and "\n" not in text.lstrip():
            return ""  # fence line still open
        text = _FENCE.sub("", text, count=1)
    return text


@dataclass(frozen=True)
class ThinkGenRequest(GenRequest):
    strip_think: bool = True
    think_prefix: bool = False


class V3TModel:
    """Wraps an eval Model (usually CachedModel(inner)): transforms generation requests, passes likelihoods."""

    def __init__(self, inner, thinking: bool):
        self.inner, self.thinking = inner, thinking
        self.name = getattr(inner, "name", "")

    def fingerprint(self):
        return self.inner.fingerprint()

    def loglikelihood(self, requests):
        return self.inner.loglikelihood(requests)

    def loglikelihood_rolling(self, requests):
        return self.inner.loglikelihood_rolling(requests)

    def generate(self, requests):
        rq = [ThinkGenRequest(r.context + (THINK_PREFIX if self.thinking else ""),
                              max(r.max_new_tokens, THINK_MIN_NEW) if self.thinking else r.max_new_tokens,
                              thinking_stops(tuple(r.stop)) if self.thinking else tuple(r.stop),
                              strip_think=True, think_prefix=self.thinking) for r in requests]
        return self.inner.generate(rq)
