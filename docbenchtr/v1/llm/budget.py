"""Common online retrieval budget and exact token accounting (DENETIM K4, K6).

The budget applies to every online LLM retrieval step: repeated conversation
history, tool outputs, system templates, correction calls and the final
ranking call are all included.  Input + reserved output must fit the context
window; nothing is silently truncated.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from ..chunking.windows import SimpleTokenizer, TokenizerLike
from ..protocol import (
    BUDGET_MAX_CALLS,
    BUDGET_MAX_INPUT_TOKENS,
    BUDGET_MAX_OUTPUT_PER_CALL,
    BUDGET_MAX_OUTPUT_TOKENS,
    TOTAL_CONTEXT,
)


class BudgetExceededError(RuntimeError):
    def __init__(self, reason: str, violations: list[str] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.violations = violations or [reason]


class ContextOverflowError(BudgetExceededError):
    """Prompt + reserved output exceeds the model context window."""


class OutputTokenLimitError(RuntimeError):
    """Backend returned more output tokens than reserved/requested."""


class LLMCallError(RuntimeError):
    """Transport or backend failure after the call was started."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str = ""
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    cached: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class ChatCounter(Protocol):
    def count_messages(self, messages: Sequence[dict[str, Any]], system_template: str = "") -> int:
        ...

    def count_text(self, text: str) -> int:
        ...


class SimpleChatCounter:
    """Deterministic chat counter for tests and budget checks without a model.

    Counts every message role/content pair plus the system template and two
    special tokens per message, so conversation history and tool outputs are
    never omitted from the ledger.
    """

    def __init__(self, tokenizer: SimpleTokenizer | None = None) -> None:
        self.tokenizer = tokenizer or SimpleTokenizer(special_tokens=0)

    def count_text(self, text: str) -> int:
        return self.tokenizer.count(text)

    def count_messages(self, messages: Sequence[dict[str, Any]], system_template: str = "") -> int:
        total = self.tokenizer.count(system_template) if system_template else 0
        for message in messages:
            content = message.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, sort_keys=True)
            role = str(message.get("role", ""))
            total += self.tokenizer.count(f"{role}\n{content}") + 2
            for call in message.get("tool_calls", []) or []:
                total += self.tokenizer.count(json.dumps(call, ensure_ascii=False, sort_keys=True))
        return total


@dataclass
class BudgetTracker:
    max_calls: int = BUDGET_MAX_CALLS
    max_input_tokens: int = BUDGET_MAX_INPUT_TOKENS
    max_output_tokens: int = BUDGET_MAX_OUTPUT_TOKENS
    max_output_per_call: int = BUDGET_MAX_OUTPUT_PER_CALL
    max_context: int = TOTAL_CONTEXT
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reserved_output_tokens: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def check(self, prompt_tokens: int, requested_output: int) -> list[str]:
        violations: list[str] = []
        if requested_output < 0:
            violations.append("negative_output_request")
        if requested_output > self.max_output_per_call:
            violations.append("per_call_output_limit")
        if self.calls + 1 > self.max_calls:
            violations.append("call_limit")
        if self.input_tokens + prompt_tokens > self.max_input_tokens:
            violations.append("input_token_limit")
        if self.output_tokens + self.reserved_output_tokens + requested_output > self.max_output_tokens:
            violations.append("output_token_limit")
        if prompt_tokens + requested_output > self.max_context:
            violations.append("context_overflow")
        return violations

    def reserve(self, prompt_tokens: int, requested_output: int) -> None:
        violations = self.check(prompt_tokens, requested_output)
        if "context_overflow" in violations:
            raise ContextOverflowError("context_overflow", violations)
        if violations:
            raise BudgetExceededError("budget_exceeded", violations)
        self.calls += 1
        self.input_tokens += prompt_tokens
        self.reserved_output_tokens += requested_output

    def commit_output(self, reserved: int, actual: int) -> None:
        self.reserved_output_tokens -= reserved
        if actual < 0:
            raise OutputTokenLimitError("negative actual output tokens")
        if actual > reserved:
            # Account the full actual usage before raising; the caller marks the row failed.
            self.output_tokens += actual
            raise OutputTokenLimitError(
                f"Backend produced {actual} output tokens > reserved {reserved}"
            )
        self.output_tokens += actual

    def release_output(self, reserved: int) -> None:
        self.reserved_output_tokens -= reserved

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls)

    @property
    def remaining_input_tokens(self) -> int:
        return max(0, self.max_input_tokens - self.input_tokens)

    @property
    def remaining_output_tokens(self) -> int:
        return max(0, self.max_output_tokens - self.output_tokens - self.reserved_output_tokens)

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "max_calls": self.max_calls,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_output_per_call": self.max_output_per_call,
            "max_context": self.max_context,
        }


class LLMClient(Protocol):
    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_output: int,
        system_template: str = "",
    ) -> LLMResponse:
        ...


class BudgetedLLMClient:
    """Wraps any LLM client; counts every call before touching the backend."""

    def __init__(
        self,
        client: LLMClient,
        counter: ChatCounter,
        tracker: BudgetTracker | None = None,
        cache: "PromptCache | None" = None,
        cache_key_builder: "PromptCacheKey | None" = None,
    ) -> None:
        self.client = client
        self.counter = counter
        self.tracker = tracker or BudgetTracker()
        self.cache = cache
        self.cache_key_builder = cache_key_builder

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_output: int = BUDGET_MAX_OUTPUT_PER_CALL,
        system_template: str = "",
    ) -> LLMResponse:
        prompt_tokens = self.counter.count_messages(messages, system_template)
        cache_key = None
        if self.cache is not None and self.cache_key_builder is not None:
            cache_key = self.cache_key_builder.build(messages, system_template, max_output)
            cached = self.cache.get(cache_key)
            if cached is not None:
                # Cache hits do not consume online LLM budget; cost ledger still records them.
                self.tracker.history.append({
                    "call_index": None,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "cached": True,
                    "cache_key": cache_key,
                })
                return LLMResponse(
                    text=cached["text"],
                    input_tokens=0,
                    output_tokens=0,
                    model=cached.get("model", ""),
                    latency_ms=0.0,
                    finish_reason="cache_hit",
                    cached=True,
                    metadata={"first_generation_input_tokens": cached.get("input_tokens")},
                )
        self.tracker.reserve(prompt_tokens, max_output)
        call_index = self.tracker.calls
        start = time.perf_counter()
        try:
            response = self.client.generate(
                messages, max_output=max_output, system_template=system_template
            )
        except Exception:
            self.tracker.release_output(max_output)
            self.tracker.history.append({
                "call_index": call_index,
                "prompt_tokens": prompt_tokens,
                "output_tokens": 0,
                "error": True,
                "cached": False,
            })
            raise
        actual_output = response.output_tokens
        if actual_output is None:
            actual_output = self.counter.count_text(response.text)
        if response.input_tokens is None:
            response.input_tokens = prompt_tokens
        latency = (time.perf_counter() - start) * 1000.0
        try:
            self.tracker.commit_output(max_output, actual_output)
        except OutputTokenLimitError:
            self.tracker.history.append({
                "call_index": call_index,
                "prompt_tokens": prompt_tokens,
                "output_tokens": actual_output,
                "error": True,
                "cached": False,
            })
            raise
        response.input_tokens = prompt_tokens
        response.output_tokens = actual_output
        response.latency_ms = latency if not response.latency_ms else response.latency_ms
        if self.cache is not None and cache_key is not None:
            self.cache.set(
                cache_key,
                {
                    "text": response.text,
                    "model": response.model,
                    "input_tokens": prompt_tokens,
                    "output_tokens": actual_output,
                },
            )
        self.tracker.history.append({
            "call_index": call_index,
            "prompt_tokens": prompt_tokens,
            "output_tokens": actual_output,
            "cached": False,
            "cache_key": cache_key,
        })
        return response


class PromptCacheKey:
    """Versioned prompt cache key; any config change invalidates the entry."""

    def __init__(
        self,
        *,
        model: str,
        revision: str,
        system_template: str = "",
        temperature: float = 0.0,
        seed: int = 0,
        repeat_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.revision = revision
        self.system_template = system_template
        self.temperature = temperature
        self.seed = seed
        # Answer repeats must not share generated answers: include repeat_id.
        self.repeat_id = repeat_id
        self.extra = extra or {}

    def build(
        self,
        messages: Sequence[dict[str, Any]],
        system_template: str,
        max_output: int,
    ) -> str:
        payload = {
            "model": self.model,
            "revision": self.revision,
            "system_template": system_template,
            "configured_system_template": self.system_template,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_output": max_output,
            "repeat_id": self.repeat_id,
            "extra": self.extra,
            "messages": messages,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def config_fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "model": self.model,
                    "revision": self.revision,
                    "system_template": self.system_template,
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "repeat_id": self.repeat_id,
                    "extra": self.extra,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()


class PromptCache:
    """Prompt cache that records first generation cost and cache hit separately."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return entry

    def set(self, key: str, value: dict[str, Any]) -> None:
        self.entries[key] = dict(value)

    def stats(self) -> dict[str, int]:
        return {"entries": len(self.entries), "hits": self.hits, "misses": self.misses}


def call_cost_key(
    *,
    system_id: str,
    question_id: str,
    config_hash: str,
    repeat_id: str,
) -> str:
    return hashlib.sha256(
        f"{system_id}|{question_id}|{config_hash}|{repeat_id}".encode("utf-8")
    ).hexdigest()
