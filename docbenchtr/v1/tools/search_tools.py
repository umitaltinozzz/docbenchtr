"""Bounded grep/read_page/search tools and shared agent controller (K5, K6)."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..llm.budget import (
    BudgetExceededError,
    ContextOverflowError,
    LLMResponse,
    OutputTokenLimitError,
)
from ..protocol import MAX_OUTPUT_PER_CALL, MAX_RANKED_PAGES
from ..systems.base import InvalidRankingError, RetrievalRequest, SystemResult, normalize_ranking

AGENT_SYSTEM_TEMPLATE = """Sen DocBenchTR erişim ajanısın. Yalnızca verilen araçları çağır veya final sıralama ver.
Yanıtını yalnızca geçerli JSON olarak yaz:
{"action":"call_tool","tool":"<araç>","args":{...},"partial_ranking":[istediğin kadar sayfa]}
veya
{"action":"final","ranked_pages":[1 tabanlı fiziksel sayfa numaraları, en fazla 10, benzersiz], "cited_pages":[...]}
Kurallar: sayfa numaraları 1 tabanlı fiziksel PDF sayfasıdır; eksik sıralamayı başka yöntemden doldurma; en fazla 10 benzersiz sayfa döndür.
"""


class BoundedLLM(Protocol):
    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_output: int = MAX_OUTPUT_PER_CALL,
        system_template: str = "",
    ) -> LLMResponse:
        ...


@dataclass(frozen=True)
class ToolLimits:
    result_limit: int = 20          # max matching lines returned by grep/search
    line_char_limit: int = 240      # max chars per line snippet
    total_char_limit: int = 4000    # max total chars in one tool output
    repeat_limit: int = 2           # max identical tool calls before refusal
    read_page_char_limit: int = 6000
    max_pages_returned: int = 10


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "data": self.data, "error": self.error}


@dataclass
class DocumentToolContext:
    """Per-document tools with hard output bounds and repeat limits."""

    document_id: str
    pages: Mapping[int, str]
    limits: ToolLimits = field(default_factory=ToolLimits)
    search_fn: Callable[[str, int], list[tuple[int, float]]] | None = None
    allowed_tools: tuple[str, ...] = ("grep", "read_page", "search")
    call_log: list[dict[str, Any]] = field(default_factory=list)
    _repeat_counts: dict[str, int] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def _register(self, tool: str, args: Mapping[str, Any]) -> str | None:
        key = tool + "|" + json.dumps(args, ensure_ascii=False, sort_keys=True)
        count = self._repeat_counts.get(key, 0) + 1
        self._repeat_counts[key] = count
        if count > self.limits.repeat_limit:
            return "repeat_limit_exceeded"
        return None

    def call(self, tool: str, args: Mapping[str, Any]) -> ToolResult:
        if tool not in ("grep", "read_page", "search"):
            return ToolResult(False, {}, "unknown_tool")
        if tool not in self.allowed_tools:
            return ToolResult(False, {}, "tool_not_allowed")
        repeat_error = self._register(tool, args)
        if repeat_error:
            result = ToolResult(False, {}, repeat_error)
            self.call_log.append({"tool": tool, "args": dict(args), "ok": False, "error": repeat_error})
            return result
        if tool == "grep":
            result = self._grep(str(args.get("regex", "")), args.get("regex_flags", ""))
        elif tool == "read_page":
            result = self._read_page(args.get("page"))
        else:
            result = self._search(str(args.get("query", "")), args.get("k", self.limits.max_pages_returned))
        self.call_log.append({
            "tool": tool,
            "args": dict(args),
            "ok": result.ok,
            "error": result.error,
        })
        return result

    def _grep(self, pattern: str, flags: str = "") -> ToolResult:
        if not pattern:
            return ToolResult(False, {}, "empty_regex")
        if len(pattern) > 500:
            return ToolResult(False, {}, "regex_too_long")
        re_flags = re.IGNORECASE if "i" in str(flags) else 0
        try:
            compiled = re.compile(pattern, re_flags)
        except re.error as error:
            return ToolResult(False, {}, f"invalid_regex:{error}")
        matches: list[dict[str, Any]] = []
        total_chars = 0
        truncated = False
        pages_hit: list[int] = []
        for page_number in sorted(self.pages):
            if len(matches) >= self.limits.result_limit:
                truncated = True
                break
            for line_number, line in enumerate(self.pages[page_number].splitlines(), start=1):
                if len(matches) >= self.limits.result_limit:
                    truncated = True
                    break
                if compiled.search(line):
                    snippet = line.strip()
                    if len(snippet) > self.limits.line_char_limit:
                        snippet = snippet[: self.limits.line_char_limit]
                        truncated = True
                    remaining = self.limits.total_char_limit - total_chars
                    if remaining <= 0:
                        truncated = True
                        break
                    if len(snippet) > remaining:
                        snippet = snippet[:remaining]
                        truncated = True
                    matches.append({
                        "page": page_number,
                        "line": line_number,
                        "text": snippet,
                    })
                    total_chars += len(snippet)
                    if page_number not in pages_hit:
                        pages_hit.append(page_number)
        data = {
            "matches": matches,
            "pages": pages_hit[: self.limits.max_pages_returned],
            "truncated": truncated,
            "limits": {
                "result_limit": self.limits.result_limit,
                "line_char_limit": self.limits.line_char_limit,
                "total_char_limit": self.limits.total_char_limit,
            },
        }
        return ToolResult(True, data)

    def _read_page(self, raw_page: Any) -> ToolResult:
        if isinstance(raw_page, bool) or not isinstance(raw_page, int):
            return ToolResult(False, {}, "invalid_page_number")
        if raw_page < 1 or raw_page > self.page_count:
            return ToolResult(False, {}, "invalid_page_number")
        text = self.pages[raw_page]
        truncated = False
        if len(text) > self.limits.read_page_char_limit:
            text = text[: self.limits.read_page_char_limit]
            truncated = True
        return ToolResult(True, {
            "page": raw_page,
            "text": text,
            "truncated": truncated,
            "pages": [raw_page],
        })

    def _search(self, query: str, raw_k: Any) -> ToolResult:
        if self.search_fn is None:
            return ToolResult(False, {}, "search_tool_unavailable")
        if not query.strip():
            return ToolResult(False, {}, "empty_query")
        try:
            k = max(1, min(int(raw_k), self.limits.max_pages_returned))
        except Exception:
            k = self.limits.max_pages_returned
        try:
            hits = self.search_fn(query, k)[:k]
        except Exception as error:
            return ToolResult(False, {}, f"search_error:{type(error).__name__}")
        pages = [int(page) for page, _ in hits]
        results = []
        total_chars = 0
        for page, score in hits:
            text = (self.pages.get(int(page), "") or "").strip()
            snippet = text[: self.limits.line_char_limit]
            remaining = self.limits.total_char_limit - total_chars
            if remaining <= 0:
                break
            snippet = snippet[:remaining]
            total_chars += len(snippet)
            results.append({"page": int(page), "score": float(score), "snippet": snippet})
        return ToolResult(True, {
            "results": results,
            "pages": pages,
            "truncated": len(results) < len(hits),
        })


def _extract_json(text: str) -> dict[str, Any] | None:
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("```"):
        return None
    try:
        value = json.loads(stripped)
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def run_agent_with_tools(
    *,
    request: RetrievalRequest,
    context: DocumentToolContext,
    llm: BoundedLLM,
    max_output_per_call: int = MAX_OUTPUT_PER_CALL,
    system_template: str = AGENT_SYSTEM_TEMPLATE,
) -> SystemResult:
    """One controller shared by grep, PageIndex and K1 Hybrid agents.

    * Every LLM call counts against the passed BudgetedLLMClient.
    * Invalid JSON, invalid pages and context overflow are hard failures (zero).
    * On budget exhaustion the last valid partial ranking is returned and scored,
      or an empty ranking (zero) if none exists.
    """
    start = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_template},
        {"role": "user", "content": request.query},
    ]
    visited: list[int] = []
    cited: list[int] = []
    last_valid_ranking: list[int] = []
    calls = 0
    input_tokens = 0
    output_tokens = 0
    trace: list[dict[str, Any]] = []

    def seen_pages(pages: Sequence[int]) -> None:
        for page in pages:
            if page not in visited:
                visited.append(page)

    def fail(reason: str) -> SystemResult:
        return SystemResult(
            final_ranked_pages=[],
            visited_pages=list(visited),
            cited_pages=list(cited),
            calls=calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            error_reason=reason,
            trace=trace,
            status="failed",
            budget_exhausted=False,
            tool_calls=list(context.call_log),
        )

    while True:
        try:
            response = llm.generate(
                messages, max_output=max_output_per_call, system_template=system_template
            )
        except ContextOverflowError as error:
            trace.append({"kind": "context_overflow", "violations": error.violations})
            return fail("context_overflow")
        except BudgetExceededError as error:
            trace.append({"kind": "budget_exhausted", "violations": error.violations})
            return SystemResult(
                final_ranked_pages=list(last_valid_ranking),
                visited_pages=list(visited),
                cited_pages=list(cited),
                calls=calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error_reason="budget_exhausted",
                trace=trace,
                status="budget_exhausted",
                budget_exhausted=True,
                tool_calls=list(context.call_log),
            )
        except (OutputTokenLimitError, Exception) as error:
            trace.append({"kind": "llm_error", "error": f"{type(error).__name__}: {error}"})
            return fail(f"llm_error:{type(error).__name__}")

        calls += 1
        input_tokens += int(response.input_tokens or 0)
        output_tokens += int(response.output_tokens or 0)
        messages.append({"role": "assistant", "content": response.text})
        payload = _extract_json(response.text)
        if payload is None:
            trace.append({"kind": "invalid_json", "text_preview": response.text[:200]})
            return fail("invalid_json")
        action = payload.get("action")
        if action == "call_tool":
            tool = str(payload.get("tool", ""))
            args = payload.get("args") or {}
            if not isinstance(args, dict):
                trace.append({"kind": "invalid_tool_args", "tool": tool})
                return fail("invalid_tool_args")
            if "partial_ranking" in payload:
                try:
                    partial, _ = normalize_ranking(
                        payload.get("partial_ranking") or [], page_count=context.page_count
                    )
                    last_valid_ranking = partial
                    trace.append({"kind": "partial_ranking", "pages": partial})
                except InvalidRankingError as error:
                    trace.append({"kind": "invalid_partial_ranking", "reason": error.reason})
                    # Invalid ranking output is an error, not silently ignored.
                    return fail(error.reason)
            result = context.call(tool, args)
            trace.append({"kind": "tool_call", "tool": tool, "ok": result.ok, "error": result.error})
            if result.ok:
                returned_pages = result.data.get("pages") or []
                valid_pages = []
                for page in returned_pages:
                    if isinstance(page, int) and not isinstance(page, bool) and 1 <= page <= context.page_count:
                        valid_pages.append(page)
                seen_pages(valid_pages)
            messages.append({
                "role": "tool",
                "name": tool,
                "content": json.dumps(result.to_dict(), ensure_ascii=False),
            })
            continue
        if action == "final":
            try:
                ranking, info = normalize_ranking(
                    payload.get("ranked_pages") or [], page_count=context.page_count
                )
            except InvalidRankingError as error:
                trace.append({"kind": "invalid_final_ranking", "reason": error.reason})
                return fail(error.reason)
            raw_cited = payload.get("cited_pages") or []
            cited = []
            if isinstance(raw_cited, list):
                for page in raw_cited:
                    if isinstance(page, int) and not isinstance(page, bool) and 1 <= page <= context.page_count:
                        if page not in cited:
                            cited.append(page)
            trace.append({"kind": "final", "ranking": ranking, "info": info})
            return SystemResult(
                final_ranked_pages=list(ranking),
                visited_pages=list(visited),
                cited_pages=cited,
                calls=calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error_reason=None,
                trace=trace,
                status="completed",
                budget_exhausted=False,
                tool_calls=list(context.call_log),
            )
        trace.append({"kind": "invalid_action", "action": action})
        return fail("invalid_action")
