"""System input/output contract (K5, K6, K7, S11)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..protocol import MAX_RANKED_PAGES


class InvalidRankingError(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class RetrievalRequest:
    """The only fields any retrieval system may receive (K7)."""

    query: str
    document_id: str


def make_request_from_question(question: Mapping[str, Any]) -> RetrievalRequest:
    """Project a question record down to the allowed retrieval input."""
    return RetrievalRequest(
        query=str(question["question"]),
        document_id=str(question["document_id"]),
    )


@dataclass
class SystemResult:
    final_ranked_pages: list[int] = field(default_factory=list)
    scores: list[float] | None = None
    visited_pages: list[int] = field(default_factory=list)
    cited_pages: list[int] = field(default_factory=list)
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error_reason: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    status: str = "completed"  # completed | budget_exhausted | failed | not_run
    budget_exhausted: bool = False
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieval_trace: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_ranked_pages": list(self.final_ranked_pages),
            "scores": self.scores,
            "visited_pages": list(self.visited_pages),
            "cited_pages": list(self.cited_pages),
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "error_reason": self.error_reason,
            "trace": self.trace,
            "status": self.status,
            "budget_exhausted": self.budget_exhausted,
            "tool_calls": self.tool_calls,
            "retrieval_trace": self.retrieval_trace,
            **self.extra,
        }

    @classmethod
    def failed(cls, reason: str, **kwargs: Any) -> "SystemResult":
        return cls(
            status="failed",
            error_reason=reason,
            final_ranked_pages=[],
            **kwargs,
        )


def normalize_ranking(
    pages: Sequence[Any],
    *,
    page_count: int,
    max_pages: int = MAX_RANKED_PAGES,
) -> tuple[list[int], dict[str, Any]]:
    """Validate and deduplicate a ranking; invalid pages are hard errors.

    More than ``max_pages`` unique valid pages are truncated to the first
    ``max_pages`` in returned order (never filled with other sources).  Missing
    ranks stay missing and earn zero gain.
    """
    if page_count < 1:
        raise ValueError("page_count must be positive")
    seen: set[int] = set()
    cleaned: list[int] = []
    for raw in pages:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise InvalidRankingError("invalid_page_type")
        if raw < 1 or raw > page_count:
            raise InvalidRankingError(
                f"invalid_page:{raw} outside 1..{page_count}"
            )
        if raw not in seen:
            seen.add(raw)
            cleaned.append(raw)
    truncated = 0
    if len(cleaned) > max_pages:
        truncated = len(cleaned) - max_pages
        cleaned = cleaned[:max_pages]
    return cleaned, {
        "input_count": len(pages),
        "returned_count": len(cleaned),
        "truncated_to_max": truncated,
        "unique_count": len(cleaned),
    }


def validate_system_result(result: SystemResult, *, page_count: int) -> SystemResult:
    """Validate final output before scoring; invalid output becomes a failure."""
    if result.status == "failed":
        result.final_ranked_pages = []
        return result
    try:
        normalized, info = normalize_ranking(result.final_ranked_pages, page_count=page_count)
    except InvalidRankingError as error:
        return SystemResult.failed(
            error.reason,
            visited_pages=list(result.visited_pages),
            cited_pages=list(result.cited_pages),
            calls=result.calls,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
            trace=list(result.trace),
            tool_calls=list(result.tool_calls),
            retrieval_trace=list(result.retrieval_trace),
            budget_exhausted=result.budget_exhausted,
        )
    result.final_ranked_pages = normalized
    result.extra = {**result.extra, "ranking_validation": info}
    result.budget_exhausted = bool(
        result.budget_exhausted or result.status == "budget_exhausted"
    )
    return result
