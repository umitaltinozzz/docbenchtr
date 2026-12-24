"""Agentic retrieval system adapters (registry IDs 3, 12 and 17)."""
from __future__ import annotations

from typing import Callable, Mapping

from ..protocol import MAX_OUTPUT_PER_CALL
from ..tools.search_tools import DocumentToolContext, run_agent_with_tools
from .base import RetrievalRequest, SystemResult


class _AgentSystemBase:
    system_name = "agent"
    allowed_tools: tuple[str, ...] = ("read_page",)

    def __init__(
        self,
        pages_by_document: Mapping[str, Mapping[int, str]],
        llm: object,
        *,
        search_fn: Callable[[str, int], list[tuple[int, float]]] | None = None,
        max_output_per_call: int = MAX_OUTPUT_PER_CALL,
    ) -> None:
        self.pages_by_document = {
            str(doc): {int(page): str(text) for page, text in pages.items()}
            for doc, pages in pages_by_document.items()
        }
        self.llm = llm
        self.search_fn = search_fn
        self.max_output_per_call = max_output_per_call

    def _configured(self) -> bool:
        return self.llm is not None

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        if not self._configured():
            return SystemResult(status="not_run", error_reason="agent_llm_not_configured")
        if request.document_id not in self.pages_by_document:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        pages = self.pages_by_document[request.document_id]
        if "search" in self.allowed_tools and self.search_fn is None:
            return SystemResult(status="not_run", error_reason="agent_search_tool_not_configured")
        context = DocumentToolContext(
            document_id=request.document_id,
            pages=pages,
            search_fn=self.search_fn if "search" in self.allowed_tools else None,
            allowed_tools=self.allowed_tools,
        )
        result = run_agent_with_tools(
            request=request,
            context=context,
            llm=self.llm,
            max_output_per_call=self.max_output_per_call,
        )
        result.extra = {**result.extra, "system_name": self.system_name}
        return result


class GrepAgentSystem(_AgentSystemBase):
    """Grep + read_page only agent (system 3); search tool is not allowed."""

    system_name = "grep_agent"
    allowed_tools = ("grep", "read_page")


class PageIndexAgentSystem(_AgentSystemBase):
    """PageIndex agent using an injected tree-search function as tool (12)."""

    system_name = "pageindex_agent"
    allowed_tools = ("read_page", "search")


class HybridAgentSystem(_AgentSystemBase):
    """K1 agentic Hybrid: shared controller with Hybrid (RRF) search tool (17)."""

    system_name = "hybrid_agent"
    allowed_tools = ("grep", "read_page", "search")


__all__ = ["GrepAgentSystem", "HybridAgentSystem", "PageIndexAgentSystem"]
