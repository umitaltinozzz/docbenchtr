"""K4, K5, K6, K7: shared budget, agent controller, output contract and leakage."""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Sequence

import pytest

from docbenchtr.v1.llm import (
    BudgetExceededError,
    BudgetTracker,
    ContextOverflowError,
    LLMResponse,
    OutputTokenLimitError,
    PromptCache,
    PromptCacheKey,
    SimpleChatCounter,
)
from docbenchtr.v1.llm.budget import BudgetedLLMClient
from docbenchtr.v1.protocol import MAX_OUTPUT_PER_CALL, TOTAL_CONTEXT
from docbenchtr.v1.systems import (
    InvalidRankingError,
    RetrievalRequest,
    SystemResult,
    make_request_from_question,
    normalize_ranking,
    validate_system_result,
)
from docbenchtr.v1.tools import DocumentToolContext, ToolLimits, run_agent_with_tools
from docbenchtr.v1.tools.search_tools import AGENT_SYSTEM_TEMPLATE


class ScriptedLLM:
    def __init__(self, responses: Sequence[str], *, model: str = "fake-model") -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.model = model

    def generate(self, messages, *, max_output: int, system_template: str = "") -> LLMResponse:
        self.calls.append({"messages": list(messages), "max_output": max_output})
        if not self.responses:
            raise RuntimeError("No scripted response left")
        text = self.responses.pop(0)
        counter = SimpleChatCounter()
        return LLMResponse(
            text=text,
            input_tokens=None,
            output_tokens=None,
            model=self.model,
        )


def test_k4_call_limit_and_cumulative_token_limits():
    counter = SimpleChatCounter()
    llm = ScriptedLLM(["OK " * 10] * 20)
    tracker = BudgetTracker(max_calls=3, max_input_tokens=1000, max_output_tokens=8192)
    client = BudgetedLLMClient(llm, counter, tracker)
    for _ in range(3):
        response = client.generate([{"role": "user", "content": "kısa"}], max_output=100)
        assert response.input_tokens > 0
        assert response.output_tokens == 10
    with pytest.raises(BudgetExceededError) as exc:
        client.generate([{"role": "user", "content": "dördüncü"}], max_output=100)
    assert "call_limit" in exc.value.violations
    assert len(llm.calls) == 3
    assert tracker.calls == 3


def test_k4_input_limit_and_history_included():
    counter = SimpleChatCounter()
    llm = ScriptedLLM(["ok"] * 10)
    tracker = BudgetTracker(max_calls=8, max_input_tokens=30, max_output_tokens=8192)
    client = BudgetedLLMClient(llm, counter, tracker)
    long_history = [
        {"role": "system", "content": "sistem " * 10},
        {"role": "user", "content": "soru " * 6},
        {"role": "tool", "name": "grep", "content": "çıktı " * 8},
    ]
    with pytest.raises(BudgetExceededError) as exc:
        client.generate(long_history, max_output=100)
    assert "input_token_limit" in exc.value.violations
    assert llm.calls == []
    assert tracker.input_tokens == 0


def test_k4_output_cumulative_limit_and_per_call_limit():
    counter = SimpleChatCounter()
    llm = ScriptedLLM(["kelime " * 100] * 5)
    tracker = BudgetTracker(max_calls=8, max_input_tokens=60000, max_output_tokens=150)
    client = BudgetedLLMClient(llm, counter, tracker)
    client.generate([{"role": "user", "content": "a"}], max_output=100)
    with pytest.raises(BudgetExceededError) as exc:
        client.generate([{"role": "user", "content": "a"}], max_output=100)
    assert "output_token_limit" in exc.value.violations
    with pytest.raises(BudgetExceededError) as exc2:
        client.generate([{"role": "user", "content": "a"}], max_output=MAX_OUTPUT_PER_CALL + 1)
    assert "per_call_output_limit" in exc2.value.violations


def test_k4_context_overflow_is_not_silently_truncated():
    counter = SimpleChatCounter()
    llm = ScriptedLLM(["ok"])
    tracker = BudgetTracker(max_context=TOTAL_CONTEXT)
    client = BudgetedLLMClient(llm, counter, tracker)
    huge_prompt = "kelime " * 62000
    with pytest.raises(ContextOverflowError):
        client.generate([{"role": "user", "content": huge_prompt}], max_output=4096)
    assert llm.calls == []
    assert tracker.calls == 0


def test_k4_backend_returning_more_than_reserved_is_error():
    counter = SimpleChatCounter()
    llm = ScriptedLLM(["kelime " * 30])
    tracker = BudgetTracker()
    client = BudgetedLLMClient(llm, counter, tracker)
    with pytest.raises(OutputTokenLimitError):
        client.generate([{"role": "user", "content": "a"}], max_output=10)
    assert tracker.output_tokens == 30


def _agent_context(search_fn=None) -> DocumentToolContext:
    pages = {
        1: "kvkk madde 1 amaç\nikinci satır",
        2: "kişisel veri tanımı burada",
        3: "ceza hükmü " + "uzun " * 2000,
    }
    return DocumentToolContext(
        document_id="doc1",
        pages=pages,
        limits=ToolLimits(result_limit=5, line_char_limit=40, total_char_limit=120, repeat_limit=2, read_page_char_limit=100),
        search_fn=search_fn,
    )


def _budgeted(responses, tracker=None):
    counter = SimpleChatCounter()
    tracker = tracker or BudgetTracker()
    fake = ScriptedLLM(responses)
    return BudgetedLLMClient(fake, counter, tracker), tracker, fake


def test_k5_agent_short_list_not_filled_and_visited_separate():
    llm, tracker, _ = _budgeted([
        json.dumps({"action": "call_tool", "tool": "grep", "args": {"regex": "madde|veri"}}),
        json.dumps({"action": "final", "ranked_pages": [2], "cited_pages": [2]}),
    ])
    result = run_agent_with_tools(
        request=RetrievalRequest("kvkk madde", "doc1"),
        context=_agent_context(),
        llm=llm,
    )
    assert result.status == "completed"
    assert result.final_ranked_pages == [2]  # short list stays short, no filling
    assert 1 in result.visited_pages and 2 in result.visited_pages
    assert result.calls == 2
    assert tracker.calls == 2


def test_k5_max_ten_unique_valid_pages():
    cleaned, info = normalize_ranking([3, 3, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], page_count=12)
    assert cleaned == list(range(1, 11)) or len(cleaned) == 10
    assert cleaned == [3, 1, 2, 4, 5, 6, 7, 8, 9, 10]
    assert info["truncated_to_max"] == 1
    with pytest.raises(InvalidRankingError):
        normalize_ranking([0], page_count=5)
    with pytest.raises(InvalidRankingError):
        normalize_ranking([6], page_count=5)
    with pytest.raises(InvalidRankingError):
        normalize_ranking(["2"], page_count=5)


def test_k6_invalid_json_and_invalid_page_fail_zero():
    llm, _, _ = _budgeted(["bu JSON değil"])
    bad_json = run_agent_with_tools(
        request=RetrievalRequest("soru", "doc1"), context=_agent_context(), llm=llm
    )
    assert bad_json.status == "failed"
    assert bad_json.error_reason == "invalid_json"
    assert bad_json.final_ranked_pages == []

    llm2, _, _ = _budgeted([
        json.dumps({"action": "final", "ranked_pages": [99]})
    ])
    bad_page = run_agent_with_tools(
        request=RetrievalRequest("soru", "doc1"), context=_agent_context(), llm=llm2
    )
    assert bad_page.status == "failed"
    assert bad_page.error_reason.startswith("invalid_page")
    assert bad_page.final_ranked_pages == []


def test_k6_budget_exhausted_uses_last_valid_partial_or_empty():
    tracker = BudgetTracker(max_calls=1)
    llm, _, _ = _budgeted([
        json.dumps({
            "action": "call_tool", "tool": "grep", "args": {"regex": "madde"},
            "partial_ranking": [2],
        })
    ], tracker=tracker)
    result = run_agent_with_tools(
        request=RetrievalRequest("soru", "doc1"), context=_agent_context(), llm=llm
    )
    assert result.status == "budget_exhausted"
    assert result.budget_exhausted is True
    assert result.final_ranked_pages == [2]
    assert result.calls == 1

    tracker2 = BudgetTracker(max_calls=1)
    llm2, _, _ = _budgeted([
        json.dumps({"action": "call_tool", "tool": "grep", "args": {"regex": "madde"}})
    ], tracker=tracker2)
    result2 = run_agent_with_tools(
        request=RetrievalRequest("soru", "doc1"), context=_agent_context(), llm=llm2
    )
    assert result2.status == "budget_exhausted"
    assert result2.final_ranked_pages == []


def test_k6_invalid_partial_ranking_is_error():
    llm, _, _ = _budgeted([json.dumps({
        "action": "call_tool", "tool": "grep", "args": {"regex": "madde"},
        "partial_ranking": [0],
    })])
    result = run_agent_with_tools(
        request=RetrievalRequest("soru", "doc1"), context=_agent_context(), llm=llm
    )
    assert result.status == "failed"


def test_grep_tools_bounds_and_repeat_limit():
    context = _agent_context()
    result = context.call("grep", {"regex": "uzun"})
    assert result.ok is True
    assert len(result.data["matches"]) == 1
    assert result.data["truncated"] is True  # line and total char limits applied
    assert len(result.data["matches"][0]["text"]) <= 40
    assert context.call("grep", {"regex": "uzun"}).ok is True
    third = context.call("grep", {"regex": "uzun"})
    assert third.ok is False
    assert third.error == "repeat_limit_exceeded"
    assert context.call("read_page", {"page": 99}).ok is False
    assert context.call("read_page", {"page": 3}).data["truncated"] is True
    assert context.call("grep", {"regex": "["}).ok is False
    assert context.call("unknown", {}).error == "unknown_tool"


def test_k7_request_only_has_query_and_document_id():
    fields = [field.name for field in dataclasses.fields(RetrievalRequest)]
    assert fields == ["query", "document_id"]
    question = {
        "question": "Soru?",
        "document_id": "doc1",
        "question_id": "q00000001",
        "question_type": "cross_section",
        "evidence_groups": [{"id": "A", "alternatives": [[1]]}],
        "reference_answer": "gizli cevap",
        "difficulty": 3,
    }
    request1 = make_request_from_question(question)
    mutated = {**question, "evidence_groups": [{"id": "A", "alternatives": [[9]]}], "question_type": "distractor"}
    request2 = make_request_from_question(mutated)
    assert request1 == request2
    assert not hasattr(request1, "evidence_groups")


def test_k6_validate_output_turns_invalid_page_into_failed():
    result = SystemResult(final_ranked_pages=[1, 99], visited_pages=[1], cited_pages=[99])
    validated = validate_system_result(result, page_count=5)
    assert validated.status == "failed"
    assert validated.final_ranked_pages == []
    assert "invalid_page" in validated.error_reason
    good = validate_system_result(SystemResult(final_ranked_pages=[3, 1, 3], status="budget_exhausted"), page_count=5)
    assert good.final_ranked_pages == [3, 1]
    assert good.budget_exhausted is True


def test_prompt_cache_key_changes_with_config_and_repeat():
    keyer1 = PromptCacheKey(model="m", revision="r1", temperature=0.0, seed=1, repeat_id="repeat_01")
    keyer2 = PromptCacheKey(model="m", revision="r1", temperature=0.0, seed=1, repeat_id="repeat_02")
    messages = [{"role": "user", "content": "soru"}]
    assert keyer1.build(messages, "", 100) != keyer2.build(messages, "", 100)
    keyer3 = PromptCacheKey(model="m", revision="r2", temperature=0.0, seed=1, repeat_id="repeat_01")
    assert keyer1.build(messages, "", 100) != keyer3.build(messages, "", 100)
    cache = PromptCache()
    llm = ScriptedLLM(["cevap"])
    counter = SimpleChatCounter()
    client = BudgetedLLMClient(llm, counter, BudgetTracker(), cache, keyer1)
    first = client.generate(messages, max_output=100)
    second = client.generate(messages, max_output=100)
    assert first.cached is False and first.input_tokens > 0
    assert second.cached is True and second.input_tokens == 0
    assert len(llm.calls) == 1
    assert cache.stats()["hits"] == 1
