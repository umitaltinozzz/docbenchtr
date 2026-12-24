"""Offline tests for resumable blind multi-agent annotation pilot (K11, Ö10, Ö15)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from docbenchtr.v1.questions import annotation_pilot as ap
from docbenchtr.v1.questions.annotation import AnnotationLockedError
from docbenchtr.v1.questions.annotation_pilot import (
    APPROVAL_ENV_VAR,
    AdjudicationNotAllowedError,
    AnnotationPilot,
    ApprovalRequiredError,
    BlindnessError,
    PilotConfig,
    adjudication_presentation_order,
    build_blind_package,
    build_idempotency_key,
    build_agreement_summary,
    build_pilot_report,
    classify_provider_error,
    extract_draft_entries,
    normalize_document_pages,
    render_blind_prompt,
    require_live_approval,
    select_calibration_batch,
    validate_adjudication_prompt,
    validate_blind_package,
    validate_blind_prompt,
)
from docbenchtr.v1.questions.providers import ProviderResult

ROOT = Path(__file__).resolve().parents[2]
QUESTION_RE = re.compile(r"Soru metni (\d+)\?")


def _qid(i: int) -> str:
    return f"q{i:08x}"


def make_record(i: int, field: str = "hukuk", doc: str | None = None) -> dict:
    doc_id = doc or f"doc_{field}"
    question = f"Soru metni {i}?"
    return {
        "question_id": _qid(i),
        "document_id": doc_id,
        "original_question": question,
        "question": question,
        "edit_history": [],
        "generator_model": "claude-sonnet",
        "generator_revision": "rev-claude",
        "prompt_hash": "genhash",
        "seed": 20261217,
        "guide_version": "0.2",
        "answerable": True,
        "question_type": "direct_fact",
        "difficulty": 2,
        "difficulty_reason": "GIZLI_ZORLUK_GEREKCESI",
        "evidence_groups": [{"id": "A", "alternatives": [[77]]}],
        "required_claims": [{"group_id": "A", "text": "GIZLI_IDDIA_METNI"}],
        "reference_answer": "GIZLI_REFERANS_CEVAP",
        "evidence_spans": [{
            "group_id": "A", "alternative_index": 0, "page": 77,
            "quote": "GIZLI_ALINTI_CUMLE", "visual_region": None,
        }],
        "negative_evidence_pages": [88],
        "unanswerable_reason": None,
        "annotations": {},
        "adjudication": None,
        "human_audit": None,
        "origin": "model_generated",
        "tags": ["paraphrase"],
        "split": "unassigned",
        "field": field,
        "planned_terms": ["GIZLI_PLANLI_TERIM"],
        "source_pages": [77, 88],
        "adjudication_hint": "GIZLI_HAKEM_NOTU",
    }


def make_payload(
    records: list[dict],
    *,
    flags: dict[int, list[str]] | None = None,
    pages: dict | None = None,
) -> dict:
    entries = []
    for index, record in enumerate(records):
        i = int(record["question_id"][1:], 16)
        entry = {
            "index": index,
            "schema_valid": True,
            "validation_errors": [],
            "filter_flags": {"inspection_flags": list((flags or {}).get(i, []))},
            "status": "pending_blind_annotation",
            "record": deepcopy(record),
            "human_audit": None,
        }
        entries.append(entry)
    payload = {
        "parse_ok": True,
        "draft_count": len(entries),
        "schema_valid_count": len(entries),
        "pending_count": len(entries),
        "drafts": entries,
        "human_audit": None,
    }
    if pages is not None:
        payload["pages_by_document"] = pages
    return payload


def default_pages() -> dict:
    return {
        "doc_hukuk": {
            "page_texts": {
                "1": "Başvuru süresi on beş gündür. Süre yazılı bildirimle başlar.",
                "2": "Belge sayfa iki metni: istisna koşulu ayrıca düzenlenmiştir.",
            },
            "page_paths": ["pages/doc_hukuk/page-1.png", "pages/doc_hukuk/page-2.png"],
        },
        "doc_saglik": {
            "page_texts": {"1": "Sağlık belgesi sayfa bir metni.", "2": "Sağlık belgesi sayfa iki."},
        },
        "doc_finans": {"page_texts": {"1": "Finans belgesi sayfa bir metni."}},
        "doc_egitim": {"page_texts": {"1": "Eğitim belgesi sayfa bir metni."}},
        "doc_muhendislik": {"page_texts": {"1": "Mühendislik belgesi sayfa bir metni."}},
        "doc_other": {"page_texts": {"1": "DİĞER_BELGE_GIZLI_METIN buraya sızMAMALI"}},
    }


def question_index(prompt: str) -> int:
    match = QUESTION_RE.search(prompt)
    if not match:
        raise AssertionError("fake provider could not identify question number in prompt")
    return int(match.group(1))


def blind_text(
    *,
    decision: str = "accept",
    question_type: str = "direct_fact",
    answerable: bool = True,
    groups: list | None = None,
    reject_code: str | None = None,
    rationale: str = "Bağımsız inceleme gerekçesi",
    reference_answer: str | None = "On beş gün",
) -> str:
    return json.dumps({
        "decision": decision,
        "question_type": question_type,
        "answerable": answerable,
        "difficulty": 2,
        "evidence_groups": groups if groups is not None else [{"id": "A", "alternatives": [[1]]}],
        "required_claims": [{"group_id": "A", "text": "Süre on beş gündür"}],
        "reference_answer": reference_answer,
        "evidence_spans": [{
            "group_id": "A", "alternative_index": 0, "page": 1,
            "quote": "on beş gündür", "visual_region": None,
        }],
        "reject_code": reject_code,
        "rationale": rationale,
        "search_trace": ["sözcüksel arama", "sayfa 1"],
        "locked": False,
    }, ensure_ascii=False)


class FakeProvider:
    """Fresh-call fake provider recording every prompt; supports per-item scripts."""

    def __init__(self, behavior, *, provider_name: str = "fake", model: str = "fake-model",
                 revision: str = "rev-fake"):
        self.behavior = behavior
        self.provider_name = provider_name
        self.model = model
        self.revision = revision
        self.calls: list[dict] = []

    def __call__(self, prompt: str, *, role: str, model: str) -> ProviderResult:
        qidx = question_index(prompt)
        self.calls.append({"role": role, "model": model, "prompt": prompt, "qidx": qidx})
        outcome = self.behavior(qidx, prompt, role=role) if callable(self.behavior) else self.behavior
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, ProviderResult):
            return outcome
        if isinstance(outcome, dict) and ("text" in outcome or "error" in outcome):
            return ProviderResult(
                provider=outcome.get("provider", self.provider_name),
                model=outcome.get("model", self.model),
                text=outcome.get("text", ""),
                input_tokens=outcome.get("input_tokens", 10),
                output_tokens=outcome.get("output_tokens", 5),
                cost_usd=outcome.get("cost_usd", 0.0),
                latency_seconds=outcome.get("latency_seconds"),
                raw_usage=outcome.get("raw_usage", {"model_revision": self.revision}),
                error=outcome.get("error"),
            )
        return ProviderResult(
            provider=self.provider_name,
            model=f"{self.model}-{role}",
            text=str(outcome),
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.0,
            raw_usage={"model_revision": self.revision},
        )


def ok_provider(role_text: str = "accept", **kwargs):
    def behavior(qidx, prompt, *, role):
        if role == "adjudicator":
            return json.dumps({
                "decision": "edit",
                "rationale": "Hakem gerekçesi",
                "preferred_side": "Aday 1",
                "final_question_type": "direct_fact",
                "final_answerable": True,
                "final_evidence_groups": [{"id": "A", "alternatives": [[1]]}],
                "final_required_claims": [],
                "final_reference_answer": "On beş gün",
            }, ensure_ascii=False)
        decision = "accept"
        if isinstance(role_text, dict):
            decision = role_text.get((qidx, role), role_text.get(role, "accept"))
        return blind_text(decision=decision, **kwargs)
    return behavior


# ---------------------------------------------------------------------------
# 1. Blindness
# ---------------------------------------------------------------------------

def test_blind_package_and_prompts_never_expose_builder_fields(tmp_path: Path):
    payload = make_payload([make_record(1)], pages=default_pages())
    seen: dict[str, FakeProvider] = {}
    engine = AnnotationPilot.init_from_drafts(payload, tmp_path / "pilot")
    for role in ("B", "C"):
        fake = FakeProvider(ok_provider())
        seen[role] = fake
        summary = engine.run_annotator(role, provider_fn=fake)
        assert summary["completed"] == 1
    sentinels = [
        "GIZLI_REFERANS_CEVAP", "GIZLI_IDDIA_METNI", "GIZLI_ALINTI_CUMLE",
        "GIZLI_PLANLI_TERIM", "GIZLI_ZORLUK_GEREKCESI", "GIZLI_HAKEM_NOTU",
        "DİĞER_BELGE_GIZLI_METIN", "77", "88",
    ]
    for role in ("B", "C"):
        prompt = seen[role].calls[0]["prompt"]
        for sentinel in sentinels:
            assert sentinel not in prompt
        assert "Belge sayfa metinleri" in prompt
        assert "Başvuru süresi on beş gündür" in prompt
        stage = engine.state["items"][_qid(1)]["annotations"][role]
        vis = stage["prompt_visibility"]
        assert vis["builder_suggestion_visible"] is False
        assert vis["other_annotator_visible"] is False
        assert vis["adjudication_visible"] is False
        assert vis["package_keys"] == ["document_id", "page_count", "question", "tools"]
        assert vis["page_scope_document_id"] == "doc_hukuk"
        assert vis["page_numbers"] == [1, 2]

    package = build_blind_package(
        question="Soru metni 1?", document_id="doc_hukuk", page_count=2,
        page_texts={"1": "metin", "2": "metin 2"},
    )
    assert set(package) == {"question", "document_id", "page_count", "tools"}
    assert set(package["tools"]) == {"description", "paths", "page_texts"}
    for bad_key in ("evidence_groups", "reference_answer", "question_type", "planned_terms",
                    "source_pages", "adjudication"):
        leaked = deepcopy(package)
        leaked[bad_key] = "GIZLI"
        with pytest.raises(BlindnessError):
            validate_blind_package(leaked)
    leaked_tools = deepcopy(package)
    leaked_tools["tools"]["evidence_groups"] = []
    with pytest.raises(BlindnessError):
        validate_blind_package(leaked_tools)

    prompt = render_blind_prompt(package)
    with pytest.raises(BlindnessError):
        validate_blind_prompt(prompt + "\nsource_pages: [77]", package=package)
    with pytest.raises(BlindnessError):
        validate_blind_prompt(
            prompt + "\nGIZLI_REFERANS_CEVAP", package=package,
            builder_record={"reference_answer": "GIZLI_REFERANS_CEVAP"},
        )
    # Validator accepts the clean prompt.
    validate_blind_prompt(prompt, package=package, builder_record=make_record(1))


# ---------------------------------------------------------------------------
# 2. Fresh independent sessions / no cross-context
# ---------------------------------------------------------------------------

def test_fresh_independent_sessions_and_no_shared_context(tmp_path: Path):
    payload = make_payload([make_record(1), make_record(2)], pages=default_pages())
    engine = AnnotationPilot.init_from_drafts(payload, tmp_path / "pilot")

    b_calls: list[dict] = []

    def b_behavior(qidx, prompt, *, role):
        b_calls.append({"qidx": qidx, "prompt": prompt})
        if qidx == 1 and sum(1 for c in b_calls if c["qidx"] == 1) == 1:
            return ProviderResult("codex", "fake-b", "", error="timeout")
        return ProviderResult(
            "codex", "fake-b", blind_text(rationale="B_GEREKCE_SENTINEL"),
            input_tokens=11, output_tokens=4, raw_usage={"model_revision": "rev-b"},
        )

    fake_b = FakeProvider(b_behavior)
    engine.run_annotator("B", provider_fn=fake_b)
    fake_c = FakeProvider(lambda qidx, prompt, role: ProviderResult(
        "gemini", "fake-c", blind_text(rationale="C_GEREKCE_SENTINEL"),
        input_tokens=12, output_tokens=6, raw_usage={"model_revision": "rev-c"},
    ))
    engine.run_annotator("C", provider_fn=fake_c)
    # Retry failed B item with a fresh session; previous prompt/error not in context.
    def b_retry(qidx, prompt, *, role):
        b_calls.append({"qidx": qidx, "prompt": prompt})
        return ProviderResult(
            "codex", "fake-b", blind_text(rationale="B_GEREKCE_SENTINEL"),
            input_tokens=11, output_tokens=4, raw_usage={"model_revision": "rev-b"},
        )

    engine.run_annotator("B", provider_fn=FakeProvider(b_retry))
    # C ran after B; C prompts must not contain B's output, and vice versa.
    for call in fake_c.calls:
        assert "B_GEREKCE_SENTINEL" not in call["prompt"]
        assert "fake-b" not in call["prompt"]
    for call in fake_b.calls:
        assert "C_GEREKCE_SENTINEL" not in call["prompt"]
        assert "fake-c" not in call["prompt"]
    # First and retried B prompt are identical (no prior attempt/context fed back).
    b_item1_prompts = [c["prompt"] for c in b_calls if c["qidx"] == 1]
    assert len(b_item1_prompts) == 2 and b_item1_prompts[0] == b_item1_prompts[1]

    session_ids = set()
    for qid in (_qid(1), _qid(2)):
        item = engine.state["items"][qid]
        for role in ("B", "C"):
            stage = item["annotations"][role]
            assert stage["status"] == "completed" and stage["locked"] is True
            session = stage["session"]
            assert session["fresh"] is True
            assert session["shared_context"] is False
            assert session["prior_attempts_in_context"] == 0
            assert session["session_id"] not in session_ids
            session_ids.add(session["session_id"])
        gen = item["generation_a"]
        assert gen["separate_session"] is True
        assert gen["session_isolation"]["separate_from_annotators"] is True
        assert gen["session_isolation"]["shared_context_with_annotators"] is False
        assert "fake-b" not in fake_c.calls[0]["prompt"]
    assert len(session_ids) == 4  # current locked sessions: 2 B + 2 C
    log_events = [
        json.loads(line) for line in (tmp_path / "pilot" / "raw_outputs.jsonl")
        .read_text(encoding="utf-8").splitlines()
    ]
    logged_sessions = {
        e["session_id"] for e in log_events if e.get("event") == "annotation_attempt"
    }
    assert len(logged_sessions) >= 5  # includes the failed B attempt's fresh session


# ---------------------------------------------------------------------------
# 3. Lock ordering & adjudication eligibility
# ---------------------------------------------------------------------------

def test_lock_ordering_and_adjudication_only_when_both_locked_and_eligible(tmp_path: Path):
    records = [make_record(1), make_record(2)]
    payload = make_payload(records, pages=default_pages())
    engine = AnnotationPilot.init_from_drafts(payload, tmp_path / "pilot")

    # Only B locked: compare blocked, adjudication cannot run.
    engine.run_annotator("B", provider_fn=FakeProvider(ok_provider()))
    cmp_summary = engine.compare()
    assert cmp_summary["completed"] == 0 and cmp_summary["blocked"] == 2
    for qid in (_qid(1), _qid(2)):
        item = engine.state["items"][qid]
        assert item["compare"]["status"] == "blocked"
        assert item["compare"]["agreement"] is None
        assert item["compare"]["missing_roles"] == ["C"]
        assert item["compare"]["both_locked"] is False
        with pytest.raises(AnnotationLockedError):
            ap.adjudicate_item(engine=engine, item=item, provider_fn=FakeProvider(ok_provider()))
    adj_fake = FakeProvider(ok_provider())
    adj_summary = engine.adjudicate(provider_fn=adj_fake)
    assert adj_summary["blocked_not_locked"] == 2
    assert adj_fake.calls == []

    # Now C: question 1 disagrees, question 2 agrees.
    def c_behavior(qidx, prompt, *, role):
        return blind_text(decision="edit" if qidx == 1 else "accept")

    engine.run_annotator("C", provider_fn=FakeProvider(c_behavior))
    before_b = deepcopy(engine.state["items"][_qid(1)]["annotations"]["B"]["record"])
    before_c = deepcopy(engine.state["items"][_qid(1)]["annotations"]["C"]["record"])

    # Both locked but compare not yet run -> adjudication blocked.
    adj_before_compare = FakeProvider(ok_provider())
    summary = engine.adjudicate(provider_fn=adj_before_compare)
    assert summary["blocked_compare_pending"] == 2
    assert adj_before_compare.calls == []
    for qid in (_qid(1), _qid(2)):
        with pytest.raises(AdjudicationNotAllowedError):
            ap.adjudicate_item(
                engine=engine, item=engine.state["items"][qid],
                provider_fn=FakeProvider(ok_provider()),
            )

    cmp_summary = engine.compare()
    assert cmp_summary["completed"] == 2
    assert cmp_summary["agreement"] == 1 and cmp_summary["disagreement"] == 1
    assert cmp_summary["requires_adjudication"] == 1
    item1 = engine.state["items"][_qid(1)]
    item2 = engine.state["items"][_qid(2)]
    assert item1["compare"]["disagreements"] == ["decision"]
    assert item1["compare"]["requires_adjudication"] is True
    assert item1["compare"]["adjudication_reasons"] == ["disagreement"]
    assert item2["compare"]["agreement"] is True
    assert item2["compare"]["requires_adjudication"] is False
    assert item2["adjudication"]["status"] == "not_required"
    with pytest.raises(AdjudicationNotAllowedError):
        ap.adjudicate_item(engine=engine, item=item2, provider_fn=FakeProvider(ok_provider()))

    adj_fake = FakeProvider(ok_provider())
    summary = engine.adjudicate(provider_fn=adj_fake)
    assert summary["eligible"] == 1 and summary["completed"] == 1
    assert summary["skipped_not_required"] == 1
    assert [c["qidx"] for c in adj_fake.calls] == [1]
    assert engine.state["items"][_qid(1)]["adjudication"]["status"] == "completed"
    assert engine.state["items"][_qid(1)]["annotations"]["B"]["record"] == before_b
    assert engine.state["items"][_qid(1)]["annotations"]["C"]["record"] == before_c
    assert engine.state["items"][_qid(2)]["adjudication"]["record"] is None


# ---------------------------------------------------------------------------
# 4. Provider failure recorded, not fabricated
# ---------------------------------------------------------------------------

def test_provider_failure_timeout_quota_invalid_json_recorded_not_fabricated(tmp_path: Path):
    payload = make_payload([make_record(i) for i in (1, 2, 3, 4)], pages=default_pages())
    engine = AnnotationPilot.init_from_drafts(payload, tmp_path / "pilot")

    def b_behavior(qidx, prompt, *, role):
        if qidx == 1:
            return ProviderResult("codex", "fake-b", "", error="timeout after 600s")
        if qidx == 2:
            raise RuntimeError("quota exceeded: HTTP 429 rate limit")
        if qidx == 3:
            return ProviderResult("codex", "fake-b", "bu bir JSON nesnesi değil")
        return blind_text()

    summary = engine.run_annotator("B", provider_fn=FakeProvider(b_behavior))
    assert summary["completed"] == 1
    assert summary["failed"] == 3
    assert engine.state["items"][_qid(1)]["annotations"]["B"]["error_type"] == "timeout"
    assert engine.state["items"][_qid(1)]["annotations"]["B"]["record"] is None
    assert engine.state["items"][_qid(2)]["annotations"]["B"]["error_type"] == "quota"
    assert engine.state["items"][_qid(2)]["annotations"]["B"]["record"] is None
    assert engine.state["items"][_qid(3)]["annotations"]["B"]["error_type"] == "parse_error"
    assert engine.state["items"][_qid(3)]["annotations"]["B"]["record"] is None
    assert engine.state["items"][_qid(4)]["annotations"]["B"]["status"] == "completed"
    for i in (1, 2, 3):
        item = engine.state["items"][_qid(i)]
        assert item["annotations"]["B"]["status"] == "failed"
        assert item["annotations"]["B"]["locked"] is False
        assert item["annotations"]["B"]["parsed"] is None
        assert item["status"] == "annotation_failed"

    report = engine.build_report()
    assert report["counts"]["annotation_b"]["completed"] == 1
    assert report["counts"]["annotation_b"]["failed"] == 3
    assert report["agreement"]["paired_records"] == 0
    assert report["agreement"]["decision_three_class"]["kappa"] is None
    assert report["agreement"]["denominator"]["selected_items"] == 4
    assert report["agreement"]["denominator"]["paired_completed_locked"] == 0
    assert report["human_audit"] is None
    assert classify_provider_error("timeout") == "timeout"
    assert classify_provider_error("HTTP 429 quota") == "quota"


def test_secrets_redacted_in_state_and_raw_logs(tmp_path: Path):
    payload = make_payload([make_record(1)], pages=default_pages())
    out = tmp_path / "pilot"
    engine = AnnotationPilot.init_from_drafts(payload, out)
    fake_key = "AIzaFakePilotSecret1234567890123"

    def c_behavior(qidx, prompt, *, role):
        raise RuntimeError(f"upstream echoed {fake_key}")

    engine.run_annotator("C", provider_fn=FakeProvider(c_behavior))
    state_text = (out / "pilot_state.json").read_text(encoding="utf-8")
    log_text = (out / "raw_outputs.jsonl").read_text(encoding="utf-8")
    report_text = json.dumps(engine.build_report(), ensure_ascii=False)
    for blob in (state_text, log_text, report_text):
        assert fake_key not in blob
    assert "[REDACTED]" in state_text
    assert engine.state["items"][_qid(1)]["annotations"]["C"]["record"] is None


# ---------------------------------------------------------------------------
# 5. Resume skip completed, retries missing, force cannot overwrite lock
# ---------------------------------------------------------------------------

def test_resume_skips_completed_retries_missing_and_records_metadata(tmp_path: Path):
    payload = make_payload([make_record(1), make_record(2)], pages=default_pages())
    out = tmp_path / "pilot"
    engine = AnnotationPilot.init_from_drafts(payload, out)
    calls: list[int] = []

    def first_behavior(qidx, prompt, *, role):
        calls.append(qidx)
        if qidx == 2:
            return ProviderResult("codex", "fake-b", "", error="timeout")
        return blind_text(rationale="ilk cevap")

    summary = engine.run_annotator("B", provider_fn=FakeProvider(first_behavior))
    assert sorted(calls) == [1, 2]
    assert summary["completed"] == 1 and summary["failed"] == 1
    item1_stage = engine.state["items"][_qid(1)]["annotations"]["B"]
    locked_before = deepcopy(item1_stage["record"])
    locked_at_before = item1_stage["locked_at"]
    assert locked_before["locked"] is True
    assert item1_stage["prompt_hash"] == hashlib.sha256(
        _capture_prompt(payload, 1).encode("utf-8")
    ).hexdigest()
    assert len(item1_stage["prompt_hash"]) == 64
    assert item1_stage["model"] == "fake-model-B"
    assert item1_stage["model_revision"] == "rev-fake"
    assert item1_stage["input_tokens"] == 10 and item1_stage["output_tokens"] == 5
    assert item1_stage["cost_usd"] == 0.0
    assert item1_stage["latency_seconds"] is not None
    assert item1_stage["started_at_utc"] <= item1_stage["finished_at_utc"]
    assert item1_stage["idempotency_key"] == build_idempotency_key(
        role="B", question_id=_qid(1), prompt_hash=item1_stage["prompt_hash"],
        model=engine.config.model_b, prompt_version=ap.BLIND_PROMPT_VERSION,
        guide_version="0.2",
    )

    # Resume: completed locked skipped, failed retried with same idempotency key.
    calls2: list[int] = []

    def second_behavior(qidx, prompt, *, role):
        calls2.append(qidx)
        return blind_text(rationale="ikinci cevap")

    summary2 = engine.run_annotator("B", provider_fn=FakeProvider(second_behavior))
    assert calls2 == [2]
    assert summary2["completed"] == 1 and summary2["skipped_locked"] == 1
    item1_after = engine.state["items"][_qid(1)]["annotations"]["B"]
    item2_stage = engine.state["items"][_qid(2)]["annotations"]["B"]
    assert item1_after["record"] == locked_before
    assert item1_after["locked_at"] == locked_at_before
    assert item2_stage["status"] == "completed"
    assert item2_stage["idempotency_key"] == build_idempotency_key(
        role="B", question_id=_qid(2),
        prompt_hash=item2_stage["prompt_hash"],
        model=engine.config.model_b, prompt_version=ap.BLIND_PROMPT_VERSION,
        guide_version="0.2",
    )

    # Force must still not overwrite locked records or call provider again.
    calls3: list[int] = []

    def must_not_run(qidx, prompt, *, role):
        calls3.append(qidx)
        return blind_text()

    summary3 = engine.run_annotator("B", provider_fn=FakeProvider(must_not_run), force=True)
    assert calls3 == []
    assert summary3["skipped_locked"] == 2
    assert engine.state["items"][_qid(1)]["annotations"]["B"]["record"] == locked_before

    # Reload from disk is consistent and raw outputs logged.
    reloaded = AnnotationPilot.load(out)
    assert reloaded.state["items"][_qid(1)]["annotations"]["B"]["record"] == locked_before
    raw_lines = (out / "raw_outputs.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in raw_lines]
    assert any(e["event"] == "generation_a_draft" for e in events)
    assert any(e["event"] == "annotation_attempt" and e["status"] == "failed" for e in events)
    assert any(e["event"] == "annotation_attempt" and e["status"] == "completed" for e in events)


def _capture_prompt(payload, i):
    """Reference blind prompt for metadata check (not used for provider call)."""
    pages = normalize_document_pages(default_pages())
    info = pages["doc_hukuk"]
    package = build_blind_package(
        question=f"Soru metni {i}?", document_id="doc_hukuk",
        page_count=info["page_count"], page_texts=info["page_texts"],
        page_paths=info["page_paths"],
    )
    return render_blind_prompt(package)


# ---------------------------------------------------------------------------
# 6. Quota / interruption recovery
# ---------------------------------------------------------------------------

def test_quota_failure_then_interruption_and_running_state_recovery(tmp_path: Path):
    payload = make_payload([make_record(1), make_record(2)], pages=default_pages())
    out = tmp_path / "pilot"
    engine = AnnotationPilot.init_from_drafts(payload, out)

    def quota_all(qidx, prompt, *, role):
        return ProviderResult("codex", "fake-b", "", error="429 quota exhausted")

    summary = engine.run_annotator("B", provider_fn=FakeProvider(quota_all))
    assert summary["failed"] == 2
    order_ids = engine.state["batch"]["selected_ids"]
    first_q = int(order_ids[0][1:], 16)
    second_q = int(order_ids[1][1:], 16)
    key_second = engine.state["items"][_qid(second_q)]["annotations"]["B"]["idempotency_key"]
    assert key_second is not None

    # Reload; retry: first processed item succeeds, second is interrupted mid-call.
    engine = AnnotationPilot.load(out)

    def interrupt_second(qidx, prompt, *, role):
        if qidx == second_q:
            raise KeyboardInterrupt()
        return blind_text(rationale="kurtarma cevabı")

    with pytest.raises(KeyboardInterrupt):
        engine.run_annotator("B", provider_fn=FakeProvider(interrupt_second))
    item_first = engine.state["items"][_qid(first_q)]
    item_second = engine.state["items"][_qid(second_q)]
    assert item_first["annotations"]["B"]["status"] == "completed"
    assert item_second["annotations"]["B"]["status"] == "missing"
    assert item_second["annotations"]["B"]["error_type"] == "interrupted"
    assert item_second["annotations"]["B"]["locked"] is False
    assert item_second["annotations"]["B"]["record"] is None

    # Simulate a crash that left a "running" stage persisted.
    item_second["annotations"]["B"]["status"] = "running"
    engine.save()
    engine = AnnotationPilot.load(out)
    item_second = engine.state["items"][_qid(second_q)]
    assert item_second["annotations"]["B"]["status"] == "missing"
    assert item_second["annotations"]["B"]["error"] == "interrupted_before_persistence"
    assert item_second["annotations"]["B"]["record"] is None

    calls: list[int] = []

    def succeed_second(qidx, prompt, *, role):
        calls.append(qidx)
        return blind_text(rationale="yeniden deneme")

    summary = engine.run_annotator("B", provider_fn=FakeProvider(succeed_second))
    assert calls == [second_q]
    assert summary["completed"] == 1 and summary["skipped_locked"] == 1
    item_second = engine.state["items"][_qid(second_q)]
    assert item_second["annotations"]["B"]["status"] == "completed"
    assert item_second["annotations"]["B"]["locked"] is True
    assert item_second["annotations"]["B"]["idempotency_key"] == key_second


# ---------------------------------------------------------------------------
# 7. Adjudication anonymized + preference + failure retry
# ---------------------------------------------------------------------------

def test_adjudication_anonymized_preference_and_flagged_items(tmp_path: Path):
    records = [make_record(1), make_record(2), make_record(3)]
    flags = {2: ["overlap_flag_raw"]}
    payload = make_payload(records, flags=flags, pages=default_pages())
    out = tmp_path / "pilot"
    engine = AnnotationPilot.init_from_drafts(payload, out)

    fake_b = FakeProvider(lambda qidx, prompt, *, role: ProviderResult(
        "codex", "OpenAI-B-secret-model", blind_text(decision="accept", rationale="B_GIZLI_GEREKCE"),
        input_tokens=8, output_tokens=3, raw_usage={"model_revision": "rev-openai"},
    ))
    fake_c = FakeProvider(lambda qidx, prompt, *, role: ProviderResult(
        "gemini", "Google-C-secret-model",
        blind_text(decision="edit" if qidx == 1 else "accept", rationale="C_GIZLI_GEREKCE"),
        input_tokens=9, output_tokens=4, raw_usage={"model_revision": "rev-google"},
    ))
    engine.run_annotator("B", provider_fn=fake_b)
    engine.run_annotator("C", provider_fn=fake_c)
    cmp_summary = engine.compare()
    assert cmp_summary["completed"] == 3
    assert cmp_summary["disagreement"] == 1
    assert cmp_summary["flagged"] == 1
    assert cmp_summary["requires_adjudication"] == 2
    item1 = engine.state["items"][_qid(1)]
    item2 = engine.state["items"][_qid(2)]
    item3 = engine.state["items"][_qid(3)]
    assert item1["compare"]["adjudication_reasons"] == ["disagreement"]
    assert item2["compare"]["adjudication_reasons"] == ["flagged"]
    assert item2["compare"]["agreement"] is True
    assert item3["compare"]["requires_adjudication"] is False
    assert item3["adjudication"]["status"] == "not_required"
    before_b = deepcopy(item1["annotations"]["B"]["record"])
    before_c = deepcopy(item1["annotations"]["C"]["record"])

    # Provider failure during adjudication recorded, not fabricated.
    def fail_adj(qidx, prompt, *, role):
        return ProviderResult("codex", "OpenAI-B-secret-model", "", error="timeout")

    fail_summary = engine.adjudicate(provider_fn=FakeProvider(fail_adj))
    assert fail_summary["eligible"] == 2 and fail_summary["failed"] == 2
    assert item1["adjudication"]["status"] == "failed"
    assert item1["adjudication"]["record"] is None
    assert item1["adjudication"]["locked"] is False

    adjudicator_prompts: list[str] = []

    def good_adj(qidx, prompt, *, role):
        adjudicator_prompts.append(prompt)
        preferred = "Aday 1" if qidx == 1 else "Aday 2"
        return json.dumps({
            "decision": "edit",
            "rationale": "Hakem gerekçesi",
            "preferred_side": preferred,
            "final_question_type": "direct_fact",
            "final_answerable": True,
            "final_evidence_groups": [{"id": "A", "alternatives": [[1]]}],
            "final_required_claims": [],
            "final_reference_answer": "On beş gün",
        }, ensure_ascii=False)

    adj_fake = FakeProvider(good_adj, provider_name="codex", model="OpenAI-B-secret-model")
    summary = engine.adjudicate(provider_fn=adj_fake)
    assert summary["eligible"] == 2 and summary["completed"] == 2
    assert summary["skipped_not_required"] == 1
    assert sorted(c["qidx"] for c in adj_fake.calls) == [1, 2]
    assert len(adjudicator_prompts) == 2
    for prompt, call in zip(adjudicator_prompts, adj_fake.calls):
        assert "Aday 1" in prompt and "Aday 2" in prompt
        assert question_index(prompt) == call["qidx"]
        for secret in (
            "OpenAI-B-secret-model", "Google-C-secret-model", "codex", "gemini",
            "claude", "openai", "google", "gpt-", "annotator", '"model"', "B_GIZLI_GEREKCE",
            "C_GIZLI_GEREKCE",
        ):
            if secret in ("B_GIZLI_GEREKCE", "C_GIZLI_GEREKCE"):
                continue  # rationales are shown anonymized to adjudicator
            assert secret.lower() not in prompt.lower()
        # Rationales are visible as anonymized candidate content.
        assert "B_GIZLI_GEREKCE" in prompt or "C_GIZLI_GEREKCE" in prompt

    adj1 = item1["adjudication"]
    adj2 = item2["adjudication"]
    assert adj1["status"] == "completed" and adj1["locked"] is True
    assert adj1["record"]["anonymized"] is True
    assert adj1["record"]["first_round_preserved"] is True
    assert adj1["presentation_order"] == adjudication_presentation_order(_qid(1), engine.config.seed)
    order = adj1["presentation_order"]
    expected_preferred = order[0]  # preferred_label Aday 1
    assert adj1["preferred_label"] == "Aday 1"
    assert adj1["preferred_side"] == expected_preferred
    assert adj2["preferred_label"] == "Aday 2"
    assert adj2["preferred_side"] == adjudication_presentation_order(_qid(2), engine.config.seed)[1]
    assert adj1["record"]["source_records_locked"] == [
        item1["annotations"]["B"]["locked_at"], item1["annotations"]["C"]["locked_at"]
    ]
    assert item1["annotations"]["B"]["record"] == before_b
    assert item1["annotations"]["C"]["record"] == before_c
    assert item3["adjudication"]["attempt"] == 0

    report = engine.build_report()
    assert report["human_audit"] is None
    assert report["counts"]["adjudication"]["completed"] == 2
    assert report["counts"]["adjudication"]["required"] == 2
    pref = report["adjudication"]["preference"]
    assert pref["decisive_count"] == 2
    assert pref["preferred_b"] + pref["preferred_c"] == 2
    assert pref["preference_rate_b"] + pref["preference_rate_c"] == pytest.approx(1.0)
    assert report["adjudication"]["adjudicator_family"] == "openai"
    # 18 Dec 2026 roles: generator A and adjudicator share OpenAI; B=Claude, C=agy/Gemini.
    assert report["role_policy"]["adjudicator_is_b_or_c_family"] is False
    assert report["role_policy"]["adjudicator_shares_generator_family"] is True
    # 18 Dec roles: adjudicator is in the generator's OpenAI family, not B/C;
    # shared generator/adjudicator family is recorded explicitly in the report.
    assert report["role_policy"]["adjudicator_preference_reporting_required"] is False
    assert report["adjudication"]["identities_hidden"] is True

    # Direct prompt validator rejects identity leaks.
    with pytest.raises(BlindnessError):
        validate_adjudication_prompt(
            "model: codex\n" + adjudicator_prompts[0],
            records=[before_b, before_c], config=engine.config,
        )


# ---------------------------------------------------------------------------
# 8. 50-item sampler & shortfall
# ---------------------------------------------------------------------------

def test_fifty_item_field_sampler_deterministic_full_and_shortfall():
    fields = ["hukuk", "saglik", "finans", "egitim", "muhendislik"]
    records = []
    counter = 1
    for field in fields:
        for _ in range(10):
            records.append(make_record(counter, field=field))
            counter += 1
    payload = make_payload(records)
    # Add rejected / pilot regression / unassigned entries: must be excluded.
    rejected = make_payload([make_record(900, field="hukuk")])["drafts"][0]
    rejected["status"] = "rejected_filter"
    pilot = make_payload([make_record(901, field="hukuk")])["drafts"][0]
    pilot["record"]["origin"] = "pilot_regression"
    unassigned_rec = make_record(902, field="bilinmeyen")
    entries = payload["drafts"] + [rejected, pilot, make_payload([unassigned_rec])["drafts"][0]]

    result = select_calibration_batch(entries, seed=123, field_by_document=None)
    assert result["selected_count"] == 50
    assert result["shortfall"] == 0
    assert result["selected_ids"] == [item["question_id"] for item in result["selected"]]
    assert len(set(result["selected_ids"])) == 50
    assert _qid(900) not in result["selected_ids"]
    assert _qid(901) not in result["selected_ids"]
    assert _qid(902) not in result["selected_ids"]
    assert result["unassigned_pool_count"] == 1
    assert result["unassigned_ids"] == [_qid(902)]
    assert result["field_imbalance"] == []
    for report in result["field_reports"]:
        assert report["available"] == 10
        assert report["selected"] == 10
        assert report["target"] == 10
        assert report["shortfall_vs_target"] == 0
        assert report["redistributed_in"] == 0

    # Determinism: same seed and shuffled input order produce same selection.
    import random
    shuffled = list(entries)
    random.Random(7).shuffle(shuffled)
    result2 = select_calibration_batch(shuffled, seed=123)
    assert result2["selected_ids"] == result["selected_ids"]
    result3 = select_calibration_batch(entries, seed=124)
    assert result3["selected_ids"] != result["selected_ids"]

    # Imbalanced availability: 3,15,10,15,5 -> 48 selected, shortfall 2.
    counts = {"hukuk": 3, "saglik": 15, "finans": 10, "egitim": 15, "muhendislik": 5}
    imbalanced_records = []
    counter = 1000
    for field, count in counts.items():
        for _ in range(count):
            imbalanced_records.append(make_record(counter, field=field))
            counter += 1
    short = select_calibration_batch(make_payload(imbalanced_records), seed=5)
    assert short["eligible_pool"] == 48
    assert short["selected_count"] == 48
    assert short["shortfall"] == 2
    assert len(short["selected_ids"]) == 48
    source_ids = {r["question_id"] for r in imbalanced_records}
    assert set(short["selected_ids"]) <= source_ids  # no invented items
    by_field = {r["field"]: r for r in short["field_reports"]}
    assert by_field["hukuk"]["selected"] == 3
    assert by_field["hukuk"]["shortfall_vs_target"] == 7
    assert by_field["muhendislik"]["selected"] == 5
    assert by_field["saglik"]["selected"] == 15
    assert by_field["saglik"]["redistributed_in"] == 5
    assert by_field["egitim"]["selected"] == 15
    assert by_field["egitim"]["redistributed_in"] == 5
    assert by_field["finans"]["selected"] == 10
    assert "hukuk" in short["field_imbalance"]
    assert "muhendislik" in short["field_imbalance"]
    assert short["shortfall_reasons"]
    # Very small pool: shortfall explicit, no invented items.
    tiny = select_calibration_batch(make_payload(records[:4]), seed=5)
    assert tiny["selected_count"] == 4 and tiny["shortfall"] == 46


# ---------------------------------------------------------------------------
# 9. Agreement report counts / denominators
# ---------------------------------------------------------------------------

def test_agreement_report_only_completed_pairs_and_explicit_denominators(tmp_path: Path):
    records = [make_record(i) for i in (1, 2, 3, 4)]
    payload = make_payload(records, pages=default_pages())
    out = tmp_path / "pilot"
    engine = AnnotationPilot.init_from_drafts(payload, out)

    def b_behavior(qidx, prompt, *, role):
        if qidx == 4:
            return ProviderResult("codex", "fake-b", "", error="timeout")
        if qidx == 1:
            return blind_text(decision="accept", groups=[{"id": "A", "alternatives": [[1]]}])
        if qidx == 2:
            return blind_text(decision="accept", groups=[{"id": "A", "alternatives": [[1]]}])
        return blind_text(decision="accept", groups=[{"id": "A", "alternatives": [[1]]}])

    def c_behavior(qidx, prompt, *, role):
        if qidx == 3:
            return ProviderResult("gemini", "fake-c", "", error="429 quota")
        if qidx == 1:
            return blind_text(decision="accept", groups=[{"id": "A", "alternatives": [[1]]}])
        if qidx == 2:
            return blind_text(decision="edit", groups=[{"id": "A", "alternatives": [[2]]}])
        return blind_text(decision="accept", groups=[{"id": "A", "alternatives": [[1]]}])

    engine.run_annotator("B", provider_fn=FakeProvider(b_behavior))
    engine.run_annotator("C", provider_fn=FakeProvider(c_behavior))
    cmp_summary = engine.compare()
    assert cmp_summary["completed"] == 2 and cmp_summary["blocked"] == 2

    report = engine.build_report()
    agreement = report["agreement"]
    assert report["counts"]["annotation_b"]["completed"] == 3
    assert report["counts"]["annotation_b"]["failed"] == 1
    assert report["counts"]["annotation_c"]["completed"] == 3
    assert report["counts"]["annotation_c"]["failed"] == 1
    assert report["counts"]["pairs_completed_locked"] == 2
    assert report["counts"]["pairs_incomplete"] == 2
    assert agreement["paired_records"] == 2
    assert agreement["decision_three_class"]["n"] == 2
    # B [accept, accept], C [accept, edit] -> observed .5, expected .5, kappa 0.
    assert agreement["decision_three_class"]["kappa"] == pytest.approx(0.0)
    assert agreement["decision_three_class"]["confusion"]["accept"]["accept"] == 1
    assert agreement["decision_three_class"]["confusion"]["accept"]["edit"] == 1
    # Binary both accept_or_edit -> constant class -> kappa explicitly None.
    assert agreement["decision_binary"]["kappa"] is None
    assert agreement["decision_binary"]["reason"] == "constant_class_expected_agreement_one"
    assert agreement["type_kappa_n"] == 2
    assert agreement["page_exact_match"]["n_nonempty_pairs"] == 2
    assert agreement["page_exact_match"]["matches"] == 1
    assert agreement["page_exact_match"]["rate"] == pytest.approx(0.5)
    assert agreement["page_jaccard"]["n"] == 2
    assert agreement["page_jaccard"]["mean"] == pytest.approx(0.5)
    assert agreement["evidence_structure_exact"]["n"] == 2
    assert agreement["evidence_structure_exact"]["matches"] == 1
    denom = agreement["denominator"]
    assert denom["selected_items"] == 4
    assert denom["paired_completed_locked"] == 2
    assert denom["excluded_missing_or_failed_B_only"] == 1
    assert denom["excluded_missing_or_failed_C_only"] == 1
    assert denom["excluded_both_not_completed"] == 0
    assert report["human_audit"] is None
    assert agreement["human_audit"] is None
    assert agreement["recalibration_required"] is True
    # Items 3 and 4 never counted as agreement.
    assert engine.state["items"][_qid(3)]["compare"]["status"] == "blocked"
    assert engine.state["items"][_qid(4)]["compare"]["status"] == "blocked"
    assert engine.state["items"][_qid(3)]["compare"]["agreement"] is None


# ---------------------------------------------------------------------------
# 10. Dry-run full flow, approval gating, CLI
# ---------------------------------------------------------------------------

def test_live_execution_requires_explicit_approval_flag(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(APPROVAL_ENV_VAR, raising=False)
    payload = make_payload([make_record(1)], pages=default_pages())
    engine = AnnotationPilot.init_from_drafts(payload, tmp_path / "pilot")
    with pytest.raises(ApprovalRequiredError):
        engine.run_annotator("B")
    with pytest.raises(ApprovalRequiredError):
        engine.run_annotator("C")
    with pytest.raises(ApprovalRequiredError):
        require_live_approval()
    assert engine.state["items"][_qid(1)]["annotations"]["B"]["status"] == "pending"
    assert engine.state["items"][_qid(1)]["annotations"]["C"]["status"] == "pending"
    monkeypatch.setenv(APPROVAL_ENV_VAR, "YES")
    require_live_approval()  # only the flag is checked here; no provider is called


def test_dry_run_full_flow_offline_and_reports(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(APPROVAL_ENV_VAR, raising=False)
    records = []
    # 10 items across five fields, one flagged to guarantee adjudication.
    counter = 1
    for field in ("hukuk", "saglik", "finans", "egitim", "muhendislik"):
        for _ in range(2):
            records.append(make_record(counter, field=field))
            counter += 1
    payload = make_payload(records, flags={5: ["overlap_flag_raw"]}, pages=default_pages())
    out = tmp_path / "dry"
    config = PilotConfig(dry_run=True, seed=42)
    engine = AnnotationPilot.init_from_drafts(payload, out, config=config)
    assert engine.state["batch"]["selected_count"] == 10
    assert engine.state["batch"]["shortfall"] == 40  # records shortfall, no invented items

    b_summary = engine.run_annotator("B")
    c_summary = engine.run_annotator("C")
    assert b_summary["completed"] == 10 and b_summary["dry_run"] is True
    assert c_summary["completed"] == 10 and c_summary["dry_run"] is True
    cmp_summary = engine.compare()
    assert cmp_summary["completed"] == 10
    assert cmp_summary["requires_adjudication"] >= 1
    adj_summary = engine.adjudicate()
    assert adj_summary["completed"] == cmp_summary["requires_adjudication"]
    assert adj_summary["failed"] == 0
    for item in engine.state["items"].values():
        assert item["annotations"]["B"]["locked"] is True
        assert item["annotations"]["C"]["locked"] is True
        assert item["annotations"]["B"]["record"]["locked"] is True
        assert item["status"] in ("compared_agreed", "complete")

    # Idempotent reruns skip locked records.
    locked_times = {
        qid: item["annotations"]["B"]["locked_at"] for qid, item in engine.state["items"].items()
    }
    again_b = engine.run_annotator("B")
    again_c = engine.run_annotator("C")
    again_adj = engine.adjudicate()
    assert again_b["skipped_locked"] == 10 and again_b["attempted"] == 0
    assert again_c["skipped_locked"] == 10 and again_c["attempted"] == 0
    assert again_adj["attempted"] == 0
    for qid, item in engine.state["items"].items():
        assert item["annotations"]["B"]["locked_at"] == locked_times[qid]

    paths = engine.write_reports()
    assert Path(paths["pilot_report"]).exists()
    assert Path(paths["agreement_report"]).exists()
    report = json.loads(Path(paths["pilot_report"]).read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["human_audit"] is None
    assert report["counts"]["selected"] == 10
    assert report["counts"]["annotation_b"]["completed"] == 10
    assert report["counts"]["annotation_c"]["completed"] == 10
    assert report["agreement"]["paired_records"] == 10
    assert report["agreement"]["denominator"]["selected_items"] == 10
    assert report["agreement"]["denominator"]["paired_completed_locked"] == 10
    assert report["counts"]["adjudication"]["completed"] == report["counts"]["adjudication"]["required"]
    assert report["adjudication"]["preference"]["adjudications_completed"] == report["counts"]["adjudication"]["completed"]
    assert report["role_policy"]["valid"] is True
    status = engine.status()
    assert status["human_audit"] is None
    assert status["counts"]["selected"] == 10


def test_cli_dry_run_flow_and_paths(tmp_path: Path):
    records = [make_record(i, field=("hukuk" if i <= 2 else "saglik")) for i in (1, 2, 3)]
    drafts = make_payload(records)
    drafts_path = tmp_path / "drafts.json"
    pages_path = tmp_path / "pages.json"
    drafts_path.write_text(json.dumps(drafts, ensure_ascii=False), encoding="utf-8")
    pages_path.write_text(json.dumps(default_pages(), ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "pilot_out"
    env = {k: v for k, v in os.environ.items() if k != APPROVAL_ENV_VAR}
    script = str(ROOT / "scripts" / "v1" / "annotation_pilot.py")

    def run(*args: str) -> dict:
        completed = subprocess.run(
            [sys.executable, script, *args],
            capture_output=True, text=True, encoding="utf-8", env=env, timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    init_out = run(
        "init", "--drafts", str(drafts_path), "--pages-json", str(pages_path),
        "--out-dir", str(out_dir), "--seed", "7", "--dry-run",
    )
    assert init_out["created"] is True
    assert init_out["batch"]["selected_count"] == 3
    assert init_out["batch"]["shortfall"] == 47
    assert init_out["human_audit"] is None
    assert run("run-annotator", "--role", "B", "--out-dir", str(out_dir), "--dry-run")["completed"] == 3
    assert run("run-annotator", "--role", "C", "--out-dir", str(out_dir), "--dry-run")["completed"] == 3
    cmp_out = run("compare", "--out-dir", str(out_dir))
    assert cmp_out["completed"] == 3
    adj_out = run("adjudicate", "--out-dir", str(out_dir), "--dry-run")
    assert adj_out["failed"] == 0
    status_out = run("status", "--out-dir", str(out_dir))
    assert status_out["human_audit"] is None
    assert status_out["agreement_pairs"] == 3
    assert Path(out_dir, "reports", "pilot_report.json").exists()

    # Live phase without approval flag must fail fast without calling providers.
    payload2 = make_payload([make_record(1)], pages=default_pages())
    drafts2 = tmp_path / "drafts2.json"
    drafts2.write_text(json.dumps(payload2, ensure_ascii=False), encoding="utf-8")
    out2 = tmp_path / "live_out"
    run("init", "--drafts", str(drafts2), "--out-dir", str(out2))
    denied = subprocess.run(
        [sys.executable, script, "run-annotator", "--role", "B", "--out-dir", str(out2)],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=60,
    )
    assert denied.returncode == 2
    assert "approval_required" in denied.stderr
