"""Blind annotation locking and adjudication workflow (K11, KILAVUZ §3-4)."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Mapping

REJECT_CODES = (
    "R1-yanlis-kaynak",
    "R2-belirsiz",
    "R3-baglamsiz",
    "R4-kopya",
    "R5-mevcut-hukuk",
    "R6-dis-bilgi",
    "R7-yinelenen",
)
DECISIONS = ("accept", "edit", "reject")


class AnnotationLockedError(RuntimeError):
    """Raised when attempting to overwrite a locked blind record."""


def new_blind_record(
    *,
    annotator: str,
    question_id: str,
    decision: str,
    question_type: str | None,
    answerable: bool,
    difficulty: int | None,
    evidence_groups: list[dict[str, Any]] | None = None,
    required_claims: list[dict[str, Any]] | None = None,
    reference_answer: str | None = None,
    evidence_spans: list[dict[str, Any]] | None = None,
    reject_code: str | None = None,
    rationale: str = "",
    search_trace: list[str] | None = None,
    model: str = "",
    prompt_version: str = "",
) -> dict[str, Any]:
    """Create an unlocked first-round annotation without extra instructions' labels."""
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision: {decision}")
    if decision == "reject" and reject_code not in REJECT_CODES:
        raise ValueError(f"reject requires a primary reject code from {REJECT_CODES}")
    return {
        "annotator": annotator,
        "question_id": question_id,
        "decision": decision,
        "question_type": question_type,
        "answerable": bool(answerable),
        "difficulty": difficulty,
        "evidence_groups": deepcopy(evidence_groups or []),
        "required_claims": deepcopy(required_claims or []),
        "reference_answer": reference_answer,
        "evidence_spans": deepcopy(evidence_spans or []),
        "reject_code": reject_code,
        "rationale": rationale,
        "search_trace": list(search_trace or []),
        "model": model,
        "prompt_version": prompt_version,
        "locked": False,
        "locked_at": None,
        "builder_suggestion_visible": False,
        "revision": 0,
    }


def lock_annotation(record: dict[str, Any], *, timestamp: str | None = None) -> dict[str, Any]:
    """Freeze an annotator's first-round record; locked records cannot be edited."""
    if record.get("locked"):
        raise AnnotationLockedError("Annotation record is already locked")
    locked = deepcopy(record)
    locked["locked"] = True
    locked["locked_at"] = timestamp or datetime.now(timezone.utc).isoformat()
    locked["revision"] = int(locked.get("revision", 0)) + 1
    return locked


def _locked(record: Mapping[str, Any] | None, label: str) -> dict[str, Any]:
    if not record:
        raise AnnotationLockedError(f"Missing annotation record for {label}")
    if not record.get("locked"):
        raise AnnotationLockedError(
            f"Annotation {label} must be locked before comparison/adjudication"
        )
    return dict(record)


def compare_blind(
    record_b: Mapping[str, Any],
    record_c: Mapping[str, Any],
    builder_proposal: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two locked blind records; disagreements are listed explicitly."""
    b = _locked(record_b, "B")
    c = _locked(record_c, "C")
    disagreements: list[str] = []
    if b.get("decision") != c.get("decision"):
        disagreements.append("decision")
    if bool(b.get("answerable")) != bool(c.get("answerable")):
        disagreements.append("answerable")
    if b.get("question_type") != c.get("question_type"):
        disagreements.append("question_type")
    if b.get("evidence_groups") != c.get("evidence_groups"):
        disagreements.append("evidence_groups")
    if b.get("required_claims") != c.get("required_claims"):
        disagreements.append("required_claims")
    if b.get("reference_answer") != c.get("reference_answer"):
        disagreements.append("reference_answer")
    result = {
        "question_id": b.get("question_id"),
        "agreement": len(disagreements) == 0,
        "disagreements": disagreements,
        "both_locked": True,
    }
    if builder_proposal is not None:
        # Builder proposal is only shown/compared after both blind records are locked.
        result["builder_matches_B"] = (
            builder_proposal.get("evidence_groups") == b.get("evidence_groups")
            and bool(builder_proposal.get("answerable")) == bool(b.get("answerable"))
        )
        result["builder_matches_C"] = (
            builder_proposal.get("evidence_groups") == c.get("evidence_groups")
            and bool(builder_proposal.get("answerable")) == bool(c.get("answerable"))
        )
    return result


def adjudicate(
    record_b: Mapping[str, Any],
    record_c: Mapping[str, Any],
    *,
    adjudicator_model: str,
    decision: str,
    rationale: str,
    final_evidence_groups: list[dict[str, Any]] | None = None,
    final_question_type: str | None = None,
    final_answerable: bool | None = None,
    presentation_order: list[str] | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    b = _locked(record_b, "B")
    c = _locked(record_c, "C")
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision: {decision}")
    order = presentation_order or ["B", "C"]
    return {
        "question_id": b.get("question_id"),
        "adjudicator_model": adjudicator_model,
        "presentation_order": list(order),
        "anonymized": True,
        "decision": decision,
        "rationale": rationale,
        "final_question_type": final_question_type or b.get("question_type"),
        "final_answerable": (
            bool(final_answerable)
            if final_answerable is not None
            else bool(b.get("answerable") and c.get("answerable"))
        ),
        "final_evidence_groups": deepcopy(
            final_evidence_groups
            if final_evidence_groups is not None
            else (b.get("evidence_groups") if b.get("evidence_groups") == c.get("evidence_groups") else [])
        ),
        "source_records_locked": [b["locked_at"], c["locked_at"]],
        "first_round_preserved": True,
        "adjudicated_at": timestamp or datetime.now(timezone.utc).isoformat(),
    }


def apply_edit(
    record: Mapping[str, Any],
    *,
    changes: Mapping[str, Any],
    reason: str,
    actor: str,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Apply an edit while preserving original/question history (S7).

    Any change to question meaning, claims, type, evidence or question text
    marks the record for blind re-verification.
    """
    updated = deepcopy(dict(record))
    history = list(updated.get("edit_history") or [])
    changed_fields = [key for key, value in changes.items() if updated.get(key) != value]
    if not changed_fields:
        return updated
    history.append({
        "changed_fields": {key: updated.get(key) for key in changed_fields},
        "new_values": {key: deepcopy(changes[key]) for key in changed_fields},
        "reason": reason,
        "actor": actor,
        "at": timestamp or datetime.now(timezone.utc).isoformat(),
    })
    for key in changed_fields:
        updated[key] = deepcopy(changes[key])
    if "question" in changed_fields and "original_question" not in updated:
        updated["original_question"] = record.get("question")
    reverify_fields = {
        "question", "evidence_groups", "required_claims", "reference_answer",
        "evidence_spans", "question_type", "answerable",
    }
    if reverify_fields & set(changed_fields):
        updated["needs_reverification"] = True
        updated["reverification_status"] = "pending_blind_check"
    updated["edit_history"] = history
    return updated
