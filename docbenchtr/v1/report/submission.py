"""Leaderboard submission format and validation rules (S13, S18)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..protocol import MAX_RANKED_PAGES

SUBMISSION_SCHEMA_VERSION = "docbenchtr-submission-v1"
PRIVACY_CLASSES = ("open_test_submission", "independently_verified")


def validate_submission(
    payload: Mapping[str, Any],
    *,
    required_question_ids: Sequence[str] | None = None,
    allowed_document_ids: Mapping[str, set[int]] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != SUBMISSION_SCHEMA_VERSION:
        errors.append(f"schema_version must be {SUBMISSION_SCHEMA_VERSION}")
    system = payload.get("system")
    if not isinstance(system, Mapping):
        errors.append("system object is required")
    else:
        for key in ("name", "version", "mode", "config_hash", "run_id"):
            if not str(system.get(key, "")).strip():
                errors.append(f"system.{key} is required")
    rankings = payload.get("rankings")
    if not isinstance(rankings, list) or not rankings:
        errors.append("rankings must be a non-empty list")
        rankings = []
    seen_qids: set[str] = set()
    for index, item in enumerate(rankings):
        prefix = f"rankings[{index}]"
        if not isinstance(item, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        qid = str(item.get("question_id", ""))
        if not qid:
            errors.append(f"{prefix}.question_id is required")
        if qid in seen_qids:
            errors.append(f"{prefix}: duplicate question_id {qid}")
        seen_qids.add(qid)
        doc_id = str(item.get("document_id", ""))
        pages = item.get("ranked_pages")
        if not isinstance(pages, list):
            errors.append(f"{prefix}.ranked_pages must be a list")
            continue
        if len(pages) > MAX_RANKED_PAGES:
            errors.append(f"{prefix}.ranked_pages exceeds {MAX_RANKED_PAGES} pages")
        seen_pages: set[int] = set()
        for page in pages:
            if isinstance(page, bool) or not isinstance(page, int):
                errors.append(f"{prefix}: page must be integer")
                continue
            if page < 1:
                errors.append(f"{prefix}: page must be one-based positive")
            if page in seen_pages:
                errors.append(f"{prefix}: duplicate page {page}")
            seen_pages.add(page)
            if allowed_document_ids is not None and doc_id in allowed_document_ids:
                if page > allowed_document_ids[doc_id]:
                    errors.append(f"{prefix}: page {page} outside document {doc_id}")
    if required_question_ids is not None:
        required = set(required_question_ids)
        missing = sorted(required - seen_qids)
        extra = sorted(seen_qids - required)
        if missing:
            errors.append(f"missing rankings for {len(missing)} questions")
        if extra:
            errors.append(f"unknown question ids: {extra[:5]}")
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "question_count": len(rankings),
    }


def example_submission(valid: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SUBMISSION_SCHEMA_VERSION,
        "system": {
            "name": "Example Hybrid",
            "version": "1.0.0",
            "mode": "same_backbone_common_budget",
            "config_hash": "0" * 64,
            "run_id": "example_run",
        },
        "rankings": [
            {
                "question_id": "q00000001",
                "document_id": "example_doc",
                "ranked_pages": [3, 5, 1, 2, 4],
                "scores": [0.9, 0.8, 0.7, 0.6, 0.5],
                "status": "completed",
            }
        ],
        "submission_class": "open_test_submission",
    }
    if not valid:
        payload["rankings"].append({
            "question_id": "q00000001",
            "document_id": "example_doc",
            "ranked_pages": [0, 3, 3],
        })
    return payload


def submission_leaderboard_label(submission_class: str) -> dict[str, Any]:
    if submission_class not in PRIVACY_CLASSES:
        raise ValueError(f"Unknown submission_class: {submission_class}")
    return {
        "class": submission_class,
        "verified_independently": submission_class == "independently_verified",
        "label_tr": (
            "Bağımsız doğrulanmış koşu"
            if submission_class == "independently_verified"
            else "Açık test başvurusu (bağımsız doğrulanmadı)"
        ),
        "test_labels_public": True,
        "note": "Open test submissions are shown separately from independently verified runs (S18).",
    }
