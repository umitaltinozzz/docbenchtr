"""Question record schema (KILAVUZ §1-2, S2, S3, S6, S7, S9)."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from ..evaluate.evidence import normalize_evidence_groups
from ..protocol import FIELDS, FIELD_IDS, GUIDE_VERSION, TYPE_PRIORITY

QUESTION_ID_RE = re.compile(r"^q[0-9a-f]{8}$")

REQUIRED_QUESTION_FIELDS = (
    "question_id",
    "document_id",
    "original_question",
    "question",
    "edit_history",
    "generator_model",
    "generator_revision",
    "prompt_hash",
    "seed",
    "guide_version",
    "answerable",
    "question_type",
    "difficulty",
    "difficulty_reason",
    "evidence_groups",
    "required_claims",
    "reference_answer",
    "evidence_spans",
    "negative_evidence_pages",
    "unanswerable_reason",
    "annotations",
    "adjudication",
    "human_audit",
    "origin",
    "tags",
    "split",
    "metadata",
    "evaluation_group",
)

VALID_EVALUATION_GROUPS = (
    "main",
    "control_direct_location",
    "main_rejected_direct_location",
)

VALID_TAGS = {
    "paraphrase",
    "distractor",
    "requires_table",
    "requires_visual",
    "figure",
    "ocr",
    "numeric_unit",
    "cross_section",
    "unanswerable",
    "control_direct_location",
}


def assign_primary_type(
    *,
    unanswerable: bool = False,
    required_visual: bool = False,
    cross_section: bool = False,
    distractor: bool = False,
    paraphrase: bool = False,
) -> str:
    """First satisfied condition in the guide's primary-type priority (Ö2)."""
    if unanswerable:
        return "unanswerable"
    if required_visual:
        return "table_visual"
    if cross_section:
        return "cross_section"
    if distractor:
        return "distractor"
    if paraphrase:
        return "paraphrase"
    return "direct_fact"


def neutral_question_id(document_id: str, original_question: str, nonce: str = "") -> str:
    """Stable neutral ID independent of type, field or page (S6)."""
    payload = f"docbenchtr-v1|{document_id}|{original_question}|{nonce}"
    return "q" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def new_question_record(
    *,
    document_id: str,
    original_question: str,
    question: str | None = None,
    generator_model: str,
    generator_revision: str,
    prompt_hash: str,
    seed: int,
    answerable: bool,
    question_type: str,
    difficulty: int,
    difficulty_reason: str,
    origin: str,
    tags: list[str] | None = None,
    evidence_groups: list[dict[str, Any]] | None = None,
    required_claims: list[dict[str, Any]] | None = None,
    reference_answer: str | None = None,
    evidence_spans: list[dict[str, Any]] | None = None,
    negative_evidence_pages: list[int] | None = None,
    unanswerable_reason: str | None = None,
    nonce: str = "",
    guide_version: str = GUIDE_VERSION,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    question_id = neutral_question_id(document_id, original_question, nonce)
    record = {
        "question_id": question_id,
        "document_id": document_id,
        "original_question": original_question,
        "question": question or original_question,
        "edit_history": [],
        "generator_model": generator_model,
        "generator_revision": generator_revision,
        "prompt_hash": prompt_hash,
        "seed": seed,
        "guide_version": guide_version,
        "answerable": bool(answerable),
        "question_type": question_type,
        "difficulty": int(difficulty),
        "difficulty_reason": difficulty_reason,
        "evidence_groups": evidence_groups or [],
        "required_claims": required_claims or [],
        "reference_answer": reference_answer,
        "evidence_spans": evidence_spans or [],
        "negative_evidence_pages": negative_evidence_pages or [],
        "unanswerable_reason": unanswerable_reason,
        "annotations": {},
        "adjudication": None,
        "human_audit": None,
        "origin": origin,
        "tags": list(tags or []),
        "split": "unassigned",
    }
    from ..hypotheses.metadata import derive_question_metadata

    auto = derive_question_metadata(record, source="auto_v1")
    if metadata:
        auto = {**auto, **metadata}
    record["metadata"] = auto
    record["evaluation_group"] = auto.get("evaluation_group", "main")
    return record


def _validate_spans(
    groups: list[dict[str, Any]], spans: list[dict[str, Any]]
) -> list[str]:
    errors: list[str] = []
    covered: set[tuple[str, int, int]] = set()
    valid_pairs = set()
    for group in groups:
        for alt_index, alternative in enumerate(group["alternatives"]):
            for page in alternative:
                valid_pairs.add((group["id"], alt_index, int(page)))
    for index, span in enumerate(spans):
        gid = span.get("group_id")
        if gid not in {g["id"] for g in groups}:
            errors.append(f"evidence_spans[{index}] references unknown group {gid!r}")
        if "page" not in span:
            errors.append(f"evidence_spans[{index}] missing page")
        has_quote = bool(str(span.get("quote", "")).strip())
        has_region = bool(span.get("visual_region"))
        if not (has_quote or has_region):
            errors.append(f"evidence_spans[{index}] needs quote or visual_region")
        alt_index = span.get("alternative_index")
        if alt_index is None:
            # A span without an alternative index can cover any alternative containing the page.
            for valid_gid, valid_alt, valid_page in valid_pairs:
                if valid_gid == gid and valid_page == int(span.get("page", -1)):
                    covered.add((valid_gid, valid_alt, valid_page))
        else:
            covered.add((str(gid), int(alt_index), int(span.get("page", -1))))
    missing = sorted(valid_pairs - covered)
    if missing:
        errors.append(
            "evidence_spans must cover every alternative page with quote/visual_region; "
            f"missing {missing}"
        )
    return errors


def validate_question(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_QUESTION_FIELDS:
        if field not in record:
            errors.append(f"missing required field: {field}")
    qid = str(record.get("question_id", ""))
    if not QUESTION_ID_RE.match(qid):
        errors.append("question_id must be a neutral permanent id like q1a2b3c4")
    if any(str(record.get(key, "")) and str(record[key]) in qid
           for key in ("question_type", "document_id")):
        errors.append("question_id must not encode type or document")
    if not str(record.get("document_id", "")).strip():
        errors.append("document_id is required")
    if not str(record.get("original_question", "")).strip():
        errors.append("original_question is required")
    if not str(record.get("question", "")).strip():
        errors.append("question is required")
    if not isinstance(record.get("edit_history"), list):
        errors.append("edit_history must be a list")
    if record.get("question_type") not in TYPE_PRIORITY:
        errors.append(f"unknown question_type: {record.get('question_type')!r}")
    if record.get("difficulty") not in (1, 2, 3):
        errors.append("difficulty must be 1, 2 or 3")
    if not str(record.get("difficulty_reason", "")).strip():
        errors.append("difficulty_reason is required")
    if record.get("split") not in ("unassigned", "dev", "test"):
        errors.append("split must be unassigned, dev or test")
    tags = record.get("tags")
    if not isinstance(tags, list):
        errors.append("tags must be a list")
    else:
        unknown_tags = set(tags) - VALID_TAGS
        if unknown_tags:
            errors.append(f"unknown tags: {sorted(unknown_tags)}")
    answerable = record.get("answerable")
    if not isinstance(answerable, bool):
        errors.append("answerable must be a boolean")
    if answerable:
        try:
            groups = normalize_evidence_groups(record.get("evidence_groups") or [])
        except ValueError as error:
            errors.append(str(error))
            groups = []
        claims = record.get("required_claims")
        if not isinstance(claims, list) or not claims:
            errors.append("answerable questions require non-empty required_claims")
        else:
            group_ids = {group["id"] for group in groups}
            claim_ids = set()
            for index, claim in enumerate(claims):
                if not isinstance(claim, dict) or not str(claim.get("text", "")).strip():
                    errors.append(f"required_claims[{index}] needs text")
                    continue
                if claim.get("group_id") not in group_ids:
                    errors.append(
                        f"required_claims[{index}] group_id {claim.get('group_id')!r} not in evidence_groups"
                    )
                claim_ids.add(claim.get("group_id"))
            if group_ids and claim_ids != group_ids:
                errors.append("every evidence group must have at least one required claim")
        if not isinstance(record.get("reference_answer"), str) or not record["reference_answer"].strip():
            errors.append("answerable questions require reference_answer")
        spans = record.get("evidence_spans")
        if not isinstance(spans, list) or not spans:
            errors.append("answerable questions require evidence_spans")
        elif groups:
            errors.extend(_validate_spans(groups, spans))
        if record.get("unanswerable_reason") is not None:
            errors.append("answerable question must not have unanswerable_reason")
    else:
        for key in ("evidence_groups", "required_claims", "evidence_spans"):
            if record.get(key) != []:
                errors.append(f"unanswerable question must have empty {key}")
        if record.get("reference_answer") is not None:
            errors.append("unanswerable question must have reference_answer null")
        if not str(record.get("unanswerable_reason") or "").strip():
            errors.append("unanswerable question requires unanswerable_reason")
        if not isinstance(record.get("negative_evidence_pages"), list):
            errors.append("negative_evidence_pages must be a list")
        if record.get("question_type") != "unanswerable":
            errors.append("answerable=false requires question_type=unanswerable")
    human_audit = record.get("human_audit")
    if human_audit is not None:
        if not isinstance(human_audit, dict) or not human_audit.get("decided_by"):
            errors.append("human_audit must be null or record a real human decision")
    for annotator in ("B", "C"):
        annotation = (record.get("annotations") or {}).get(annotator)
        if annotation is not None and not annotation.get("locked"):
            errors.append(f"annotation {annotator} in final record must be locked")
    if record.get("origin") not in ("model_generated", "human_written", "pilot_regression"):
        errors.append("origin must be model_generated, human_written or pilot_regression")
    from ..hypotheses.metadata import QUESTION_METADATA_VERSION

    metadata = record.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("metadata_version") != QUESTION_METADATA_VERSION:
        errors.append(
            f"metadata must contain metadata_version={QUESTION_METADATA_VERSION}"
        )
    else:
        for flag in ("has_proper_name", "has_date", "has_article_number", "requires_multi_step"):
            if not isinstance(metadata.get(flag), bool):
                errors.append(f"metadata.{flag} must be boolean")
        if metadata.get("paraphrase_level") not in (0, 1, 2, None):
            errors.append("metadata.paraphrase_level must be 0, 1, 2 or null when undefined")
        steps = metadata.get("reasoning_steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            errors.append("metadata.reasoning_steps must be integer >= 1")
        if metadata.get("evaluation_group") not in VALID_EVALUATION_GROUPS:
            errors.append("metadata.evaluation_group has invalid value")
    group = record.get("evaluation_group")
    if group not in VALID_EVALUATION_GROUPS:
        errors.append("evaluation_group must be main, control_direct_location or main_rejected_direct_location")
    if isinstance(metadata, dict):
        has_article = metadata.get("has_article_number")
        tags = record.get("tags") or []
        if has_article is True and "control_direct_location" not in tags and group == "main":
            errors.append(
                "article-number question cannot be in main evaluation group; "
                "use control_direct_location group or mark rejected main rule"
            )
        if has_article is True and group == "control_direct_location" and "control_direct_location" not in tags:
            errors.append("control_direct_location group requires control_direct_location tag")
    return errors


def validate_question_set(records: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        qid = record.get("question_id")
        prefix = f"record[{index}]({qid})"
        errors.extend(f"{prefix}: {e}" for e in validate_question(record))
        if qid in seen:
            errors.append(f"{prefix}: duplicate question_id")
        seen.add(qid)
    return errors
