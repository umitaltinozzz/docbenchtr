"""Turn generator A output into draft question records with validation/filter flags."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from ..protocol import GUIDE_VERSION, MAIN_SEED
from .filters import filter_question
from .providers import extract_json_payload
from .schema import VALID_TAGS, new_question_record, validate_question


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_generator_payload(text: str) -> tuple[Any | None, str]:
    """Parse generator JSON, recording whether strict/fenced/embedded extraction was needed."""
    strict = extract_json_payload(text)
    if isinstance(strict, dict):
        return strict, "strict"
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        fenced = "\n".join(lines).strip()
        try:
            value = json.loads(fenced)
            if isinstance(value, dict):
                return value, "fenced_json"
        except Exception:
            pass
    decoder = json.JSONDecoder()
    start = stripped.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(stripped[start:])
            if isinstance(value, dict):
                return value, "embedded_json"
        except Exception:
            pass
        start = stripped.find("{", start + 1)
    return None, "unparseable"


def drafts_from_model_output(
    *,
    model_text: str,
    document_id: str,
    page_texts: Mapping[int, str],
    generator_model: str,
    generator_revision: str,
    prompt_hash_value: str,
    seed: int = MAIN_SEED,
    guide_version: str = GUIDE_VERSION,
) -> dict[str, Any]:
    payload, extraction_mode = extract_generator_payload(model_text)
    if not isinstance(payload, dict) or not isinstance(payload.get("drafts"), list):
        return {
            "parse_ok": False,
            "extraction_mode": extraction_mode,
            "error": "model output is not JSON with a drafts list",
            "drafts": [],
        }
    results = []
    for index, draft in enumerate(payload["drafts"]):
        if not isinstance(draft, dict):
            results.append({
                "index": index,
                "schema_valid": False,
                "validation_errors": ["draft is not an object"],
                "status": "rejected_schema",
            })
            continue
        original_question = str(draft.get("original_question", "")).strip()
        question = str(draft.get("question", original_question)).strip() or original_question
        answerable = draft.get("answerable")
        if not isinstance(answerable, bool):
            answerable = False
        raw_tags = list(draft.get("tags") or []) if isinstance(draft.get("tags"), list) else []
        controlled_tags = [tag for tag in raw_tags if tag in VALID_TAGS]
        model_suggested_tags = [tag for tag in raw_tags if tag not in VALID_TAGS]
        record = new_question_record(
            document_id=document_id,
            original_question=original_question,
            question=question,
            generator_model=generator_model,
            generator_revision=generator_revision,
            prompt_hash=prompt_hash_value,
            seed=seed,
            answerable=answerable,
            question_type=str(draft.get("question_type", "direct_fact")),
            difficulty=draft.get("difficulty", 2) if draft.get("difficulty") in (1, 2, 3) else 2,
            difficulty_reason=str(draft.get("difficulty_reason", "üretici gerekçesi eksik")),
            origin="model_generated",
            tags=controlled_tags,
            evidence_groups=draft.get("evidence_groups") if isinstance(draft.get("evidence_groups"), list) else [],
            required_claims=draft.get("required_claims") if isinstance(draft.get("required_claims"), list) else [],
            reference_answer=draft.get("reference_answer"),
            evidence_spans=draft.get("evidence_spans") if isinstance(draft.get("evidence_spans"), list) else [],
            negative_evidence_pages=draft.get("negative_evidence_pages") if isinstance(draft.get("negative_evidence_pages"), list) else [],
            unanswerable_reason=draft.get("unanswerable_reason"),
            nonce=f"{index}",
            guide_version=guide_version,
        )
        record["generation_draft_index"] = index
        record["model_suggested_tags"] = model_suggested_tags
        if isinstance(draft.get("metadata"), dict):
            record["model_metadata_suggestions"] = dict(draft["metadata"])
        validation_errors = validate_question(record)
        quote_text = " ".join(
            str(span.get("quote", "")) for span in record.get("evidence_spans") or []
        )
        page_text = " ".join(str(page_texts.get(int(p), "")) for p in page_texts if isinstance(p, int))
        evidence_text = (quote_text + " " + page_text).strip()
        flags = filter_question(
            record.get("question", ""),
            evidence_text,
            control_group="control_direct_location" in record.get("tags", []),
        )
        if validation_errors:
            status = "rejected_schema"
        elif not flags["accepted_main"]:
            status = "rejected_filter"
        else:
            status = "pending_blind_annotation"
        results.append({
            "index": index,
            "schema_valid": not validation_errors,
            "validation_errors": validation_errors,
            "filter_flags": flags,
            "status": status,
            "record": record,
            "human_audit": None,
        })
    return {
        "parse_ok": True,
        "extraction_mode": extraction_mode,
        "draft_count": len(results),
        "schema_valid_count": sum(1 for r in results if r["schema_valid"]),
        "pending_count": sum(1 for r in results if r["status"] == "pending_blind_annotation"),
        "drafts": results,
    }
