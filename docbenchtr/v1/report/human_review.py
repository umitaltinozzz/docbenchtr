"""Blind human-audit review packet and decision helpers (Ö9, KILAVUZ §6.2).

The review screen must show Ümit only the question, document page text and
page images until a human decision is locked.  Agent proposals, strata,
annotations and adjudication live in a separate ``post_decision`` section and
are never copied into the public item.  The real human decision is stored in
``human_audit`` only after a human submits it; this module never invents a
decision and never overwrites agent labels.
"""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..questions.sampling import select_human_audit, weighted_error_rate

HUMAN_REVIEW_PACKET_VERSION = "docbenchtr-human-review-v1"
HUMAN_REVIEWER_PLACEHOLDER = "human:Umit"
DECISIONS = ("accept", "edit", "reject")
EVIDENCE_SUFFICIENCY_VALUES = ("sufficient", "partial", "insufficient", "not_applicable")

# Keys that must never appear in the public (pre-decision) part of a packet item.
FORBIDDEN_PUBLIC_KEYS = frozenset({
    "evidence_groups",
    "reference_answer",
    "question_type",
    "annotations",
    "stratum",
    "decision",
    "final_decision",
    "adjudication",
    "agent_proposal",
    "builder_proposal",
    "agent_labels",
    "required_claims",
    "evidence_spans",
    "answerable",
    "negative_evidence_pages",
    "unanswerable_reason",
    "difficulty",
    "difficulty_reason",
    "tags",
    "origin",
    "generator_model",
    "generator_revision",
    "prompt_hash",
})

# Strict allow-list for the blind section of an item.
PUBLIC_ITEM_KEYS = frozenset({
    "item_id",
    "question_id",
    "field",
    "question",
    "document_id",
    "pages",
    "page_images",
    "page_count",
    "page_text_paths",
})


def _assert_blind_public_item(public_item: Mapping[str, Any]) -> None:
    """Fail loudly if any agent/reference/stratum data leaked into public data."""
    keys = set(public_item)
    leaked = keys & FORBIDDEN_PUBLIC_KEYS
    assert not leaked, f"Public review item exposes hidden keys: {sorted(leaked)}"
    unexpected = keys - PUBLIC_ITEM_KEYS
    assert not unexpected, f"Public review item has unexpected keys: {sorted(unexpected)}"
    for page in public_item.get("pages", []):
        assert isinstance(page, Mapping) and set(page) <= {"page", "text"}, (
            "Public page entries may only contain page and text"
        )
    for image in public_item.get("page_images", []):
        assert isinstance(image, Mapping) and set(image) <= {"page", "path"}, (
            "Public page image entries may only contain page and path"
        )


def _normalise_sample_items(records: Any) -> list[dict[str, Any]]:
    """Accept audit sample items or raw records (selecting the audit sample).

    Sample items are dicts with ``question_id``, ``field``, ``stratum`` and a
    question record either nested under ``record``/``question_record`` or merged
    into the item itself.  A raw list of question records is passed through
    :func:`select_human_audit` first.  A dict returned by that function is also
    accepted when it carries its question records.
    """
    if isinstance(records, Mapping):
        if isinstance(records.get("items"), Sequence) and not isinstance(records["items"], (str, bytes)):
            return _normalise_sample_items(list(records["items"]))
        if "selected" in records:
            selected = list(records["selected"])
            raw = records.get("records") or records.get("questions")
            lookup: dict[str, Mapping[str, Any]] = {}
            if isinstance(raw, Mapping):
                lookup = {str(k): v for k, v in raw.items() if isinstance(v, Mapping)}
            elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                lookup = {
                    str(r["question_id"]): r
                    for r in raw
                    if isinstance(r, Mapping) and "question_id" in r
                }
            items: list[dict[str, Any]] = []
            for entry in selected:
                item = dict(entry)
                record = (
                    item.get("record")
                    or item.get("question_record")
                    or lookup.get(str(item.get("question_id")))
                )
                if record is None:
                    raise ValueError(
                        f"Audit selection item {item.get('question_id')!r} has no question record"
                    )
                item["record"] = record
                items.append(item)
            return items
        raise ValueError("Unsupported mapping passed to build_blind_review_packet")

    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError("records must be a sequence of audit sample items or question records")
    seq = [dict(item) for item in records]
    if not seq:
        return []
    nested = ("record", "question_record", "question_data")
    if all(
        "stratum" in item and (any(key in item for key in nested) or "question" in item or "original_question" in item)
        for item in seq
    ):
        return seq

    # Raw question records: select the stratified audit sample, then join records.
    audit = select_human_audit(seq)
    by_id = {str(record["question_id"]): record for record in seq}
    joined: list[dict[str, Any]] = []
    for entry in audit["selected"]:
        qid = str(entry["question_id"])
        record = by_id.get(qid)
        if record is None:
            raise ValueError(f"Selected audit record {qid!r} is missing from records")
        item = dict(entry)
        item["record"] = record
        joined.append(item)
    return joined


def _normalise_page_texts(value: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (pages [{page, text}], path list) for one document."""
    if value is None:
        return [], []
    if isinstance(value, Mapping):
        if "pages" in value and isinstance(value["pages"], (Mapping, Sequence)) and not isinstance(value["pages"], (str, bytes)):
            return _normalise_page_texts(value["pages"])
        pages: list[dict[str, Any]] = []
        for key, text in value.items():
            try:
                page_number = int(key)
            except (TypeError, ValueError):
                continue
            if isinstance(text, Mapping):
                text = text.get("text", text.get("content", ""))
            pages.append({"page": page_number, "text": str(text or "")})
        pages.sort(key=lambda item: item["page"])
        return pages, []
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.exists():
            if path.suffix.lower() == ".json":
                loaded = json.loads(path.read_text(encoding="utf-8"))
                return _normalise_page_texts(loaded)
            raw = path.read_text(encoding="utf-8")
            parts = raw.split("\f")
            if parts and parts[-1] == "":
                parts.pop()
            return [
                {"page": index, "text": part.strip()}
                for index, part in enumerate(parts, start=1)
            ], []
        return [], [str(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        pages = []
        paths: list[str] = []
        for index, entry in enumerate(value, start=1):
            if isinstance(entry, Mapping):
                page_number = entry.get("page", entry.get("page_number", index))
                text = entry.get("text", entry.get("content"))
                if text is None and entry.get("path"):
                    paths.append(str(entry["path"]))
                    text = ""
                try:
                    page_number = int(page_number)
                except (TypeError, ValueError):
                    page_number = index
                pages.append({"page": page_number, "text": str(text or "")})
            else:
                pages.append({"page": index, "text": str(entry or "")})
        pages.sort(key=lambda item: item["page"])
        return pages, paths
    raise ValueError(f"Unsupported page text structure: {type(value).__name__}")


def _normalise_page_images(value: Any) -> list[dict[str, Any]]:
    """Return [{page, path}] for one document."""
    if value is None:
        return []
    if isinstance(value, Mapping):
        if "pages" in value and isinstance(value["pages"], (Mapping, Sequence)) and not isinstance(value["pages"], (str, bytes)):
            return _normalise_page_images(value["pages"])
        images: list[dict[str, Any]] = []
        for key, path in value.items():
            try:
                page_number = int(key)
            except (TypeError, ValueError):
                continue
            if isinstance(path, Mapping):
                path = path.get("path", path.get("image_path", path.get("url", "")))
            if path:
                images.append({"page": page_number, "path": str(path)})
        images.sort(key=lambda item: item["page"])
        return images
    if isinstance(value, (str, Path)):
        return [{"page": 1, "path": str(value)}]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        images = []
        for index, entry in enumerate(value, start=1):
            if isinstance(entry, Mapping):
                page_number = entry.get("page", entry.get("page_number", index))
                path = entry.get("path", entry.get("image_path", entry.get("url")))
                if not path:
                    continue
                try:
                    page_number = int(page_number)
                except (TypeError, ValueError):
                    page_number = index
                images.append({"page": page_number, "path": str(path)})
            elif entry:
                images.append({"page": index, "path": str(entry)})
        images.sort(key=lambda item: item["page"])
        return images
    raise ValueError(f"Unsupported page image structure: {type(value).__name__}")


def _evidence_pages(record: Mapping[str, Any], proposal: Mapping[str, Any] | None = None) -> list[int]:
    pages: set[int] = set()
    groups = record.get("evidence_groups")
    if groups is None and proposal is not None:
        groups = proposal.get("evidence_groups")
    for group in groups or []:
        if not isinstance(group, Mapping):
            continue
        for alternative in group.get("alternatives") or []:
            for page in alternative or []:
                try:
                    pages.add(int(page))
                except (TypeError, ValueError):
                    continue
    for page in record.get("evidence_pages") or []:
        try:
            pages.add(int(page))
        except (TypeError, ValueError):
            continue
    return sorted(pages)


def _post_decision_section(record: Mapping[str, Any], item: Mapping[str, Any]) -> dict[str, Any]:
    proposal_raw = record.get("agent_proposal")
    if not isinstance(proposal_raw, Mapping):
        proposal_raw = record.get("builder_proposal")
    proposal_src: Mapping[str, Any] = proposal_raw if isinstance(proposal_raw, Mapping) else {}
    decision_value = (
        record.get("final_decision")
        or record.get("decision")
        or proposal_src.get("decision")
    )
    answerable_value = record.get("answerable")
    if answerable_value is None:
        answerable_value = proposal_src.get("answerable")
    question_type_value = record.get("question_type") or proposal_src.get("question_type")
    evidence_groups_value = record.get("evidence_groups")
    if evidence_groups_value is None:
        evidence_groups_value = proposal_src.get("evidence_groups")
    reference_value = record.get("reference_answer")
    if reference_value is None:
        reference_value = proposal_src.get("reference_answer")
    required_claims_value = record.get("required_claims")
    if required_claims_value is None:
        required_claims_value = proposal_src.get("required_claims")
    agent_proposal = {
        "decision": decision_value,
        "answerable": answerable_value,
        "question_type": question_type_value,
        "evidence_groups": deepcopy(evidence_groups_value or []),
        "evidence_pages": _evidence_pages(record, proposal_src),
        "required_claims": deepcopy(required_claims_value or []),
        "reference_answer": reference_value,
        "rationale": record.get("rationale") or proposal_src.get("rationale") or "",
    }
    selection = {
        "seed": item.get("seed"),
        "inclusion_probability": item.get("inclusion_probability"),
        "weight": item.get("weight"),
        "redistributed": bool(item.get("redistributed", False)),
    }
    return {
        "hidden_until_decision_lock": True,
        "stratum": item.get("stratum", record.get("stratum")),
        "agent_proposal": agent_proposal,
        "adjudication": deepcopy(record.get("adjudication")),
        "annotations": deepcopy(record.get("annotations") or {}),
        "agent_labels": {
            "final_decision": record.get("final_decision"),
            "decision": record.get("decision"),
            "question_type": record.get("question_type"),
            "answerable": record.get("answerable"),
        },
        "selection": selection,
    }


def build_blind_review_packet(
    records: Any,
    page_texts_by_doc: Mapping[str, Any] | None = None,
    page_images_by_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable blind review packet for the human audit screen.

    ``records`` is a list of audit sample items (question_id, field, stratum
    and question record), a raw list of question records to select from, or a
    mapping returned by :func:`select_human_audit` that includes its records.

    Each packet item has a strict ``public`` section (question text, document
    id, page text, optional page images), a ``post_decision`` section that is
    shown only after the human locks a decision, and ``human_audit: null``
    until a real human decision is submitted.
    """
    items: list[dict[str, Any]] = []
    texts = page_texts_by_doc or {}
    images = page_images_by_doc or {}
    seen_ids: set[str] = set()
    for item in _normalise_sample_items(records):
        record = item.get("record") or item.get("question_record") or item.get("question_data")
        if record is None:
            record = item
        if not isinstance(record, Mapping):
            raise ValueError("Question record must be a mapping")
        qid = str(item.get("question_id") or record.get("question_id") or "")
        if not qid:
            raise ValueError("Audit item is missing question_id")
        if qid in seen_ids:
            raise ValueError(f"Duplicate audit question_id: {qid}")
        seen_ids.add(qid)
        document_id = str(record.get("document_id") or item.get("document_id") or "").strip()
        if not document_id:
            raise ValueError(f"Question {qid} is missing document_id")
        question_text = str(record.get("question") or record.get("original_question") or "").strip()
        if not question_text:
            raise ValueError(f"Question {qid} is missing question text")
        field = item.get("field", record.get("field", ""))
        pages, text_paths = _normalise_page_texts(texts.get(document_id))
        page_images = _normalise_page_images(images.get(document_id))
        page_count = max(
            [page["page"] for page in pages]
            + [image["page"] for image in page_images]
            + [0]
        )
        if pages:
            page_count = max(page_count, len(pages))
        public: dict[str, Any] = {
            "item_id": qid,
            "question_id": qid,
            "field": str(field or ""),
            "question": question_text,
            "document_id": document_id,
            "pages": pages,
            "page_images": page_images,
            "page_count": page_count,
        }
        if text_paths:
            public["page_text_paths"] = text_paths
        _assert_blind_public_item(public)
        items.append({
            "item_id": qid,
            "public": public,
            "post_decision": _post_decision_section(record, item),
            "human_audit": None,
        })

    packet = {
        "schema_version": HUMAN_REVIEW_PACKET_VERSION,
        "status": "awaiting_human_decisions",
        "notice": (
            "Review interface awaiting Ümit's real decisions. "
            "human_audit stays null until a human submits a decision; "
            "agent labels are preserved and never overwritten."
        ),
        "blind": True,
        "post_decision_hidden_until_lock": True,
        "decided_by_required": HUMAN_REVIEWER_PLACEHOLDER,
        "total_items": len(items),
        "items": items,
    }
    return packet


def apply_human_review_decision(
    packet_item_id: str,
    decision: str,
    answerable: bool,
    evidence_pages: Sequence[int] | None,
    evidence_sufficiency: str | bool | None,
    note: str | None = None,
    timestamp: str | None = None,
    *,
    decided_by: str | None = None,
    page_count: int | None = None,
) -> dict[str, Any]:
    """Create a validated human decision record; never auto-fills ``decided_by``.

    The caller must explicitly pass the human reviewer identifier (the screen
    uses the placeholder ``"human:Umit"``).  This function does not mutate any
    question record or agent label; it only returns the human decision object
    intended for ``human_audit``.
    """
    if not isinstance(packet_item_id, str) or not packet_item_id.strip():
        raise ValueError("packet_item_id is required")
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision {decision!r}; expected one of {DECISIONS}")
    if not isinstance(answerable, bool):
        raise ValueError("answerable must be an explicit boolean")
    if evidence_pages is None:
        pages: list[int] = []
    elif isinstance(evidence_pages, Sequence) and not isinstance(evidence_pages, (str, bytes)):
        normalised: set[int] = set()
        for page in evidence_pages:
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError(f"evidence_pages must contain positive integers, got {page!r}")
            normalised.add(page)
        pages = sorted(normalised)
    else:
        raise ValueError("evidence_pages must be a list of page numbers")
    if bool(pages) != answerable:
        raise ValueError("Only answerable questions require supporting pages")
    if page_count is not None and (type(page_count) is not int or page_count < 1 or any(n > page_count for n in pages)):
        raise ValueError("Invalid document length or out-of-range evidence page")
    if isinstance(evidence_sufficiency, bool):
        sufficiency = "sufficient" if evidence_sufficiency else "insufficient"
    elif isinstance(evidence_sufficiency, str) and evidence_sufficiency in EVIDENCE_SUFFICIENCY_VALUES:
        sufficiency = evidence_sufficiency
    else:
        raise ValueError(
            f"evidence_sufficiency must be one of {EVIDENCE_SUFFICIENCY_VALUES}, got {evidence_sufficiency!r}"
        )
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be a string or None")
    if timestamp is not None and (not isinstance(timestamp, str) or not timestamp.strip()):
        raise ValueError("timestamp must be a non-empty ISO string when supplied")
    if decided_by is None or not isinstance(decided_by, str) or not decided_by.strip():
        raise ValueError(
            "decided_by is required from the caller (for example 'human:Umit'); it is never auto-filled"
        )
    decided_by_value = decided_by.strip()
    if not decided_by_value.startswith("human:") or len(decided_by_value) <= len("human:"):
        raise ValueError("decided_by must identify a human reviewer, e.g. 'human:Umit'")

    decided_at = timestamp or datetime.now(timezone.utc).isoformat()
    return {
        "packet_item_id": str(packet_item_id),
        "item_id": str(packet_item_id),
        "decision": decision,
        "answerable": answerable,
        "evidence_pages": pages,
        "evidence_sufficiency": sufficiency,
        "note": note or "",
        "decided_by": decided_by_value,
        "decided_at": decided_at,
        "timestamp": decided_at,
        "is_human_review": True,
        "source": "human_review_screen",
        "agent_labels_mutated": False,
    }


def _normalise_stratum_stats(stratum_stats: Any) -> list[dict[str, Any]]:
    aggregated: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def add(name: str, stat: Mapping[str, Any]) -> None:
        if not name or name.startswith("_") or "population_size" not in stat:
            return
        if name not in aggregated:
            aggregated[name] = {
                "stratum": name,
                "population_size": 0,
                "sampled_count": 0,
            }
            order.append(name)
        aggregated[name]["population_size"] += int(stat.get("population_size", 0) or 0)
        aggregated[name]["sampled_count"] += int(stat.get("sampled_count", 0) or 0)

    def consume(obj: Any) -> None:
        if isinstance(obj, Mapping):
            if "fields" in obj and isinstance(obj["fields"], Sequence) and not isinstance(obj["fields"], (str, bytes)):
                consume(obj["fields"])
                return
            if "strata" in obj and isinstance(obj["strata"], Mapping):
                for name, stat in obj["strata"].items():
                    if isinstance(stat, Mapping):
                        add(str(stat.get("stratum") or name), stat)
                return
            if "population_size" in obj or "sampled_count" in obj:
                add(str(obj.get("stratum") or obj.get("id") or "unknown"), obj)
                return
            for name, stat in obj.items():
                if isinstance(stat, Mapping) and ("population_size" in stat or "sampled_count" in stat):
                    add(str(name), stat)
            return
        if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
            for entry in obj:
                if isinstance(entry, Mapping) and "strata" in entry and isinstance(entry["strata"], Mapping):
                    for name, stat in entry["strata"].items():
                        if isinstance(stat, Mapping):
                            add(str(stat.get("stratum") or name), stat)
                elif isinstance(entry, Mapping):
                    add(str(entry.get("stratum") or entry.get("id") or "unknown"), entry)
                else:
                    raise ValueError("stratum_stats entries must be mappings")
            return
        raise ValueError("Unsupported stratum_stats structure")

    consume(stratum_stats)
    return [aggregated[name] for name in order]


def weighted_error_summary(
    decisions: Sequence[Mapping[str, Any]],
    stratum_stats: Any,
    *,
    stratum_by_item: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Summarise human audit errors with population-weighted strata.

    Reuses :func:`docbenchtr.v1.questions.sampling.weighted_error_rate`.
    ``stratum_stats`` accepts a flat list of ``{stratum, population_size,
    sampled_count}`` rows, a mapping of stratum -> row, or the ``fields``/
    ``strata`` structure returned by ``select_human_audit`` (fields are
    aggregated per stratum).  A decision counts as an error when it states
    ``is_error``, otherwise when the binary accept/edit vs reject label differs
    from an attached ``agent_decision`` (or, if no agent label is attached,
    when the human decision is reject).
    """
    stats = _normalise_stratum_stats(stratum_stats)
    known_strata = {stat["stratum"] for stat in stats}
    errors_by_stratum: dict[str, int] = {stat["stratum"]: 0 for stat in stats}
    latest: dict[str, Mapping[str, Any]] = {}
    anonymous: list[Mapping[str, Any]] = []
    for decision in decisions:
        if not isinstance(decision, Mapping):
            raise ValueError("Each decision must be a mapping")
        item_id = decision.get("packet_item_id") or decision.get("item_id") or decision.get("question_id")
        human_decision = decision.get("decision") or decision.get("human_decision")
        if human_decision not in DECISIONS:
            raise ValueError(f"Unknown human decision {human_decision!r}")
        stratum = decision.get("stratum")
        if stratum is None and isinstance(decision.get("post_decision"), Mapping):
            stratum = decision["post_decision"].get("stratum")
        if stratum is None and stratum_by_item is not None and item_id is not None:
            stratum = stratum_by_item.get(str(item_id))
        if not stratum:
            raise ValueError(f"Decision for {item_id!r} is missing stratum")
        if item_id is not None:
            latest[str(item_id)] = decision
        else:
            anonymous.append(decision)

    unique_decisions = list(latest.values()) + anonymous
    for decision in unique_decisions:
        item_id = decision.get("packet_item_id") or decision.get("item_id") or decision.get("question_id")
        human_decision = decision.get("decision") or decision.get("human_decision")
        stratum = decision.get("stratum")
        if stratum is None and isinstance(decision.get("post_decision"), Mapping):
            stratum = decision["post_decision"].get("stratum")
        if stratum is None and stratum_by_item is not None and item_id is not None:
            stratum = stratum_by_item.get(str(item_id))
        stratum = str(stratum)
        if "is_error" in decision:
            is_error = bool(decision["is_error"])
        elif "error" in decision:
            is_error = bool(decision["error"])
        else:
            agent_decision = (
                decision.get("agent_decision")
                or decision.get("agent_final_decision")
                or (
                    decision.get("post_decision", {}).get("agent_proposal", {}).get("decision")
                    if isinstance(decision.get("post_decision"), Mapping)
                    else None
                )
            )
            if agent_decision:
                human_binary = "reject" if human_decision == "reject" else "accept"
                agent_binary = "reject" if agent_decision == "reject" else "accept"
                is_error = human_binary != agent_binary
            else:
                is_error = human_decision == "reject"
        if is_error:
            errors_by_stratum[stratum] = errors_by_stratum.get(stratum, 0) + 1

    weighted = weighted_error_rate(stats, errors_by_stratum)
    total_sampled = sum(stat["sampled_count"] for stat in stats)
    return {
        **weighted,
        "errors_by_stratum": errors_by_stratum,
        "decided_count": len(unique_decisions),
        "total_sampled": total_sampled,
        "unmatched_strata": sorted(set(errors_by_stratum) - known_strata),
        "error_definition": (
            "Decision is an error if is_error/error is set, otherwise if the "
            "binary accept/edit vs reject label differs from agent_decision, "
            "otherwise if the human decision is reject."
        ),
    }
