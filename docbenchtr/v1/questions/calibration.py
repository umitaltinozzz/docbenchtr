"""Structural checks shared by live and offline 0.5 annotations."""

import re
from typing import Any, Mapping


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_annotation(row: Mapping[str, Any], page_count: int | None) -> str | None:
    """Check relationships after common field validation, without changing labels."""
    if row["answerable"] == (row.get("question_type") == "unanswerable"):
        return "answerable and question_type disagree"
    if row["decision"] != "reject" and row.get("reject_code") is not None:
        return "reject_code must be null unless rejected"
    if not _text(row.get("rationale")) or not any(
        map(_text, row.get("search_trace", []))
    ):
        return "rationale and search_trace are required"
    # Ignore only an explicit denial. A second, active flag must still block acceptance.
    rationale = re.sub(
        r"\bINCELEME_GEREKLI\s+(?:(?:durumu\s+)?yok|gerekmedi)(?=\s*(?:[.!]|$))",
        "", row["rationale"],
    )
    if "INCELEME_GEREKLI" in rationale and row["decision"] == "accept":
        return "unresolved review cannot be accepted"
    if not row["answerable"]:
        return None
    if not _text(row.get("reference_answer")):
        return "answerable records need a reference_answer"

    ids: set[str] = set()
    required: set[tuple[str, int, int]] = set()
    for group in row.get("evidence_groups", []):
        if (
            not isinstance(group, dict)
            or not _text(group.get("id"))
            or group["id"] in ids
        ):
            return "missing or duplicate evidence group id"
        gid = group["id"]
        ids.add(gid)
        alternatives = group.get("alternatives")
        if not isinstance(alternatives, list) or not alternatives:
            return "each group needs alternatives"
        seen: set[frozenset[int]] = set()
        for index, pages in enumerate(alternatives):
            if not isinstance(pages, list) or not pages:
                return "each alternative needs pages"
            for page in pages:
                if (
                    type(page) is not int
                    or page < 1
                    or (page_count is not None and page > page_count)
                ):
                    return "invalid physical page"
                required.add((gid, index, page))
            if frozenset(pages) in seen:
                return "duplicate alternative within a group"
            seen.add(frozenset(pages))
    if not ids:
        return "missing evidence groups"
    if row["question_type"] == "cross_section" and (
        len(ids) < 2 or len({page for _, _, page in required}) < 2
    ):
        return "cross_section requires multiple groups and physical pages"

    claims = row.get("required_claims", [])
    if any(
        not isinstance(c, dict)
        or not _text(c.get("group_id"))
        or not _text(c.get("text"))
        for c in claims
    ):
        return "invalid required claim"
    if len(claims) != len(ids) or {c["group_id"] for c in claims} != ids:
        return "expected one claim per evidence group"

    covered = set()
    for span in row.get("evidence_spans", []):
        if not isinstance(span, dict) or not _text(span.get("group_id")):
            return "invalid evidence span"
        index, page = span.get("alternative_index"), span.get("page")
        if type(index) is not int or type(page) is not int:
            return "span requires integer alternative_index and page"
        key = (span["group_id"], index, page)
        region = span.get("visual_region")
        if key not in required or not (
            _text(span.get("quote"))
            or _text(region)
            or (isinstance(region, (list, dict)) and region)
        ):
            return "unsupported span or missing quote/visual region"
        covered.add(key)
    if covered != required:
        return "missing evidence for an alternative page"
    return None
