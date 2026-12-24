"""Document record schema for the v1 corpus (DENETIM §2, DERLEM-PLANI §3)."""
from __future__ import annotations

import re
from typing import Any

from ..protocol import FIELD_IDS

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DOCUMENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{2,63}$")

DOCUMENT_SCHEMA_FIELDS = (
    "document_id",
    "code",
    "field",
    "title",
    "institution",
    "family",
    "language",
    "source_url",
    "final_url",
    "sha256",
    "bytes",
    "pdf_page_count",
    "text_extractor",
    "extraction_config",
    "text_page_count",
    "pages_zero_text",
    "pages_with_tables",
    "pages_with_figures",
    "pages_with_formulas",
    "headings_detected",
    "heading_density",
    "likely_scanned",
    "scan_verified_by_image",
    "publication_date",
    "period",
    "version",
    "distribution_note",
    "retrieved_at",
    "pilot_overlap",
)

# Derived structure flags are multi-label per document (DENETIM §2).
STRUCTURE_FLAGS = ("headings", "plain_text", "tables", "figures_formulas", "scanned")


def validate_document_record(record: dict[str, Any]) -> list[str]:
    """Return human-readable schema errors (empty list means valid)."""
    errors: list[str] = []
    for key in (
        "document_id", "code", "field", "title", "institution", "family",
        "language", "source_url", "final_url", "sha256", "pdf_page_count",
    ):
        if key not in record or record[key] in (None, ""):
            errors.append(f"missing required field: {key}")
    if "field" in record and record["field"] not in FIELD_IDS:
        errors.append(f"unknown field: {record['field']!r}")
    if "sha256" in record and not HEX64.match(str(record["sha256"])):
        errors.append("sha256 must be 64 lowercase hex characters")
    pages = record.get("pdf_page_count")
    if not isinstance(pages, int) or isinstance(pages, bool) or pages < 1:
        errors.append("pdf_page_count must be a positive integer")
    if "language" in record and record["language"] not in ("tr", "tr-TR", "Türkçe"):
        errors.append("corpus documents must be Turkish")
    # A scan flag is confirmed by an image check; absence of text alone is not proof.
    # An OCR-layer visual scan can have likely_scanned=false (text heuristic) while
    # scan_verified_by_image=true; both are recorded separately.
    if record.get("likely_scanned") and record.get("pdf_page_count"):
        zero = record.get("pages_zero_text")
        if isinstance(zero, int) and zero == 0:
            errors.append("likely_scanned document cannot have zero_text=0")
    for flag in record.get("structure_flags", []):
        if flag not in STRUCTURE_FLAGS:
            errors.append(f"unknown structure flag: {flag!r}")
    return errors


def validate_corpus(records: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    for index, record in enumerate(records):
        prefix = f"record[{index}]"
        errors.extend(f"{prefix}: {e}" for e in validate_document_record(record))
        doc_id = record.get("document_id")
        if doc_id in seen_ids:
            errors.append(f"{prefix}: duplicate document_id {doc_id!r}")
        seen_ids.add(doc_id)
        digest = record.get("sha256")
        if digest:
            if digest in seen_hashes:
                errors.append(
                    f"{prefix}: duplicate PDF copy of {seen_hashes[digest]!r} "
                    f"cannot count as an independent document"
                )
            else:
                seen_hashes[digest] = str(doc_id)
    return errors
