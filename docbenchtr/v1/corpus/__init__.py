"""Corpus document registry and physical page contracts."""
from .model import DOCUMENT_SCHEMA_FIELDS, validate_document_record, validate_corpus
from .pages import (
    ExtractionConfig,
    PageRecord,
    build_common_page_representations,
    classify_page_text,
    extract_pdf_pages,
    reconcile_page_count,
    split_pdf_text_output,
)

__all__ = [
    "DOCUMENT_SCHEMA_FIELDS",
    "validate_document_record",
    "validate_corpus",
    "ExtractionConfig",
    "PageRecord",
    "build_common_page_representations",
    "classify_page_text",
    "extract_pdf_pages",
    "reconcile_page_count",
    "split_pdf_text_output",
]
