"""Physical PDF page integrity (DENETIM K10).

Rules:
* The PDF reader's page count is authoritative.
* Every physical page is kept, including trailing blank and scanned pages.
* Text layer is preferred when present; otherwise fixed OCR is used.
* Visual access uses the same page image regardless of the text extractor.
* Missing text alone is not proof of a scan; scan confirmation needs an image.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..protocol import MIN_USABLE_TEXT_CHARS

DEFAULT_EXTRACTION_CONFIG = "pdftotext_ocr_base"
_PAGE_META_PATTERNS = {
    "article": re.compile(r"^\s*(?:GEÇİCİ\s+)?MADDE\s+(\d+[A-Z]?)", re.IGNORECASE | re.MULTILINE),
    "section": re.compile(r"^\s*(?:BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU|BÖLÜM|KISIM|EK)\b[^\n]{0,80}", re.IGNORECASE | re.MULTILINE),
    "figure": re.compile(r"\b(?:ŞEKİL|GRAFİK|ÇİZELGE)\s*(\d+)", re.IGNORECASE),
    "table": re.compile(r"\bTABLO\s*(\d+)", re.IGNORECASE),
}


def extract_page_metadata(page_number: int, text: str) -> dict[str, Any]:
    """Deterministic page metadata for the metadata-filter axis (query-independent)."""
    text = text or ""
    article_match = _PAGE_META_PATTERNS["article"].search(text)
    section_match = _PAGE_META_PATTERNS["section"].search(text)
    figure_match = _PAGE_META_PATTERNS["figure"].search(text)
    table_match = _PAGE_META_PATTERNS["table"].search(text)
    headings = []
    for raw in text.splitlines()[:40]:
        line = raw.strip()
        if not line:
            continue
        if _PAGE_META_PATTERNS["article"].match(line) or _PAGE_META_PATTERNS["section"].match(line):
            headings.append(line[:160])
    return {
        "page": str(page_number),
        "article": article_match.group(1) if article_match else None,
        "section": section_match.group(0).strip() if section_match else None,
        "figure": figure_match.group(1) if figure_match else None,
        "table": table_match.group(1) if table_match else None,
        "reference": bool(re.search(r"\b(?:KAYNAKÇA|KAYNAKLAR|REFERANSLAR|KAYNAK\s+LİSTESİ)\b", text, re.IGNORECASE)),
        "headings": headings,
    }


class PageIntegrityError(ValueError):
    """Raised when extracted page count contradicts the PDF reader."""


@dataclass(frozen=True)
class ExtractionConfig:
    name: str = DEFAULT_EXTRACTION_CONFIG
    min_text_chars: int = MIN_USABLE_TEXT_CHARS
    fixed_ocr_engine: str = "tesseract"
    pdf_render_dpi: int = 144

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "min_text_chars": self.min_text_chars,
            "fixed_ocr_engine": self.fixed_ocr_engine,
            "pdf_render_dpi": self.pdf_render_dpi,
        }


@dataclass
class PageRecord:
    document_id: str
    page_number: int  # one-based physical PDF page
    text: str = ""
    text_source: str = "empty"  # text_layer | ocr | empty | unavailable
    ocr_required: bool = False
    ocr_applied: bool = False
    image_sha256: str | None = None
    image_path: str | None = None
    structure: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "page_number": self.page_number,
            "text": self.text,
            "text_source": self.text_source,
            "ocr_required": self.ocr_required,
            "ocr_applied": self.ocr_applied,
            "image_sha256": self.image_sha256,
            "image_path": self.image_path,
            "structure": self.structure,
        }


def split_pdf_text_output(full_text: str, physical_page_count: int | None = None) -> list[str]:
    """Split ``pdftotext``/form-feed output without dropping trailing blank pages.

    ``text.split("\\f")`` on a PDF with N pages normally yields N+1 parts where
    the final part is the empty separator artifact.  Only that artifact is
    removed.  If the physical page count is supplied it is authoritative:
    shorter text is padded with blank pages; longer text is an integrity error.
    """
    parts = full_text.split("\f")
    if parts and parts[-1] == "":
        parts.pop()
    if physical_page_count is None:
        return [p.strip() for p in parts]
    return reconcile_page_count(parts, physical_page_count)


def reconcile_page_count(pages: Iterable[str], physical_page_count: int) -> list[str]:
    if physical_page_count < 1:
        raise PageIntegrityError("physical_page_count must be >= 1")
    result = [p.strip() for p in pages]
    if len(result) > physical_page_count:
        raise PageIntegrityError(
            f"Extractor produced {len(result)} pages but PDF reader reports "
            f"{physical_page_count}; refusing silent truncation"
        )
    while len(result) < physical_page_count:
        result.append("")
    return result


def pdf_reader_page_count(pdf_path: str | Path) -> int:
    """Read physical page count with an installed PDF reader."""
    path = Path(pdf_path)
    try:
        import fitz  # type: ignore

        with fitz.open(path) as document:
            return int(document.page_count)
    except Exception:
        pass
    try:
        from PyPDF2 import PdfReader  # type: ignore

        return int(len(PdfReader(str(path)).pages))
    except Exception as error:  # pragma: no cover - environment problem
        raise PageIntegrityError(f"No PDF reader available for {path}: {error}") from error


def _extract_with_reader(pdf_path: Path) -> tuple[int, list[str]]:
    """Extract per-page text while preserving every physical page."""
    try:
        import fitz  # type: ignore

        with fitz.open(pdf_path) as document:
            page_count = int(document.page_count)
            texts = [page.get_text("text") or "" for page in document]
        return page_count, reconcile_page_count(texts, page_count)
    except PageIntegrityError:
        raise
    except Exception:
        pass
    try:
        from PyPDF2 import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        page_count = len(reader.pages)
        texts = []
        for page in reader.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                texts.append("")
        return page_count, reconcile_page_count(texts, page_count)
    except PageIntegrityError:
        raise
    except Exception as error:  # pragma: no cover
        raise PageIntegrityError(f"Could not extract pages from {pdf_path}: {error}") from error


def classify_page_text(text: str, min_text_chars: int = MIN_USABLE_TEXT_CHARS) -> dict[str, Any]:
    stripped = (text or "").strip()
    length = len(stripped)
    usable = length >= min_text_chars
    return {
        "chars": length,
        "usable": usable,
        "needs_ocr": not usable,
    }


def extract_pdf_pages(
    pdf_path: str | Path,
    document_id: str,
    config: ExtractionConfig | None = None,
    ocr_texts: dict[int, str] | None = None,
    page_images: dict[int, tuple[str, str]] | None = None,
) -> list[PageRecord]:
    """Extract all physical pages using a fixed extraction policy.

    Parameters
    ----------
    ocr_texts:
        Optional mapping page_number -> text from the fixed OCR engine.  Used
        only for pages whose text layer is below the usability threshold.
    page_images:
        Optional mapping page_number -> (path, sha256) of the rendered page
        image.  Visual methods must use this identical image.
    """
    config = config or ExtractionConfig()
    path = Path(pdf_path)
    page_count, texts = _extract_with_reader(path)
    records: list[PageRecord] = []
    for page_number in range(1, page_count + 1):
        raw = texts[page_number - 1]
        stats = classify_page_text(raw, config.min_text_chars)
        ocr_applied = False
        text_source = "text_layer" if stats["usable"] else "empty"
        text = raw.strip()
        if stats["needs_ocr"]:
            ocr_text = (ocr_texts or {}).get(page_number)
            if ocr_text is not None and ocr_text.strip():
                text = ocr_text.strip()
                text_source = "ocr"
                ocr_applied = True
            else:
                text_source = "unavailable" if not text else "text_layer"
        image_path, image_sha = (page_images or {}).get(page_number, (None, None))
        if image_sha is None and image_path is not None:
            image_sha = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
        records.append(
            PageRecord(
                document_id=document_id,
                page_number=page_number,
                text=text,
                text_source=text_source,
                ocr_required=stats["needs_ocr"],
                ocr_applied=ocr_applied,
                image_sha256=image_sha,
                image_path=image_path,
                structure=extract_page_metadata(page_number, text),
            )
        )
    return records


def build_common_page_representations(
    pages: list[PageRecord],
    physical_page_count: int | None = None,
) -> list[PageRecord]:
    """Validate one common representation per physical page.

    All systems receive the same text/OCR page representation; visual systems
    additionally receive the same page image.  Missing pages are never dropped.
    """
    if physical_page_count is not None and len(pages) != physical_page_count:
        raise PageIntegrityError(
            f"Expected {physical_page_count} common pages, found {len(pages)}"
        )
    expected = list(range(1, len(pages) + 1))
    actual = [page.page_number for page in pages]
    if actual != expected:
        raise PageIntegrityError(
            "Common pages must be a contiguous one-based physical sequence"
        )
    return pages


def page_text_statistics(pages: list[PageRecord], min_text_chars: int = MIN_USABLE_TEXT_CHARS) -> dict[str, Any]:
    char_counts = [len((page.text or "").strip()) for page in pages]
    zero = sum(1 for c in char_counts if c == 0)
    usable = sum(1 for c in char_counts if c >= min_text_chars)
    ordered = sorted(char_counts)
    median = ordered[len(ordered) // 2] if ordered else 0
    coverage = usable / len(pages) if pages else 0.0
    return {
        "page_count": len(pages),
        "text_page_count": usable,
        "pages_zero_text": zero,
        "min_chars": min(char_counts) if char_counts else 0,
        "median_chars": median,
        "max_chars": max(char_counts) if char_counts else 0,
        "usable_text_coverage": coverage,
        "ocr_required_pages": [page.page_number for page in pages if page.ocr_required],
    }
