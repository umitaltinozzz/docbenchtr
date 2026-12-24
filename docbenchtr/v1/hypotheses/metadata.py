"""Objective metadata for the seven Nov-2026 midterm hypotheses.

All thresholds are fixed *before* seeing experiment results and are versioned.
Auto-derived values are deterministic suggestions; blind annotators provide
independent labels during annotation.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from ..chunking.structure import detect_headings
from ..protocol import MIN_USABLE_TEXT_CHARS
from ..questions.filters import content_overlap, direct_location_reference

QUESTION_METADATA_VERSION = "question-metadata-v1"
DOCUMENT_FEATURES_VERSION = "document-features-v1"

# Fixed decision/feature thresholds (do not tune on results).
PARAPHRASE_OVERLAP_LOW = 0.70       # raw overlap > 0.70 -> level 0 (surface)
PARAPHRASE_OVERLAP_MEDIUM = 0.35    # raw overlap >= 0.35 -> level 1; else 2
WEAK_HEADING_COVERAGE = 0.20
STRONG_HEADING_QUALITY_SCORE = 0.65
WEAK_HEADING_QUALITY_SCORE = 0.30
HEADING_DENSITY_SATURATION = 2.0
STRUCTURAL_LOW_SCORE = 0.35
STRUCTURAL_HIGH_SCORE = 0.65
ARTICLE_REFERENCE_RE = re.compile(
    r"\b(?:madde|m\.)\s*\d+[a-z]?|\b\d{1,4}[a-z]?\.\s*madde(?:si|yi|ye|de|den|ler)?\b",
    re.IGNORECASE,
)
MONTH_RE = re.compile(
    r"\b(?:ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)\b",
    re.IGNORECASE,
)
DATE_PATTERNS = (
    re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b"),
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(r"\b(?:19|20)\d{2}\s*[-–/]\s*(?:19|20)?\d{2,4}\b"),
    re.compile(
        r"\b\d{1,2}\s+(?:ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)\s+(?:19|20)\d{2}\b",
        re.IGNORECASE,
    ),
)
MULTI_STEP_CUES = re.compile(
    r"\b(karşılaştır\w*|fark\w*|toplam\w*|hesap\w*|oran\w*|yüzde\w*|artış\w*|azalış\w*|sırasıyla|birlikte|önce\w*|sonra\w*)\b",
    re.IGNORECASE,
)
PROPER_NAME_LEXICON = (
    "Türkiye", "Türk", "Cumhuriyet", "TBMM", "TCMB", "YÖK", "YÖKAK", "MEB",
    "DSÖ", "WHO", "BTK", "TEİAŞ", "TÜİK", "ASELSAN", "BDDK", "SPK", "İTÜ",
    "İstanbul", "Ankara", "İzmir", "Kütahya", "TBMM", "Sağlık Bakanlığı",
    "Tarım ve Orman Bakanlığı", "Enerji Bakanlığı", "Adalet Bakanlığı",
)
_PROPER_TOKEN_RE = re.compile(r"^[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}(?:['’][a-zçğıöşü]+)?")
_ACRONYM_RE = re.compile(r"^[A-ZÇĞİÖŞÜ]{2,}\d*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+")
_TABLE_NUMERIC_RE = re.compile(r"\d+[.,]?\d*")
_FORMULA_RE = re.compile(r"[=√∑∫≤≥±×÷]")
_COLUMN_SPLIT_RE = re.compile(r"\s{3,}")


def _proper_names(text: str) -> list[str]:
    found: list[str] = []
    lowered_lexicon = {term.casefold(): term for term in PROPER_NAME_LEXICON}
    for term in PROPER_NAME_LEXICON:
        if term.casefold() in text.casefold():
            token = term
            if token not in found:
                found.append(token)
    for sentence in _SENTENCE_SPLIT_RE.split(text or ""):
        tokens = re.findall(r"[^\s,;:!?()\[\]{}\"'“”]+", sentence)
        for index, token in enumerate(tokens):
            cleaned = token.strip(".,;:!?()[]{}\"'“”")
            if not cleaned:
                continue
            if _ACRONYM_RE.match(cleaned):
                if cleaned not in found:
                    found.append(cleaned)
                continue
            if index == 0:
                # First word of a sentence only counts if it has an apostrophe
                # proper-name suffix or is already in the lexicon.
                if "'" in cleaned or "’" in cleaned or cleaned.casefold() in lowered_lexicon:
                    if cleaned not in found:
                        found.append(cleaned)
                continue
            if _PROPER_TOKEN_RE.match(cleaned) and cleaned.casefold() not in lowered_lexicon:
                if cleaned not in found:
                    found.append(cleaned)
    return found


def _date_terms(text: str) -> list[str]:
    terms: list[str] = []
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text or ""):
            term = match.group(0)
            if term not in terms:
                terms.append(term)
    return terms


def _article_terms(text: str) -> list[str]:
    terms: list[str] = []
    direct = direct_location_reference(text or "")
    if direct:
        terms.append(direct)
    for match in ARTICLE_REFERENCE_RE.finditer(text or ""):
        term = match.group(0)
        if term not in terms:
            terms.append(term)
    return terms


def _evidence_text_from_record(record: Mapping[str, Any]) -> str:
    quotes = [
        str(span.get("quote") or "")
        for span in (record.get("evidence_spans") or [])
        if isinstance(span, Mapping)
    ]
    return " ".join(q for q in quotes if q)


def derive_question_metadata(
    record: Mapping[str, Any],
    *,
    evidence_text: str | None = None,
    source: str = "auto_v1",
) -> dict[str, Any]:
    """Deterministic auto metadata for a question record.

    Does not mutate ``record``.  Missing evidence text falls back to quote
    spans; if overlap is still undefined the paraphrase level is explicitly
    marked ``None``/undefined with reason rather than guessed silently.
    """
    question = str(record.get("question") or record.get("original_question") or "")
    proper = _proper_names(question)
    dates = _date_terms(question)
    article = _article_terms(question)
    tags = set(record.get("tags") or [])
    if article and "control_direct_location" in tags:
        evaluation_group = "control_direct_location"
    elif article:
        evaluation_group = "main_rejected_direct_location"
    else:
        evaluation_group = "main"
    ev_text = evidence_text if evidence_text is not None else _evidence_text_from_record(record)
    overlap = content_overlap(question, ev_text) if ev_text.strip() else {
        "raw": None, "stemmed": None, "content_word_count": 0,
    }
    raw = overlap.get("raw")
    if raw is None:
        paraphrase_level = None
        paraphrase_reason = "undefined_overlap_no_evidence_text"
    elif raw > PARAPHRASE_OVERLAP_LOW:
        paraphrase_level = 0
        paraphrase_reason = "raw_overlap_above_0.70"
    elif raw >= PARAPHRASE_OVERLAP_MEDIUM:
        paraphrase_level = 1
        paraphrase_reason = "raw_overlap_between_0.35_and_0.70"
    else:
        paraphrase_level = 2
        paraphrase_reason = "raw_overlap_below_0.35"
    groups = record.get("evidence_groups") or []
    group_count = len(groups) if isinstance(groups, list) else 0
    cues = sorted({m.group(0).casefold() for m in MULTI_STEP_CUES.finditer(question)})
    question_type = str(record.get("question_type") or "")
    requires_multi_step = bool(
        question_type == "cross_section"
        or group_count >= 2
        or bool(cues and question_type not in ("unanswerable",))
    )
    reasoning_steps = max(1, group_count)
    if question_type == "cross_section":
        reasoning_steps = max(reasoning_steps, 2)
    if cues:
        reasoning_steps = max(reasoning_steps, 2)
    requires_multi_step = bool(requires_multi_step or reasoning_steps >= 2)
    return {
        "metadata_version": QUESTION_METADATA_VERSION,
        "source": source,
        "has_proper_name": bool(proper),
        "proper_name_terms": proper,
        "has_date": bool(dates),
        "date_terms": dates,
        "has_article_number": bool(article),
        "article_number_terms": article,
        "evaluation_group": evaluation_group,
        "paraphrase_level": paraphrase_level,
        "paraphrase_level_reason": paraphrase_reason,
        "overlap_raw_auto": raw,
        "overlap_stemmed_auto": overlap.get("stemmed"),
        "requires_multi_step": requires_multi_step,
        "reasoning_steps": int(reasoning_steps),
        "multi_step_cues": cues,
    }


def enrich_question_record(record: Mapping[str, Any], *, source: str = "retroactive_auto_v1") -> dict[str, Any]:
    """Return a copy with metadata added; preserves original fields/history."""
    enriched = dict(record)
    metadata = dict(record.get("metadata") or {}) if isinstance(record.get("metadata"), Mapping) else {}
    derived = derive_question_metadata(record, source=source)
    # Keep any existing annotator labels; fill only missing auto fields.
    merged = {**derived, **metadata}
    merged.setdefault("metadata_version", QUESTION_METADATA_VERSION)
    enriched["metadata"] = merged
    if "evaluation_group" not in enriched:
        enriched["evaluation_group"] = merged.get("evaluation_group", "main")
    return enriched


def _table_like_page(text: str) -> bool:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return False
    numeric = sum(1 for line in lines if len(_TABLE_NUMERIC_RE.findall(line)) >= 2)
    columns = sum(1 for line in lines if len(_COLUMN_SPLIT_RE.split(line.strip())) >= 3)
    return numeric >= max(3, len(lines) * 0.15) or columns >= max(3, len(lines) * 0.15)


def _formula_like_page(text: str) -> bool:
    for line in (text or "").splitlines():
        if _FORMULA_RE.search(line) and any(ch.isdigit() for ch in line):
            return True
    return False


def _heading_family(heading: str) -> str:
    upper = heading.upper()
    if any(word in upper for word in ("BÖLÜM", "KISIM", "KİTAP", "ALT BÖLÜM")):
        return "bolum"
    if "MADDE" in upper or "GEÇİCİ MADDE" in upper or "EK MADDE" in upper:
        return "madde"
    if re.match(r"^\d+(?:\.\d+)*", heading.strip()):
        return "numbered"
    return "uppercase_title"


def compute_document_features(
    document_id: str,
    pages: Sequence[str],
    *,
    extracted_with: str = "unknown",
) -> dict[str, Any]:
    """Objective document length, heading/hierarchy quality and structure metrics."""
    page_count = len(pages)
    if page_count == 0:
        raise ValueError("Document has no physical pages")
    heading_lines = 0
    pages_with_headings = 0
    families: set[str] = set()
    table_pages = 0
    formula_pages = 0
    empty_pages = 0
    scan_pages = 0
    for text in pages:
        stripped = (text or "").strip()
        if not stripped:
            empty_pages += 1
        if len(stripped) < MIN_USABLE_TEXT_CHARS:
            scan_pages += 1
        headings = detect_headings(text or "")
        if headings:
            pages_with_headings += 1
            heading_lines += len(headings)
            for _, heading in headings:
                families.add(_heading_family(heading))
        if _table_like_page(text or ""):
            table_pages += 1
        if _formula_like_page(text or ""):
            formula_pages += 1
    heading_coverage = pages_with_headings / page_count
    heading_density = heading_lines / page_count
    hierarchy_depth = len(families)
    heading_quality_score = (
        0.5 * min(1.0, heading_coverage / 0.8)
        + 0.3 * min(1.0, heading_density / HEADING_DENSITY_SATURATION)
        + 0.2 * min(1.0, hierarchy_depth / 3.0)
    )
    if heading_quality_score < WEAK_HEADING_QUALITY_SCORE or heading_coverage < WEAK_HEADING_COVERAGE:
        heading_quality_class = "weak"
    elif heading_quality_score >= STRONG_HEADING_QUALITY_SCORE:
        heading_quality_class = "strong"
    else:
        heading_quality_class = "medium"
    table_ratio = table_pages / page_count
    formula_ratio = formula_pages / page_count
    scan_ratio = scan_pages / page_count
    empty_ratio = empty_pages / page_count
    structural_complexity_score = (
        0.35 * min(1.0, table_ratio / 0.25)
        + 0.25 * min(1.0, formula_ratio / 0.15)
        + 0.20 * min(1.0, heading_density / HEADING_DENSITY_SATURATION)
        + 0.20 * scan_ratio
    )
    if structural_complexity_score < STRUCTURAL_LOW_SCORE:
        structural_complexity_class = "low"
    elif structural_complexity_score >= STRUCTURAL_HIGH_SCORE:
        structural_complexity_class = "high"
    else:
        structural_complexity_class = "medium"
    if page_count < 50:
        length_bucket = "<50"
    elif page_count <= 200:
        length_bucket = "50-200"
    else:
        length_bucket = ">200"
    return {
        "metadata_version": DOCUMENT_FEATURES_VERSION,
        "document_id": document_id,
        "extracted_with": extracted_with,
        "pdf_page_count": page_count,
        "length_bucket": length_bucket,
        "heading_pages": pages_with_headings,
        "heading_lines": heading_lines,
        "heading_coverage": heading_coverage,
        "heading_density_per_page": heading_density,
        "hierarchy_depth": hierarchy_depth,
        "heading_families": sorted(families),
        "heading_quality_score": heading_quality_score,
        "heading_quality_class": heading_quality_class,
        "table_like_pages": table_pages,
        "table_like_ratio": table_ratio,
        "formula_like_pages": formula_pages,
        "formula_like_ratio": formula_ratio,
        "empty_pages": empty_pages,
        "empty_page_ratio": empty_ratio,
        "scan_like_pages": scan_pages,
        "scan_like_ratio": scan_ratio,
        "structural_complexity_score": structural_complexity_score,
        "structural_complexity_class": structural_complexity_class,
        "thresholds": {
            "weak_heading_coverage": WEAK_HEADING_COVERAGE,
            "weak_heading_quality_score": WEAK_HEADING_QUALITY_SCORE,
            "strong_heading_quality_score": STRONG_HEADING_QUALITY_SCORE,
            "structural_low_score": STRUCTURAL_LOW_SCORE,
            "structural_high_score": STRUCTURAL_HIGH_SCORE,
            "paraphrase_overlap_low": PARAPHRASE_OVERLAP_LOW,
            "paraphrase_overlap_medium": PARAPHRASE_OVERLAP_MEDIUM,
        },
    }
