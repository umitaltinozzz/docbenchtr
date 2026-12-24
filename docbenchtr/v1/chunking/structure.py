"""Structure-aware leaves with physical page boundaries preserved (K2)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..corpus.pages import PageRecord
from ..protocol import E5_MAX_TOKENS, E5_OVERLAP_FRACTION, PASSAGE_PREFIX
from .windows import TokenizerLike, split_windows_and_verify

HEADING_PATTERNS = (
    re.compile(r"^(BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCI|ONUNCU)\s+(BÖLÜM|KISIM|KİTAP)\b", re.IGNORECASE),
    re.compile(r"^(BÖLÜM|KISIM|ALT BÖLÜM|BAŞLIK|EK|GEÇİCİ MADDE|MADDE)\s+[0-9IVXLC]+\b", re.IGNORECASE),
    re.compile(r"^MADDE\s+\d+[A-Z]?\s*[-–—.:)]", re.IGNORECASE),
    re.compile(r"^\d+(?:\.\d+)*[.)]?\s+[A-ZÇĞİÖŞÜ][^\n]{2,110}$"),
    re.compile(r"^[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ\s,ÇĞİÖŞÜ\-]{4,90}$"),
)
ARTICLE_PATTERN = re.compile(r"^(MADDE\s+\d+[A-Z]?|GEÇİCİ MADDE\s+\d+)", re.IGNORECASE)


def _combine_patterns(patterns: tuple[re.Pattern[str], ...]) -> re.Pattern[str] | None:
    if not patterns:
        return None
    flags = patterns[0].flags
    return re.compile("|".join(f"(?:{pattern.pattern})" for pattern in patterns), flags)


_CI_PATTERNS = tuple(p for p in HEADING_PATTERNS if p.flags & re.IGNORECASE)
_CS_PATTERNS = tuple(p for p in HEADING_PATTERNS if not (p.flags & re.IGNORECASE))
_COMBINED_CI_RE = _combine_patterns(_CI_PATTERNS)
_COMBINED_CS_RE = _combine_patterns(_CS_PATTERNS)


@dataclass
class ChunkUnit:
    chunk_id: str
    document_id: str
    page_number: int
    text: str
    section_path: list[str] = field(default_factory=list)
    structure_based: bool = True
    window_index: int = 0
    token_count: int = 0
    token_start: int = 0
    token_end: int = 0
    leaf_id: str = ""
    provided_context_pages: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "text": self.text,
            "section_path": list(self.section_path),
            "structure_based": self.structure_based,
            "window_index": self.window_index,
            "token_count": self.token_count,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "leaf_id": self.leaf_id,
            "provided_context_pages": list(self.provided_context_pages),
        }


@dataclass
class ChunkSet:
    document_id: str
    units: list[ChunkUnit]
    structure_found: bool
    structure_page_ratio: float
    fixed_fallback_pages: list[int]
    extraction_stats: dict[str, Any] = field(default_factory=dict)

    def by_id(self) -> dict[str, ChunkUnit]:
        return {unit.chunk_id: unit for unit in self.units}


def detect_headings(text: str) -> list[tuple[int, str]]:
    """Return ``(line_index, heading)`` pairs detected in page text.

    Case-insensitive and case-sensitive patterns are combined into two regexes
    preserving each pattern's original flags (verified identical on 5,000
    synthetic pages by benchmarks/perf/verify_equivalence.py).
    """
    found: list[tuple[int, str]] = []
    ci_match = _COMBINED_CI_RE.match if _COMBINED_CI_RE is not None else None
    cs_match = _COMBINED_CS_RE.match if _COMBINED_CS_RE is not None else None
    for line_index, raw in enumerate((text or "").splitlines()):
        line = raw.strip()
        if not line or len(line) > 140:
            continue
        if (ci_match is not None and ci_match(line)) or (cs_match is not None and cs_match(line)):
            found.append((line_index, line))
    return found


def heading_density(pages: Sequence[PageRecord]) -> dict[str, Any]:
    """Heading density = detected heading lines / physical page count (S8)."""
    heading_count = sum(len(detect_headings(page.text)) for page in pages)
    page_count = len(pages)
    return {
        "heading_count": heading_count,
        "page_count": page_count,
        "heading_density": heading_count / page_count if page_count else None,
        "definition_version": "heading-density-v1",
        "definition": "detected heading lines / physical PDF pages",
    }


def _split_page_segments(text: str) -> tuple[list[tuple[list[str], str, bool]], list[str]]:
    """Split one page's text at heading lines.

    Returns ``(segments, headings)`` where each segment is
    ``(section_path_at_segment_start, text, starts_with_heading)``.
    """
    lines = (text or "").splitlines()
    headings = detect_headings(text)
    if not headings:
        stripped = (text or "").strip()
        return ([( [], stripped, False)] if stripped else []), []
    heading_count = len(headings)
    heading_pos = 0
    segments: list[tuple[list[str], str, bool]] = []
    current_path: list[str] = []
    buffer: list[str] = []
    buffer_path: list[str] = []
    starts_heading = False
    article_match = ARTICLE_PATTERN.match
    for idx, line in enumerate(lines):
        if heading_pos < heading_count and headings[heading_pos][0] == idx:
            if buffer:
                joined = "\n".join(buffer)
                if joined.strip():
                    segments.append((list(buffer_path), joined.strip(), starts_heading))
                buffer = []
            heading = headings[heading_pos][1]
            heading_pos += 1
            if article_match(heading) or not current_path:
                current_path = [heading]
            else:
                current_path = [*current_path, heading]
            current_path = current_path[-4:]
            buffer = [line]
            buffer_path = list(current_path)
            starts_heading = True
        else:
            if not buffer:
                buffer_path = list(current_path)
                starts_heading = False
            buffer.append(line)
    if buffer:
        joined = "\n".join(buffer)
        if joined.strip():
            segments.append((list(buffer_path), joined.strip(), starts_heading))
    return segments, [h for _, h in headings]


def build_common_units(
    pages: Sequence[PageRecord],
    tokenizer: TokenizerLike,
    *,
    document_id: str | None = None,
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = E5_OVERLAP_FRACTION,
    prefix: str = PASSAGE_PREFIX,
) -> ChunkSet:
    """Build common structure-aware leaves for all systems.

    Leaves never cross physical page boundaries.  The upper section path is
    preserved as metadata and included in the embedded text as a header line
    without exceeding the token limit.
    """
    if not pages:
        raise ValueError("pages must not be empty")
    doc_id = document_id or pages[0].document_id
    units: list[ChunkUnit] = []
    pages_with_structure = 0
    fixed_fallback_pages: list[int] = []
    total_windows = 0
    uncovered_total = 0
    overhead = tokenizer.count(prefix) - tokenizer.count("")
    for page in pages:
        segments, headings = _split_page_segments(page.text)
        structured = bool(headings)
        if structured:
            pages_with_structure += 1
        else:
            fixed_fallback_pages.append(page.page_number)
        if not segments:
            continue
        for segment_index, (path, segment_text, _starts_heading) in enumerate(segments):
            header = " > ".join(path)
            text_for_embedding = (
                f"{header}\n{segment_text}" if header and not segment_text.startswith(header) else segment_text
            )
            windows, stats = split_windows_and_verify(
                tokenizer,
                text_for_embedding,
                prefix=prefix,
                max_tokens=max_tokens,
                overlap_fraction=overlap_fraction,
                overhead=overhead,
            )
            uncovered_total += stats["uncovered_tokens"]
            for window_index, window in enumerate(windows):
                chunk_id = f"{doc_id}:p{page.page_number}:s{segment_index}:w{window_index}"
                units.append(
                    ChunkUnit(
                        chunk_id=chunk_id,
                        document_id=doc_id,
                        page_number=page.page_number,
                        text=window.text,
                        section_path=list(path),
                        structure_based=structured,
                        window_index=window_index,
                        token_count=window.token_count,
                        token_start=window.token_start,
                        token_end=window.token_end,
                        leaf_id=f"{doc_id}:p{page.page_number}:s{segment_index}",
                    )
                )
                total_windows += 1
    page_count = len(pages)
    stats = {
        "page_count": page_count,
        "pages_with_structure": pages_with_structure,
        "structure_page_ratio": pages_with_structure / page_count if page_count else 0.0,
        "fixed_fallback_pages": fixed_fallback_pages,
        "window_count": total_windows,
        "uncovered_tokens": uncovered_total,
        "max_tokens": max_tokens,
        "overlap_fraction": overlap_fraction,
        "prefix": prefix,
    }
    return ChunkSet(
        document_id=doc_id,
        units=units,
        structure_found=pages_with_structure > 0,
        structure_page_ratio=stats["structure_page_ratio"],
        fixed_fallback_pages=fixed_fallback_pages,
        extraction_stats=stats,
    )


def leaf_scores_to_page_scores(
    leaf_scores: dict[str, float],
    units: Iterable[ChunkUnit],
) -> tuple[dict[int, float], dict[str, Any]]:
    """Aggregate leaf scores to pages by maximum (K2).

    Every leaf is tied to its own physical page; no upper-node range is used.
    """
    page_scores: dict[int, float] = {}
    mapping = {unit.chunk_id: unit for unit in units}
    for chunk_id, score in leaf_scores.items():
        unit = mapping.get(chunk_id)
        if unit is None:
            raise KeyError(f"Unknown leaf/chunk id: {chunk_id}")
        if unit.page_number not in page_scores or score > page_scores[unit.page_number]:
            page_scores[unit.page_number] = float(score)
    return page_scores, {"matched_leaves": len(leaf_scores)}


def resolve_node_source_pages(
    node: dict[str, Any],
    leaf_to_page: dict[str, int],
    *,
    allow_range_expansion: bool = True,
) -> dict[str, Any]:
    """Resolve a tree/graph node to physical pages with provenance (K2, Ö21).

    When ``source_leaf_ids`` are present they are authoritative.  Range-only
    nodes record the expansion rule and width; callers decide whether to score
    the natural range output or an explicit sensitivity row.
    """
    leaf_ids = node.get("source_leaf_ids")
    if leaf_ids:
        missing = [leaf for leaf in leaf_ids if leaf not in leaf_to_page]
        if missing:
            raise KeyError(f"Unknown source leaf ids: {missing}")
        pages: list[int] = []
        for leaf in leaf_ids:
            page = int(leaf_to_page[leaf])
            if page not in pages:
                pages.append(page)
        return {
            "pages": pages,
            "method": "source_leaves",
            "expansion_rule": None,
            "expansion_width": len(pages),
            "source_leaf_ids": list(leaf_ids),
        }
    if "start_page" in node and "end_page" in node and allow_range_expansion:
        start, end = int(node["start_page"]), int(node["end_page"])
        if start < 1 or end < start:
            raise ValueError(f"Invalid node page range {start}..{end}")
        pages = list(range(start, end + 1))
        return {
            "pages": pages,
            "method": "range_expansion",
            "expansion_rule": "inclusive start_page..end_page in node order",
            "expansion_width": len(pages),
            "source_leaf_ids": [],
        }
    raise ValueError("Tree/graph node needs source_leaf_ids or an explicit page range")
