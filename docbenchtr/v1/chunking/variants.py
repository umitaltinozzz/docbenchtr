"""CPU-testable chunking axis variants (7-axis worklist)."""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

from ..corpus.pages import PageRecord
from ..protocol import E5_MAX_TOKENS, E5_OVERLAP_FRACTION, PASSAGE_PREFIX
from .structure import ChunkSet, ChunkUnit, build_common_units
from .windows import TokenizerLike, split_windows_and_verify

CHUNKING_VARIANTS = ("structural", "page", "fixed_512_15", "semantic", "small_to_big")


def _chunk_set(document_id: str, units: list[ChunkUnit], variant: str, pages: Sequence[PageRecord], stats: dict[str, Any]) -> ChunkSet:
    return ChunkSet(
        document_id=document_id,
        units=units,
        structure_found=variant == "structural",
        structure_page_ratio=1.0 if variant == "structural" else 0.0,
        fixed_fallback_pages=[p.page_number for p in pages if not (p.text or "").strip()],
        extraction_stats={"variant": variant, "page_count": len(pages), **stats},
    )


def _page_units(pages: Sequence[PageRecord], tokenizer: TokenizerLike, document_id: str) -> list[ChunkUnit]:
    units: list[ChunkUnit] = []
    for page in pages:
        text = (page.text or "").strip()
        if not text:
            continue
        content_tokens = max(0, tokenizer.count(text) - tokenizer.count(""))
        chunk_id = f"{document_id}:p{page.page_number}:page"
        units.append(ChunkUnit(
            chunk_id=chunk_id,
            document_id=document_id,
            page_number=page.page_number,
            text=text,
            structure_based=False,
            window_index=0,
            token_count=tokenizer.count(text),
            token_start=0,
            token_end=content_tokens,
            leaf_id=chunk_id,
            provided_context_pages=[page.page_number],
        ))
    return units


def _fixed_units(
    pages: Sequence[PageRecord],
    tokenizer: TokenizerLike,
    document_id: str,
    *,
    max_tokens: int,
    overlap_fraction: float,
    prefix: str,
) -> tuple[list[ChunkUnit], dict[str, Any]]:
    units: list[ChunkUnit] = []
    total_uncovered = 0
    total_windows = 0
    for page in pages:
        text = page.text or ""
        if not text.strip():
            continue
        windows, stats = split_windows_and_verify(
            tokenizer, text, prefix=prefix, max_tokens=max_tokens,
            overlap_fraction=overlap_fraction,
        )
        total_uncovered += int(stats.get("uncovered_tokens") or 0)
        leaf_id = f"{document_id}:p{page.page_number}:fixed"
        for window_index, window in enumerate(windows):
            units.append(ChunkUnit(
                chunk_id=f"{document_id}:p{page.page_number}:w{window_index}",
                document_id=document_id,
                page_number=page.page_number,
                text=window.text,
                structure_based=False,
                window_index=window_index,
                token_count=window.token_count,
                token_start=window.token_start,
                token_end=window.token_end,
                leaf_id=leaf_id,
                provided_context_pages=[page.page_number],
            ))
            total_windows += 1
    return units, {
        "window_count": total_windows,
        "uncovered_tokens": total_uncovered,
        "max_tokens": max_tokens,
        "overlap_fraction": overlap_fraction,
    }


def _split_sentences(text: str) -> list[str]:
    chunks = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", text or "") if c.strip()]
    return chunks


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _semantic_units(
    pages: Sequence[PageRecord],
    tokenizer: TokenizerLike,
    document_id: str,
    *,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    max_tokens: int,
    threshold: float,
    prefix: str,
) -> list[ChunkUnit]:
    units: list[ChunkUnit] = []
    overhead = tokenizer.count(prefix) - tokenizer.count("")
    for page in pages:
        sentences = _split_sentences(page.text or "")
        if not sentences:
            continue
        vectors = [list(v) for v in embed_fn(sentences)]
        groups: list[list[int]] = []
        current: list[int] = [0]
        centroid = list(vectors[0])
        for index in range(1, len(sentences)):
            candidate_text = " ".join(sentences[i] for i in current + [index])
            fits = tokenizer.count(prefix + candidate_text) <= max_tokens
            sim = _cosine(centroid, vectors[index])
            if fits and sim >= threshold:
                current.append(index)
                dim = len(centroid)
                for d in range(dim):
                    centroid[d] = (centroid[d] * (len(current) - 1) + vectors[index][d]) / len(current)
            else:
                groups.append(current)
                current = [index]
                centroid = list(vectors[index])
        groups.append(current)
        leaf_id = f"{document_id}:p{page.page_number}:semantic"
        for group_index, group in enumerate(groups):
            text = " ".join(sentences[i] for i in group)
            units.append(ChunkUnit(
                chunk_id=f"{document_id}:p{page.page_number}:sem{group_index}",
                document_id=document_id,
                page_number=page.page_number,
                text=text,
                structure_based=False,
                window_index=group_index,
                token_count=tokenizer.count(prefix + text),
                token_start=0,
                token_end=max(1, tokenizer.count(text) - overhead) if text else 0,
                leaf_id=leaf_id,
                provided_context_pages=[page.page_number],
            ))
    return units


def build_chunks_for_variant(
    variant: str,
    pages: Sequence[PageRecord],
    tokenizer: TokenizerLike,
    *,
    document_id: str | None = None,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    semantic_threshold: float = 0.35,
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = 0.15,
    prefix: str = PASSAGE_PREFIX,
) -> ChunkSet:
    """Build chunks for one of the five chunking-axis variants."""
    if variant not in CHUNKING_VARIANTS:
        raise ValueError(f"unknown_chunking_variant:{variant}")
    if not pages:
        raise ValueError("pages must not be empty")
    doc_id = document_id or pages[0].document_id
    if variant == "structural":
        chunk_set = build_common_units(
            pages, tokenizer, document_id=doc_id, max_tokens=max_tokens,
            overlap_fraction=overlap_fraction, prefix=prefix,
        )
        chunk_set.extraction_stats["variant"] = "structural"
        return chunk_set
    if variant == "page":
        units = _page_units(pages, tokenizer, doc_id)
        return _chunk_set(doc_id, units, variant, pages, {"units": len(units)})
    if variant == "fixed_512_15":
        units, stats = _fixed_units(
            pages, tokenizer, doc_id, max_tokens=max_tokens,
            overlap_fraction=overlap_fraction, prefix=prefix,
        )
        return _chunk_set(doc_id, units, variant, pages, stats)
    if variant == "semantic":
        if embed_fn is None:
            raise ValueError("semantic chunking requires embed_fn")
        units = _semantic_units(
            pages, tokenizer, doc_id, embed_fn=embed_fn, max_tokens=max_tokens,
            threshold=semantic_threshold, prefix=prefix,
        )
        return _chunk_set(doc_id, units, variant, pages, {"units": len(units), "semantic_threshold": semantic_threshold})
    # small_to_big: structural leaves + parent page/section context provenance
    base = build_common_units(
        pages, tokenizer, document_id=doc_id, max_tokens=max_tokens,
        overlap_fraction=overlap_fraction, prefix=prefix,
    )
    pages_by_number = {p.page_number: (p.text or "") for p in pages}
    units = []
    for unit in base.units:
        # The provided upper context is the full physical page containing the leaf
        # (leaves never cross pages); record the leaf-to-parent mapping explicitly.
        context_pages = [unit.page_number]
        units.append(ChunkUnit(
            **{**unit.to_dict(), "text": unit.text, "section_path": list(unit.section_path),
               "provided_context_pages": context_pages}
        ))
    stats = {
        **base.extraction_stats,
        "parent_context_mode": "physical_page",
        "context_pages_available": sum(1 for u in units if pages_by_number.get(u.page_number)),
    }
    return ChunkSet(
        document_id=doc_id,
        units=units,
        structure_found=base.structure_found,
        structure_page_ratio=base.structure_page_ratio,
        fixed_fallback_pages=list(base.fixed_fallback_pages),
        extraction_stats={**stats, "variant": "small_to_big"},
    )


__all__ = ["CHUNKING_VARIANTS", "build_chunks_for_variant"]
