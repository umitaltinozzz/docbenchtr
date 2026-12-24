"""CPU-only tests for query, postprocessing and extraction axis variants."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbenchtr.v1.corpus.extraction import (
    EXTRACTION_ENGINES,
    ExtractionEngineUnavailable,
    extraction_engine_matrix,
    probe_extraction_engine,
)
from docbenchtr.v1.techniques.postprocessing import (
    POSTPROCESSING_VARIANTS,
    PostprocessingUnavailable,
    apply_postprocessing_variant,
)
from docbenchtr.v1.techniques.query_transform import (
    QUERY_VARIANTS,
    QueryVariantUnavailable,
    apply_query_variant,
)


def test_query_variants_require_llm_and_use_it_when_given():
    assert apply_query_variant("original", "kira artışı nedir?")["queries"] == ["kira artışı nedir?"]
    for variant in ("rewrite", "hyde", "multi_query", "decomposition"):
        with pytest.raises(QueryVariantUnavailable):
            apply_query_variant(variant, "soru")
    rewritten = apply_query_variant("rewrite", "soru", llm_fn=lambda prompt: "  yeni soru  ")
    assert rewritten["query"] == "yeni soru" and rewritten["queries"] == ["yeni soru"]
    hyde = apply_query_variant("hyde", "soru", llm_fn=lambda prompt: "varsayımsal pasaj")
    assert hyde["queries"] == ["soru"] and hyde["hypothetical_passage"] == "varsayımsal pasaj"
    multi = apply_query_variant(
        "multi_query", "soru", llm_fn=lambda prompt: "1. soru\n- başka soru\n2) üçüncü\nsoru"
    )
    assert multi["queries"] == ["soru", "başka soru", "üçüncü"]
    decomposed = apply_query_variant(
        "decomposition", "soru", llm_fn=lambda prompt: "alt bir\nalt iki"
    )
    assert decomposed["subqueries"] == ["alt bir", "alt iki"]
    with pytest.raises(QueryVariantUnavailable):
        apply_query_variant("rewrite", "soru", llm_fn=lambda prompt: "   ")
    with pytest.raises(ValueError):
        apply_query_variant("unknown", "soru")


def test_postprocessing_variants_are_explicit_about_missing_scorers():
    pages = {1: "Kira artışı yüzde 25 ile sınırlıdır.", 2: "Zamanaşımı on yıldır.", 3: "Kira artışı."}
    passthrough = apply_postprocessing_variant("none", "kira", [3, 1, 2])
    assert passthrough["ranked_pages"] == [3, 1, 2]
    with pytest.raises(PostprocessingUnavailable):
        apply_postprocessing_variant("cross_encoder_rerank", "kira", [1, 2], pages)
    reranked = apply_postprocessing_variant(
        "cross_encoder_rerank",
        "kira",
        [2, 1, 3],
        pages,
        score_fn=lambda query, text: 1.0 if "yüzde" in text else 0.0,
    )
    assert reranked["ranked_pages"] == [1, 2, 3]
    with pytest.raises(PostprocessingUnavailable):
        apply_postprocessing_variant("llm_rerank", "kira", [1, 2])
    ordered = apply_postprocessing_variant(
        "llm_rerank", "kira", [1, 2, 3], rank_fn=lambda query, pool: [3, 2, 2, 99]
    )
    assert ordered["ranked_pages"] == [3, 2]
    compressed = apply_postprocessing_variant(
        "context_compression", "kira artışı", [1], pages, max_chars_per_page=30
    )
    text = compressed["compressed_pages"][1]
    assert 0 < len(text) <= 30 and "Kira" in text
    with pytest.raises(ValueError):
        apply_postprocessing_variant("unknown", "kira", [1])


def test_extraction_engine_matrix_is_honest():
    matrix = extraction_engine_matrix()
    assert set(matrix["engines"]) == set(EXTRACTION_ENGINES)
    # A clean checkout has neither Xpdf nor Turkish traineddata installed.
    assert "pdftotext_ocr_base" in matrix["engines"]
    assert matrix["engines"]["pdftotext_ocr_base"]["note"]
    assert 0 <= matrix["available_count"] <= len(EXTRACTION_ENGINES)
    for engine, row in matrix["engines"].items():
        assert row["engine"] == engine
        assert row["available"] == (not row["missing_modules"] and not row["missing_binaries"])
    with pytest.raises(ValueError):
        probe_extraction_engine("unknown")
    with pytest.raises(ExtractionEngineUnavailable):
        from docbenchtr.v1.corpus.extraction import extract_document_with_engine

        extract_document_with_engine("missing.pdf", "doc", "olmocr")
