"""K2, K3: page boundaries, E5 512-token windows, RRF and node provenance."""
from __future__ import annotations

import math

import pytest

from docbenchtr.v1.chunking import (
    SimpleTokenizer,
    WindowError,
    assert_no_truncation,
    build_common_units,
    fused_ranking,
    leaf_scores_to_page_scores,
    resolve_node_source_pages,
    rrf_fuse,
    split_windows,
)
from docbenchtr.v1.corpus import PageRecord
from docbenchtr.v1.embed import (
    QueryTooLongError,
    e5_passage_windows,
    truncation_audit,
    validate_query_length,
)
from docbenchtr.v1.protocol import E5_MAX_TOKENS, E5_OVERLAP_FRACTION, PASSAGE_PREFIX


def test_k2_long_page_splits_with_full_coverage_and_last_sentence():
    tokenizer = SimpleTokenizer(special_tokens=2)
    text = " ".join(f"kelime{i}" for i in range(1200)) + " ZSONSATIR"
    windows = split_windows(
        tokenizer, text, prefix=PASSAGE_PREFIX, max_tokens=E5_MAX_TOKENS,
        overlap_fraction=E5_OVERLAP_FRACTION,
    )
    stats = assert_no_truncation(
        tokenizer, text, windows, prefix=PASSAGE_PREFIX, max_tokens=E5_MAX_TOKENS
    )
    assert len(windows) > 1
    assert stats["clipped_tokens"] == 0
    assert stats["uncovered_tokens"] == 0
    assert stats["last_token_covered"] is True
    assert all(w.token_count <= E5_MAX_TOKENS for w in windows)
    assert "ZSONSATIR" in windows[-1].text
    usable = E5_MAX_TOKENS - 1  # prefix "passage:" is one token
    assert windows[1].token_start == windows[0].token_end - math.floor(0.15 * usable)


def test_k2_page_boundaries_and_section_path_preserved():
    tokenizer = SimpleTokenizer(special_tokens=2)
    pages = [
        PageRecord("doc", 1, "MADDE 1 Başlangıç hükmü ilk sayfa " + "a" * 20),
        PageRecord("doc", 2, "BÖLÜM İKİ\nMADDE 2 İkinci sayfa " + "b" * 20),
        PageRecord("doc", 3, ""),  # blank page preserved, no chunks
    ]
    chunk_set = build_common_units(pages, tokenizer, max_tokens=40)
    assert all(unit.page_number in (1, 2) for unit in chunk_set.units)
    assert any(unit.section_path and "MADDE 2" in unit.section_path[-1] for unit in chunk_set.units)
    assert 3 in chunk_set.fixed_fallback_pages
    assert chunk_set.extraction_stats["uncovered_tokens"] == 0
    assert all(unit.token_count <= 40 for unit in chunk_set.units)
    # No chunk text contains tokens from both page 1 and page 2.
    for unit in chunk_set.units:
        assert not (unit.page_number == 1 and "İkinci sayfa" in unit.text)
        assert not (unit.page_number == 2 and "Başlangıç hükmü" in unit.text)


def test_k2_page_max_then_rrf_and_tie_break():
    chunk_set = build_common_units(
        [PageRecord("doc", 1, "bir iki üç"), PageRecord("doc", 2, "dört beş")],
        SimpleTokenizer(special_tokens=2),
    )
    pages = {unit.chunk_id: unit for unit in chunk_set.units}
    page_scores, _ = leaf_scores_to_page_scores(
        {next(cid for cid, u in pages.items() if u.page_number == 1): 0.2,
         next(cid for cid, u in pages.items() if u.page_number == 2): 0.7},
        chunk_set.units,
    )
    assert page_scores == {1: 0.2, 2: 0.7}
    fused, info = rrf_fuse([[1, 2], [2, 1]], k=60)
    # Both pages have equal fused score; smaller physical page first.
    assert [page for page, _ in fused] == [1, 2]
    assert info["tie_rate"] == 1.0
    assert info["tie_break"] == "smaller_physical_page_first"
    # Missing ranks are not filled: only channel pages appear.
    ranking, info2 = fused_ranking([[3]], max_results=10)
    assert ranking == [3]
    assert info2["returned_count"] == 1


def test_k2_wide_node_range_is_not_auto_scored_as_leaves():
    leaf_to_page = {"leaf1": 5, "leaf2": 9}
    node = {"source_leaf_ids": ["leaf1", "leaf2"], "start_page": 1, "end_page": 100}
    resolved = resolve_node_source_pages(node, leaf_to_page)
    assert resolved["method"] == "source_leaves"
    assert resolved["pages"] == [5, 9]
    range_only = resolve_node_source_pages({"start_page": 3, "end_page": 7}, leaf_to_page)
    assert range_only["method"] == "range_expansion"
    assert range_only["expansion_width"] == 5
    assert range_only["pages"] == [3, 4, 5, 6, 7]
    with pytest.raises(KeyError):
        resolve_node_source_pages({"source_leaf_ids": ["unknown"]}, leaf_to_page)
    with pytest.raises(ValueError):
        resolve_node_source_pages({}, leaf_to_page)


def test_k3_e5_windows_cover_last_line_and_zero_truncation():
    tokenizer = SimpleTokenizer(special_tokens=2)
    text = "\n".join(f"satır {i} " + "kelime " * 15 for i in range(60)) + "\nSON SATIR KANIT"
    windows, stats = e5_passage_windows(tokenizer, text)
    assert stats["window_count"] > 1
    assert stats["clipped_tokens"] == 0
    assert stats["uncovered_tokens"] == 0
    assert stats["last_token_covered"] is True
    assert "SON SATIR KANIT" in windows[-1].text
    assert all(w.token_count <= E5_MAX_TOKENS for w in windows)
    audit = truncation_audit(tokenizer, [text])
    assert audit["clipped_tokens"] == 0
    assert audit["uncovered_tokens"] == 0
    assert audit["last_token_covered_all"] is True
    assert audit["texts_over_limit"] == 1


def test_k3_query_prefix_counted_and_overlong_query_rejected():
    tokenizer = SimpleTokenizer(special_tokens=2)
    assert validate_query_length(tokenizer, "kısa soru") == 2 + 3  # special + query: + 2 words
    long_query = " ".join(f"q{i}" for i in range(600))
    with pytest.raises(QueryTooLongError):
        validate_query_length(tokenizer, long_query)


def test_k3_prefix_that_exceeds_budget_fails_not_truncates():
    tokenizer = SimpleTokenizer(special_tokens=2)
    with pytest.raises(WindowError):
        split_windows(tokenizer, "bir iki", prefix="passage: " * 30, max_tokens=10)
    assert assert_no_truncation(tokenizer, "", [], prefix=PASSAGE_PREFIX)["uncovered_tokens"] == 0


def test_k3_real_e5_v0_audit_matches_measured_reference():
    import json
    from pathlib import Path

    report = json.loads(
        (Path(__file__).resolve().parents[2] / "data" / "v1" / "reports" / "e5_truncation_audit.json")
        .read_text(encoding="utf-8")
    )
    assert report["measurement"] is True
    assert report["pages"] == 500
    assert report["pages_over_512"] == 389
    assert report["median_full_tokens"] == 620.0
    assert report["max_full_tokens"] == 1154
    assert report["over_limit_token_share"] == pytest.approx(0.20010, abs=0.0001)
    audit = report["window_audit"]
    assert audit["clipped_tokens"] == 0
    assert audit["uncovered_tokens"] == 0
    assert audit["last_token_covered_all"] is True


def test_k1_v0_group_regression_is_equivalent_on_original_gold():
    import json
    from pathlib import Path

    report = json.loads(
        (Path(__file__).resolve().parents[2] / "data" / "v1" / "reports" / "v0_group_regression.json")
        .read_text(encoding="utf-8")
    )
    assert report["measurement"] is True
    assert report["compared_rows"] == 252
    assert report["max_abs_difference_v0_vs_v1_original"] == 0.0
    assert report["equivalence_original"] is True
