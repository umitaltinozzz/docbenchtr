"""RAG Rehberi (docs/rehber/) yapı denetimi: 28 konu, zorunlu bölümler, şekil ve sonuç yer tutucuları."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REHBER = ROOT / "docs" / "rehber"

FILES = [
    "01-rag-nedir.md",
    "02-embedding-ve-vektorlestirme.md",
    "03-indeksleme.md",
    "04-vektor-veritabani.md",
    "05-belge-isleme-pdf-tika-docling-ocr.md",
    "06-chunking.md",
    "07-metadata-ve-filtreleme.md",
    "08-sozcüksel-arama-bm25-kokleme-grep.md",
    "09-naive-rag.md",
    "10-hybrid-search-ve-rrf.md",
    "11-query-rewriting.md",
    "12-hyde.md",
    "13-multi-query-rag.md",
    "14-query-decomposition-ve-multi-hop.md",
    "15-reranking.md",
    "16-context-compression.md",
    "17-contextual-retrieval.md",
    "18-raptor.md",
    "19-pageindex-vektorless-rag.md",
    "20-graph-rag-graphrag-lightrag.md",
    "21-self-rag.md",
    "22-corrective-rag.md",
    "23-agentic-rag-ve-mcp.md",
    "24-rag-ajan-hafizasi.md",
    "25-gorsel-rag-colpali-coliwara-gemini.md",
    "26-uzun-baglam-ve-rag.md",
    "27-rag-sistemi-nasil-degerlendirilir.md",
    "28-uretim-tarzi-rag-mimarisi.md",
]

REQUIRED_SECTIONS = [
    "## Tek cümlelik tanım",
    "## Nasıl çalışır",
    "## Şekil talebi",
    "## Ne zaman işe yarar, ne zaman yaramaz",
    "## DocBenchTR'de sonucu",
    "## Kaynaklar",
]

# v1 leaderboard'unda doğrudan puanlanmayan konular.
UNMEASURED = {
    "24-rag-ajan-hafizasi.md",
    "28-uretim-tarzi-rag-mimarisi.md",
}


def _read(name: str) -> str:
    return (REHBER / name).read_text(encoding="utf-8")


def test_index_and_all_topic_files_exist():
    assert (REHBER / "README.md").is_file()
    readme = _read("README.md")
    for name in FILES:
        assert (REHBER / name).is_file(), f"eksik dosya: {name}"
        assert name in readme, f"README dizininde yok: {name}"
    actual = sorted(p.name for p in REHBER.glob("[0-9][0-9]-*.md"))
    assert actual == sorted(FILES)


@pytest.mark.parametrize("name", FILES)
def test_required_sections_in_order(name: str):
    text = _read(name)
    positions = []
    for section in REQUIRED_SECTIONS:
        assert section in text, f"{name}: bölüm yok: {section}"
        positions.append(text.index(section))
    assert positions == sorted(positions), f"{name}: bölüm sırası yanlış"
    assert "{{SONUÇ}}" in text, f"{name}: {{SONUÇ}} yer tutucusu yok"


@pytest.mark.parametrize("name", FILES)
def test_how_it_works_has_3_to_6_steps(name: str):
    text = _read(name)
    start = text.index("## Nasıl çalışır")
    end = text.index("## Şekil talebi")
    section = text[start:end]
    steps = re.findall(r"^\d+\.\s+\S", section, flags=re.MULTILINE)
    assert 3 <= len(steps) <= 6, f"{name}: {len(steps)} adım bulundu"


@pytest.mark.parametrize("name", FILES)
def test_figure_request_comment(name: str):
    text = _read(name)
    match = re.search(r"<!--\s*ŞEKİL:\s+(.+?)\s+—\s+(.+?)\s*-->", text, flags=re.DOTALL)
    assert match is not None, f"{name}: <!-- ŞEKİL: ... — ... --> yorumu yok"
    assert match.group(1).strip() and match.group(2).strip()
    # Şekil talebi, sonuç bölümünden önce gelmeli.
    assert text.index(match.group(0)) < text.index("## DocBenchTR'de sonucu")


@pytest.mark.parametrize("name", FILES)
def test_result_placeholder_is_inside_result_section(name: str):
    text = _read(name)
    result_start = text.index("## DocBenchTR'de sonucu")
    sources_start = text.index("## Kaynaklar")
    section = text[result_start:sources_start]
    assert "{{SONUÇ}}" in section, f"{name}: {{SONUÇ}} sonuç bölümünde değil"
    if name in UNMEASURED:
        assert "ölçülmüyor" in section.lower(), f"{name}: ölçülmüyor açıklaması yok"
    else:
        # Ölçülen her konu v1 sistem/eksen veya metrik bağlamını açıkça anmalı.
        lower = section.lower()
        assert any(
            key in lower
            for key in ("sistem", "eksen", "leaderboard", "ölçülür", "metrik")
        ), f"{name}: hangi sistem/eksenin ölçtüğü açıklanmamış"


@pytest.mark.parametrize("name", FILES)
def test_concise_word_count(name: str):
    words = re.findall(r"\w+", _read(name), flags=re.UNICODE)
    assert 200 <= len(words) <= 500, f"{name}: {len(words)} kelime"


def test_unmeasured_topics_are_explicit():
    for name in UNMEASURED:
        text = _read(name)
        assert "ölçülmüyor" in text.lower(), f"{name}: doğrudan ölçülmediği yazılmalı"


def test_adapted_methods_state_deviation():
    self_rag = _read("21-self-rag.md").lower()
    assert "self-rag-inspired" in self_rag
    assert "sapma" in self_rag or "uyarlama" in self_rag
    crag = _read("22-corrective-rag.md").lower()
    assert "crag-inspired" in crag
    assert "web araması" in crag and "sapma" in crag


def test_gemini_requires_external_cost_approval():
    text = _read("25-gorsel-rag-colpali-coliwara-gemini.md").lower()
    assert "gemini embedding 2" in text
    assert "onay" in text and "maliyet" in text
