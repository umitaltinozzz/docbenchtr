import pytest
from pathlib import Path


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v1"))
    import external_ocr_check

    return external_ocr_check


def test_numeric_coverage(module):
    assert module.numeric_counts("12 12 5,3 5.5", "12 5.3 5.5 5.5") == (2, 4)
    assert module.numeric_counts("madde yok", "123") == (0, 0)
    assert module.plain("<table><td>100</td><td>TL</td></table>") == "100 TL"


def test_sample_document_separation(module):
    rows = [
        dict(kategori=c, id=c + str(i), belge=str(i // 2))
        for c in module.CATS
        for i in range(36)
    ]
    out = list(module.select(rows))
    assert len({r["belge"] for r in out}) == 16
    assert out == list(module.select(rows[::-1]))
    with pytest.raises(ValueError):
        list(module.select(rows[:8]))
