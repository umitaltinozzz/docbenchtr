import subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
from docbenchtr.v1.corpus import extraction as ex, model_extraction as model
from docbenchtr.v1.run.planning import build_experiment_plan


def pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "example.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((20, 50), "First page")
        doc.new_page()
        doc.new_page()
        doc.save(path)
    return path


def test_base_and_trailing_scan(tmp_path, monkeypatch):
    path = pdf(tmp_path)
    monkeypatch.setattr(ex, "probe_extraction_engine", lambda name: {"available": True})

    def run(cmd, **kwargs):
        assert "-layout" in cmd
        return SimpleNamespace(stdout=b"first " * 20 + b"\f\f\f")

    monkeypatch.setattr(ex.subprocess, "run", run)
    rows = ex.extract_document_with_engine(
        path, "a", ex.BASE, ocr_texts={1: "wrong", 2: "Madde 4", 3: ""}
    )
    assert [r.page_number for r in rows] == [1, 2, 3]
    assert rows[0].text.startswith("first") and not rows[0].ocr_applied
    assert rows[1].text == "Madde 4" and rows[1].text_source == "ocr"
    assert rows[2].text == "" and rows[2].ocr_applied
    with pytest.raises(ex.PageIntegrityError):
        ex.extract_document_with_engine(path, "a", ex.BASE, page_numbers=[3, 1])


@pytest.mark.parametrize(
    "engine,data",
    [
        (ex.BASE, b"short\f"),
        ("tika", b'<html><body><div class="page"/><div class="page"/></body></html>'),
    ],
)
def test_no_silent_padding_or_duplication(engine, data, monkeypatch):
    monkeypatch.setattr(
        ex.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=data)
    )
    with pytest.raises(ex.PageIntegrityError):
        ex._text_pages(Path("item.pdf"), engine, 3 if engine == ex.BASE else 1)


def test_tika_only_physical_pages(monkeypatch):
    data = b'<html xmlns="http://www.w3.org/1999/xhtml"><body><div class="page"><p>abc</p></div><div class="page"/></body></html>'
    monkeypatch.setattr(
        ex.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=data)
    )
    assert ex._text_pages(Path("a.pdf"), "tika", 2) == {1: "abc", 2: ""}


@pytest.mark.parametrize("engine", ["olmocr", "oxr"])
def test_single_page_only_local(monkeypatch, engine):
    monkeypatch.setattr(model, "binary", lambda x: x)

    def fake(args, **kw):
        assert any(str(x).startswith("http://127.0.0.1:") for x in args)
        assert (kw["cwd"] / "page.png").read_bytes() == b"png"
        out = kw["cwd"] / "result"
        out.mkdir()
        (out / "page.md").write_text("Türkçe", encoding="utf8")

    monkeypatch.setattr(subprocess, "run", fake)
    assert model._cli_page(engine, b"png") == "Türkçe"


def test_docling_preserves_physical_range(monkeypatch):
    doc = SimpleNamespace(
        pages={3: None}, export_to_markdown=lambda page_no: str(page_no)
    )
    result = SimpleNamespace(status=SimpleNamespace(value="success"), document=doc)
    monkeypatch.setattr(
        model, "_docling", lambda: SimpleNamespace(convert=lambda *a, **kw: result)
    )
    assert model.docling_pages("x", 3, 3) == {3: "3"}
    with pytest.raises(ex.PageIntegrityError):
        model.docling_pages("x", 1, 3)


def test_paddle_one_result(monkeypatch):
    pix = SimpleNamespace(width=1, height=1, samples=b"abc")
    monkeypatch.setattr(
        model,
        "_paddle",
        lambda: SimpleNamespace(predict=lambda im: [{"rec_texts": ["Satır", "iki"]}]),
    )
    assert model.recognize("paddleocr", pix) == "Satır\niki"


def test_oxr_side_study_keeps_cost_plan():
    plan = build_experiment_plan(test_questions=3)
    assert plan["axis_extra_jobs"] == 23 * 3
    assert plan["supplementary_extraction"][0]["config"]["extraction"] == "oxr"
    assert not plan["supplementary_extraction"][0]["included_in_primary_totals"]


def test_tika_batch_maps_to_original_page_numbers(tmp_path, monkeypatch):
    path = pdf(tmp_path)
    import fitz

    def extract(path, engine, count):
        with fitz.open(path) as d:
            assert len(d) == count
            return {i + 1: page.get_text().strip() for i, page in enumerate(d)}

    monkeypatch.setattr(ex, "_text_pages", extract)
    with fitz.open(path) as doc:
        assert ex._tika_batched(doc, 2) == {1: "First page", 2: "", 3: ""}


def test_preparation_quotas_and_no_pilot_leakage():
    from scripts.v1.prepare_production import quotas, candidates
    import json
    from docbenchtr.v1.protocol import FIELD_IDS

    sources = json.loads((ex.ROOT / "data/v1/sources.json").read_bytes())
    allocation = quotas(sources)
    assert len(allocation) == 20
    for field in FIELD_IDS:
        assert (
            sum(allocation[x["document_id"]] for x in sources if x["field"] == field)
            == 150
        )
    rows = [dict(page_number=n, text="" if n == 4 else "x") for n in range(1, 11)]
    sample = candidates(rows, {1, 2}, 19)
    assert sample == candidates(rows, {1, 2}, 19)
    assert sorted(sample) == [3, 5, 6, 7, 8, 9, 10]


def test_visible_input_keeps_physical_pages(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v1"))
    import visible_inputs as vis

    source = {"code": "A", "sha256": "pdf"}
    audit = dict(source, pages=2, white=[2])
    rows = [dict(page_number=i, text="table") for i in (1, 2)]
    monkeypatch.setattr(vis, "load_verified", lambda *_: rows)
    result = vis.visible_pages(source, "tika", audit)
    assert result[0]["text"] == "table"
    assert result[1]["text"] == "" and result[1]["page_number"] == 2
    assert result[1]["structure"]["table"] is None
    with pytest.raises(ValueError):
        vis.visible_pages(source, "tika", dict(audit, sha256="other"))
