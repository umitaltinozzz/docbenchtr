"""Physical page extraction without hosted inference or silent reader substitution."""

from __future__ import annotations
import hashlib
import importlib.util
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from ..protocol import (
    EXTRACTION_CONFIGS,
    OCR_ENGINE_OPTIONS,
    SUPPLEMENTARY_EXTRACTION_CONFIGS,
)
from .pages import (
    ExtractionConfig,
    PageIntegrityError,
    PageRecord,
    extract_page_metadata,
)

ROOT = Path(__file__).resolve().parents[3]
OCR_ONLY = OCR_ENGINE_OPTIONS
BASE = "pdftotext_ocr_base"
EXTRACTION_ENGINES = (*EXTRACTION_CONFIGS, *SUPPLEMENTARY_EXTRACTION_CONFIGS)


class ExtractionEngineUnavailable(RuntimeError):
    pass


def binary(name):
    if name == "pdftotext":
        git = (
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Git/mingw64/bin/pdftotext.exe"
        )
        return (
            os.getenv("DOCBENCHTR_PDFTOTEXT")
            or shutil.which(name)
            or (str(git) if git.is_file() else None)
        )
    return shutil.which(name)


def tessdata():
    return Path(
        os.environ.get("DOCBENCHTR_TESSDATA", ROOT / "models/tessdata")
    ).resolve()


def jar():
    return Path(
        os.environ.get("DOCBENCHTR_TIKA_JAR", ROOT / "models/tika-app.jar")
    ).resolve()


def probe_extraction_engine(engine):
    if engine not in EXTRACTION_ENGINES:
        raise ValueError(f"unknown_extraction_engine:{engine}")
    modules = ["fitz"] + {
        "docling": ["docling"],
        "paddleocr": ["paddleocr", "paddle", "numpy"],
    }.get(engine, [])
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    tools = {
        BASE: ["pdftotext"],
        "tika": ["java"],
        "olmocr": ["olmocr"],
        "oxr": ["somark"],
    }.get(engine, [])
    binaries = [k for k in tools if not binary(k) or not Path(binary(k)).is_file()]
    if engine == "tika" and not jar().is_file():
        binaries.append("tika-app.jar")
    if engine in (BASE, "tesseract") and not (tessdata() / "tur.traineddata").is_file():
        binaries.append("tur.traineddata")
    return dict(
        engine=engine,
        available=not missing and not binaries,
        missing_modules=missing,
        missing_binaries=binaries,
        note="pdftotext -layout + Turkish Tesseract"
        if engine == BASE
        else "Local dependencies only. No model or server test.",
    )


def extraction_engine_matrix():
    rows = {e: probe_extraction_engine(e) for e in EXTRACTION_ENGINES}
    return {
        "engines": rows,
        "available_count": sum(x["available"] for x in rows.values()),
    }


def _text_pages(path, engine, count):
    if engine == BASE:
        cmd = [binary("pdftotext"), "-enc", "UTF-8", "-layout", str(path), "-"]
    else:
        cmd = [
            binary("java"),
            "-Xmx1024m",
            "-XX:ActiveProcessorCount=2",
            "-Dfile.encoding=UTF-8",
            "-jar",
            str(jar()),
            "--config=" + str(Path(__file__).with_name("tika.xml").resolve()),
            "-x",
            str(path),
        ]
    data = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=600, check=True
    ).stdout
    if engine == BASE:
        pages = data.decode("utf8").split("\f")
        if len(pages) == count + 1 and not pages[-1].strip():
            pages.pop()
    else:
        root = ET.fromstring(data)
        pages = [
            " ".join(node.itertext())
            for node in root.findall("./{*}body/{*}div")
            if node.get("class") == "page"
        ]
    if len(pages) != count:
        raise PageIntegrityError(f"{engine} returned {len(pages)} pages for {count}")
    return dict(enumerate(pages, 1))


def _tika_batched(doc, size):
    import fitz

    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for first in range(0, len(doc), size):
            last = min(first + size, len(doc))
            path = Path(tmp) / f"pages-{first + 1}-{last}.pdf"
            with fitz.open() as subset:
                subset.insert_pdf(doc, from_page=first, to_page=last - 1, links=False)
                subset.save(path)
            batch = _text_pages(path, "tika", last - first)
            rows.update({first + k: v for k, v in batch.items()})
    return rows


def extract_document_with_engine(
    pdf_path: str | Path,
    document_id: str,
    engine: str,
    *,
    config: ExtractionConfig | None = None,
    ocr_texts: dict[int, str] | None = None,
    page_images: dict[int, tuple[str, str]] | None = None,
    page_numbers: list[int] | None = None,
    tika_batch_size: int = 0,
) -> list[PageRecord]:
    status = probe_extraction_engine(engine)
    if not status["available"]:
        raise ExtractionEngineUnavailable(
            f"{engine}: {status['missing_modules']} {status['missing_binaries']}"
        )
    import fitz

    path = Path(pdf_path).resolve(strict=True)
    cfg = config or ExtractionConfig()
    if cfg.pdf_render_dpi < 1 or cfg.min_text_chars < 1:
        raise ValueError("invalid extraction settings")
    if engine == BASE and cfg.fixed_ocr_engine != "tesseract":
        raise ValueError("base requires tesseract")
    if ocr_texts is not None and engine != BASE:
        raise ValueError("OCR override only valid for base")
    records = []
    with fitz.open(path) as doc:
        numbers = list(range(1, len(doc) + 1)) if page_numbers is None else page_numbers
        if (
            not numbers
            or numbers != sorted(set(numbers))
            or any(type(n) is not int or not 1 <= n <= len(doc) for n in numbers)
        ):
            raise PageIntegrityError(
                "Expected distinct ascending physical page numbers"
            )
        raw = {}
        if engine == "tika" and tika_batch_size > 0:
            raw = _tika_batched(doc, tika_batch_size)
        elif engine in (BASE, "tika"):
            raw = _text_pages(path, engine, len(doc))
        if engine == "docling":
            from .model_extraction import docling_pages

            raw = docling_pages(path, numbers[0], numbers[-1])
        for n in numbers:
            text = raw.get(n, "").strip()
            required = len(text) < cfg.min_text_chars
            use = engine in OCR_ONLY or (engine == BASE and required)
            source = "text_layer" if text else "empty"
            if use:
                if ocr_texts is not None and n in ocr_texts:
                    value = ocr_texts[n]
                elif engine in (BASE, "tesseract"):
                    value = (
                        doc[n - 1]
                        .get_textpage_ocr(
                            language="tur",
                            dpi=cfg.pdf_render_dpi,
                            full=True,
                            tessdata=str(tessdata()),
                        )
                        .extractText()
                    )
                else:
                    from .model_extraction import recognize

                    value = recognize(
                        engine,
                        doc[n - 1].get_pixmap(dpi=cfg.pdf_render_dpi, alpha=False),
                    )
                if value.strip():
                    text, source = value.strip(), "ocr"
            image_path, digest = (page_images or {}).get(n, (None, None))
            if image_path and digest is None:
                digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
            records.append(
                PageRecord(
                    document_id=document_id,
                    page_number=n,
                    text=text,
                    text_source=source,
                    ocr_required=required,
                    ocr_applied=use,
                    image_sha256=digest,
                    image_path=image_path,
                    structure=extract_page_metadata(n, text),
                )
            )
    return records
