"""Optional OCR/structure backends. Neural services must be on loopback."""

import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from .extraction import binary
from .pages import PageIntegrityError


@lru_cache(maxsize=1)
def _paddle():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang="tr",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        cpu_threads=4,
    )


@lru_cache(maxsize=1)
def _docling():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.datamodel.accelerator_options import (
        AcceleratorOptions,
        AcceleratorDevice,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(
            device=AcceleratorDevice.CPU, num_threads=4
        ),
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def docling_pages(path, start, end):
    result = _docling().convert(path, page_range=(start, end), raises_on_error=True)
    if str(result.status.value).lower() != "success" or set(
        result.document.pages
    ) != set(range(start, end + 1)):
        raise PageIntegrityError("Docling page coverage or conversion status mismatch")
    return {
        n: result.document.export_to_markdown(page_no=n) for n in range(start, end + 1)
    }


def _cli_page(engine, png):
    # Each call gets a single page. Never select a hosted inference service.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        page = root / "page.png"
        page.write_bytes(png)
        dest = root / "result"
        if engine == "oxr":
            cmd = [
                binary("somark"),
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--api-key",
                "dummy",
                "parse",
                str(page),
                "--formats",
                "md",
                "--out",
                str(dest),
            ]
        elif engine == "olmocr":
            cmd = [
                binary("olmocr"),
                str(dest),
                "--server",
                "http://127.0.0.1:8001/v1",
                "--model",
                "allenai/olmOCR-2-7B-1025-FP8",
                "--markdown",
                "--pdfs",
                str(page),
            ]
        else:
            raise ValueError(engine)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().endswith(("_API_KEY", "_PROXY"))
        }
        env["NO_PROXY"] = "127.0.0.1,localhost"
        subprocess.run(
            cmd,
            env=env,
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=600,
            check=True,
        )
        results = list(dest.rglob("*.md"))
        if len(results) != 1:
            raise PageIntegrityError(f"{engine}: expected a single Markdown artifact")
        return results[0].read_text("utf8")


def recognize(engine, pix):
    if engine == "paddleocr":
        import numpy as np

        image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        rows = list(_paddle().predict(image[:, :, ::-1].copy()))
        if len(rows) != 1:
            raise PageIntegrityError("PaddleOCR did not return exactly one page")
        return "\n".join(rows[0]["rec_texts"])
    return _cli_page(engine, pix.tobytes("png"))
