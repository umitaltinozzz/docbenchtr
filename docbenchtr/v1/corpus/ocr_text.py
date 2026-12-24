"""Normalize OCR output in a separate search view. Never rewrite input files."""

import re
import unicodedata
from html.parser import HTMLParser


class _Grid(HTMLParser):
    """Expand merged table cells, retaining empty slots and repeated headers."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.row = None
        self.cell = None
        self.pending = {}

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            if self.row is not None:
                self.handle_endtag("tr")
            self.row = {k: v for k, (v, _) in self.pending.items()}
            self.pending = {
                k: (v, n - 1) for k, (v, n) in self.pending.items() if n > 1
            }
        elif tag in ("td", "th"):
            if self.row is None:
                self.handle_starttag("tr", [])
            if self.cell is not None:
                self.handle_endtag("td")
            self.cell = []

            def span(name):
                value = dict(attrs).get(name) or "1"
                return (
                    max(1, min(int(value), 256))
                    if re.fullmatch("[0-9]{1,4}", value)
                    else 1
                )

            self.width, self.height = span("colspan"), span("rowspan")
        elif tag in ("br", "p", "table"):
            self.handle_data("\n")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        elif self.row is None:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            value = " ".join("".join(self.cell).split())
            start = 0
            while any(k in self.row for k in range(start, start + self.width)):
                start += 1
            for k in range(start, start + self.width):
                self.row[k] = value
                if self.height > 1:
                    self.pending[k] = value, self.height - 1
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.handle_endtag("td")
            self.parts.append(
                "\n"
                + " | ".join(
                    self.row.get(k, "") for k in range(max(self.row, default=-1) + 1)
                )
                + "\n"
            )
            self.row = None
        elif tag == "table":
            self.handle_endtag("tr")
            self.pending.clear()
            self.parts.append("\n")


def normalize_ocr(text):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    text = re.sub(
        r"\A---\nprimary_language:.*?\n---(?:\n|\Z)", "", text, count=1, flags=re.S
    )
    if re.search(r"<(?:table|tr|td|th)\b", text, re.I):
        parser = _Grid()
        parser.feed(text)
        parser.close()
        parser.handle_endtag("tr")
        text = "".join(parser.parts)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def search_copy(code, base, pdf_text):
    """Use the embedded text layer only for known broken font encodings."""
    if code == "M02" and ("\x0b" in pdf_text or "Đ" in base):
        return pdf_text.replace("\x0b", "N").replace("Đ", "İ"), "m02_font"
    if code in {"S01", "S02", "S04"}:
        if code == "S01":

            def ligatures(value):
                return value.replace("Ɵ", "ti").replace("ƫ", "tti")

            if "\ufffd" in base and pdf_text.strip() and "\ufffd" not in pdf_text:
                return ligatures(pdf_text), "pdf_text_layer"
            if ligatures(base) != base:
                return ligatures(base), "s01_ligature"
        table = str.maketrans("ðýþÐÝÞ", "ğışĞİŞ")
        if "\ufffd" in base and pdf_text.strip() and "\ufffd" not in pdf_text:
            return pdf_text.translate(
                table
            ) if code == "S04" else pdf_text, "pdf_text_layer"
        if code == "S04" and base.translate(table) != base:
            return base.translate(table), "s04_font"
    return base, "base"
