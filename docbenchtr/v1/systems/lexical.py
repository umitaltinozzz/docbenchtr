"""Lexical systems (registry IDs 1 and 2)."""
from __future__ import annotations

from typing import Mapping

from .classical import BM25Index, BM25System, tokenize_tr


class StemmedBM25System(BM25System):
    """BM25 with the fixed Turkish Snowball stemmer (system 2)."""

    def __init__(self, pages_by_document: Mapping[str, Mapping[int, str]]) -> None:
        super().__init__(pages_by_document, stem=True)
        self.name = "BM25 + Türkçe kökleme"

    def config(self) -> dict[str, object]:
        return {**self.index.config(), "stemmer": "snowball-turkish"}


__all__ = ["BM25Index", "BM25System", "StemmedBM25System", "tokenize_tr"]
