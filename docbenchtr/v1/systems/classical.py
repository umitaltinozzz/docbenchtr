"""Classical retrieval systems on the common page representation (Ö20, §5)."""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Callable, Mapping, Sequence

from ..chunking.fusion import rrf_fuse
from ..chunking.structure import ChunkUnit
from ..protocol import (
    MAX_RANKED_PAGES,
    MAX_RERANK_CANDIDATES,
    RRF_K,
)
from ..questions.filters import normalize_turkish, stem_turkish
from ..stores.numpy_store import NumpyExactStore
from .base import RetrievalRequest, SystemResult

BM25_K1 = 1.5
BM25_B = 0.75
TOKENIZER_VERSION = "tr-tokenize-v1"


def tokenize_tr(text: str, stem: bool = False) -> list[str]:
    tokens = normalize_turkish(text).split()
    if stem:
        return [stem_turkish(token) for token in tokens]
    return tokens


class BM25Index:
    """Inverted BM25 index with precomputed length norms (identical scores)."""

    def __init__(
        self,
        pages_by_document: Mapping[str, Mapping[int, str]],
        *,
        k1: float = BM25_K1,
        b: float = BM25_B,
        stem: bool = False,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.stem = stem
        self._docs: dict[str, dict[str, Any]] = {}
        self._legacy_views: dict[str, dict[str, Any]] | None = None
        for document_id, pages in pages_by_document.items():
            lengths: dict[int, int] = {}
            postings: dict[str, list[tuple[int, int]]] = {}
            df: Counter[str] = Counter()
            for page_number, text in pages.items():
                page = int(page_number)
                tokens = tokenize_tr(text, self.stem)
                counts = Counter(tokens)
                lengths[page] = len(tokens)
                df.update(counts.keys())
                for term, tf in counts.items():
                    postings.setdefault(term, []).append((page, tf))
            n_pages = len(pages)
            idf = {
                term: math.log(1.0 + (n_pages - freq + 0.5) / (freq + 0.5))
                for term, freq in df.items()
            }
            avg_length = (sum(lengths.values()) / n_pages) if n_pages else 0.0
            if avg_length:
                length_norm = {
                    page: k1 * (1 - b + b * (length / avg_length))
                    for page, length in lengths.items()
                }
            else:
                length_norm = {page: k1 for page in lengths}
            self._docs[document_id] = {
                "n_pages": n_pages,
                "lengths": lengths,
                "length_norm": length_norm,
                "postings": postings,
                "idf": idf,
            }

    def _legacy(self) -> dict[str, Any]:
        """Lazy legacy views for benchmark/digest compatibility; not used in ranking."""
        if self._legacy_views is None:
            documents: dict[str, dict[int, Counter[str]]] = {}
            lengths: dict[str, dict[int, int]] = {}
            idf: dict[str, dict[str, float]] = {}
            for doc_id, doc in self._docs.items():
                page_terms: dict[int, Counter[str]] = {
                    int(page): Counter() for page in doc["lengths"]
                }
                for term, posting in doc["postings"].items():
                    for page, tf in posting:
                        page_terms[int(page)][term] = tf
                documents[doc_id] = page_terms
                lengths[doc_id] = {int(p): int(n) for p, n in doc["lengths"].items()}
                idf[doc_id] = dict(doc["idf"])
            self._legacy_views = {"documents": documents, "lengths": lengths, "idf": idf}
        return self._legacy_views

    @property
    def documents(self) -> dict[str, dict[int, Counter[str]]]:
        return self._legacy()["documents"]

    @property
    def lengths(self) -> dict[str, dict[int, int]]:
        return self._legacy()["lengths"]

    @property
    def idf(self) -> dict[str, dict[str, float]]:
        return self._legacy()["idf"]

    def rank(self, document_id: str, query: str) -> list[int]:
        doc = self._docs.get(document_id)
        if doc is None:
            return []
        terms = tokenize_tr(query, self.stem)
        idf = doc["idf"]
        postings = doc["postings"]
        length_norm = doc["length_norm"]
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        scores: dict[int, float] = {}
        get_score = scores.get
        for term in terms:
            term_idf = idf.get(term)
            if not term_idf:
                continue
            posting = postings.get(term)
            if not posting:
                continue
            for page, tf in posting:
                numerator = tf * k1_plus_1
                denominator = tf + length_norm[page]
                scores[page] = get_score(page, 0.0) + term_idf * numerator / denominator
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        result = [page for page, _ in ordered]
        if len(scores) < doc["n_pages"]:
            seen = scores
            result.extend(page for page in sorted(doc["lengths"]) if page not in seen)
        return result

    def config(self) -> dict[str, object]:
        return {
            "tokenizer": TOKENIZER_VERSION,
            "stem": self.stem,
            "k1": self.k1,
            "b": self.b,
            "idf_scope": "within_document_pages",
        }


class BM25System:
    def __init__(self, pages_by_document: Mapping[str, Mapping[int, str]], *, stem: bool = False) -> None:
        self.name = "BM25 + Türkçe kökleme" if stem else "BM25"
        self.index = BM25Index(pages_by_document, stem=stem)
        self.stem = stem

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        ranking = self.index.rank(request.document_id, request.query)[:MAX_RANKED_PAGES]
        return SystemResult(
            final_ranked_pages=ranking,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            extra={"system_config": self.index.config()},
        )


class DenseSystem:
    """Common-chunk dense retrieval with page-max aggregation (K2, K3)."""

    def __init__(
        self,
        chunks_by_document: Mapping[str, Sequence[ChunkUnit]],
        embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        *,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ) -> None:
        self.chunks_by_document = {
            doc: list(chunks) for doc, chunks in chunks_by_document.items()
        }
        self.embed_fn = embed_fn
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.stores: dict[str, NumpyExactStore] = {}
        self.index_errors: dict[str, str] = {}
        self._build()

    def _build(self) -> None:
        for document_id, chunks in self.chunks_by_document.items():
            if not chunks:
                self.stores[document_id] = NumpyExactStore(1)
                continue
            texts = [self.passage_prefix + chunk.text for chunk in chunks]
            vectors = self.embed_fn(texts)
            dimension = len(vectors[0]) if vectors else 1
            store = NumpyExactStore(dimension)
            store.add(
                [chunk.chunk_id for chunk in chunks],
                vectors,
                [{"page_number": chunk.page_number} for chunk in chunks],
            )
            store.finalize()
            self.stores[document_id] = store
        self._chunk_by_id = {
            doc: {chunk.chunk_id: chunk for chunk in chunks}
            for doc, chunks in self.chunks_by_document.items()
        }

    def rank_pages(self, request: RetrievalRequest) -> list[tuple[int, float]]:
        store = self.stores.get(request.document_id)
        if store is None:
            raise KeyError("document_not_indexed")
        if len(store) == 0:
            return []
        vector = self.embed_fn([self.query_prefix + request.query])[0]
        k = min(len(store), 10_000)
        hits = store.search(vector, k=k)
        chunk_map = self._chunk_by_id[request.document_id]
        page_scores: dict[int, float] = {}
        for chunk_id, score in hits:
            page = chunk_map[chunk_id].page_number
            if page not in page_scores or score > page_scores[page]:
                page_scores[page] = score
        return sorted(page_scores.items(), key=lambda item: (-item[1], item[0]))

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        if request.document_id not in self.stores:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        ordered = self.rank_pages(request)
        return SystemResult(
            final_ranked_pages=[page for page, _ in ordered[:MAX_RANKED_PAGES]],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            extra={"page_scores": dict(ordered[:MAX_RANKED_PAGES])},
        )


class HybridRRFSystem:
    """BM25 + dense page lists fused with RRF (k=60); ties by physical page."""

    def __init__(
        self,
        bm25: BM25System,
        dense: DenseSystem,
        *,
        rrf_k: int = RRF_K,
        candidate_depth: int | None = None,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.candidate_depth = candidate_depth

    def retrieve(self, request: RetrievalRequest) -> SystemResult:
        start = time.perf_counter()
        bm25_pages = self.bm25.index.rank(request.document_id, request.query)
        if request.document_id not in self.dense.stores:
            return SystemResult(status="not_run", error_reason="document_not_indexed")
        dense_pages = [
            page for page, _ in self.dense.rank_pages(request)
        ]
        depth = self.candidate_depth or max(len(bm25_pages), len(dense_pages))
        bm25_pages = bm25_pages[:depth]
        dense_pages = dense_pages[:depth]
        fused, info = rrf_fuse([bm25_pages, dense_pages], k=self.rrf_k)
        return SystemResult(
            final_ranked_pages=[page for page, _ in fused[:MAX_RANKED_PAGES]],
            latency_ms=(time.perf_counter() - start) * 1000.0,
            status="completed",
            retrieval_trace=[info],
            extra={"rrf_info": info},
        )


def rerank_candidates(request: RetrievalRequest, candidates: Sequence[int]) -> list[int]:
    """Placeholder helper guaranteeing identical candidate pool for rerankers."""
    return list(dict.fromkeys(int(p) for p in candidates))[:MAX_RERANK_CANDIDATES]
