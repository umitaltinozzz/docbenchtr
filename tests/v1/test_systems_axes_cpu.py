"""CPU-only tests for new system adapters, chunking variants and metadata axis."""
from __future__ import annotations

import json
from typing import Any, Sequence

import pytest

from docbenchtr.v1.chunking import (
    CHUNKING_VARIANTS,
    SimpleTokenizer,
    build_chunks_for_variant,
    build_common_units,
)
from docbenchtr.v1.corpus import PageRecord
from docbenchtr.v1.corpus.pages import extract_page_metadata
from docbenchtr.v1.llm import BudgetTracker, LLMResponse, SimpleChatCounter
from docbenchtr.v1.llm.budget import BudgetedLLMClient
from docbenchtr.v1.protocol import SYSTEM_SPECS
from docbenchtr.v1.systems import RetrievalRequest, resolve_system_class
from docbenchtr.v1.systems.agent import GrepAgentSystem, HybridAgentSystem, PageIndexAgentSystem
from docbenchtr.v1.systems.classical import BM25System, DenseSystem, HybridRRFSystem
from docbenchtr.v1.systems.graph import GraphRAGSystem, LightRAGSystem
from docbenchtr.v1.systems.hybrid import ContextualRetrievalSystem, HybridLLMRerankSystem, hybrid_candidate_pool
from docbenchtr.v1.systems.k2 import K2LongContextSystem
from docbenchtr.v1.systems.lexical import StemmedBM25System
from docbenchtr.v1.systems.query import MultiHopSystem, MultiQuerySystem
from docbenchtr.v1.systems.reflective import CRAGInspiredSystem, SelfRAGInspiredSystem
from docbenchtr.v1.systems.tree import PageIndexTreeSearchSystem, RaptorSystem, build_raptor_tree
from docbenchtr.v1.systems.visual import ColQwen2System, ColiVaraSystem, GeminiEmbedding2System
from docbenchtr.v1.techniques.metadata_filter import (
    apply_query_metadata_filter,
    build_page_metadata,
    extract_query_metadata_filter,
    metadata_filter_effect,
)


class ScriptedLLM:
    def __init__(self, responses: Sequence[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def generate(self, messages, *, max_output: int, system_template: str = "") -> LLMResponse:
        self.calls += 1
        text = self.responses.pop(0)
        return LLMResponse(text=text, input_tokens=1, output_tokens=1, model="fake")


def budgeted(responses):
    return BudgetedLLMClient(ScriptedLLM(responses), SimpleChatCounter(), BudgetTracker())


def embed_fn(texts: Sequence[str]) -> list[list[float]]:
    vocab = ["madde", "süre", "başvuru", "ceza", "veri", "kişisel", "hüküm", "gün"]
    return [[float(text.casefold().count(term)) for term in vocab] or [0.1] for text in texts]


def sample_pages():
    return {
        "doc": {
            1: "MADDE 1 Amaç: Kişisel veri işleme süresi on beş gündür. Başvuru yazılı yapılır.",
            2: "MADDE 2 Ceza: İdari para cezası uygulanır. Veri sorumlusu kayıt tutar.",
            3: "BÖLÜM İKİ\nMADDE 3 Başvuru: Kişisel veri sahibi başvuru hakkına sahiptir.",
        }
    }


def sample_units(pages_by_document=None):
    pages = pages_by_document or sample_pages()
    tokenizer = SimpleTokenizer()
    return {
        doc: build_common_units([PageRecord(doc, p, text) for p, text in texts.items()], tokenizer)
        for doc, texts in pages.items()
    }


def test_all_21_system_paths_resolve_to_importable_classes():
    assert len(SYSTEM_SPECS) == 21
    resolved = {}
    for spec in SYSTEM_SPECS:
        cls = resolve_system_class(spec.id)
        assert isinstance(cls, type)
        resolved[spec.id] = cls.__name__
    assert len(resolved) == 21
    assert resolved["1"] == "BM25System"
    assert resolved["2"] == "StemmedBM25System"
    assert resolved["17"] == "HybridAgentSystem"
    assert resolved["18"] == "K2LongContextSystem"
    assert resolved["21"] == "GeminiEmbedding2System"


def test_classical_hybrid_rerank_and_contextual_systems_cpu():
    pages = sample_pages()
    chunks = sample_units(pages)["doc"]
    bm25 = BM25System(pages)
    stemmed = StemmedBM25System(pages)
    dense = DenseSystem({"doc": chunks.units}, embed_fn)
    hybrid = HybridRRFSystem(bm25, dense)
    req = RetrievalRequest("başvuru süresi", "doc")
    for system in (bm25, stemmed, dense, hybrid):
        result = system.retrieve(req)
        assert result.status == "completed"
        assert result.final_ranked_pages
    candidate = hybrid_candidate_pool([1, 2, 3], [3, 4], max_candidates=2)
    assert candidate == [3, 1]
    reranked = HybridLLMRerankSystem(bm25, dense, rank_fn=lambda q, pool: list(reversed(pool)))
    res = reranked.retrieve(req)
    assert res.status == "completed" and res.extra["candidate_pool"][0] in res.final_ranked_pages
    assert all(p in res.extra["candidate_pool"] for p in res.final_ranked_pages)
    assert HybridLLMRerankSystem(bm25, dense).retrieve(req).status == "not_run"
    ctx = ContextualRetrievalSystem(
        pages, {"doc": chunks.units}, embed_fn,
        context_fn=lambda doc, page, text: f"bağlam {page}",
    )
    assert ctx.retrieve(req).status == "completed"
    assert ContextualRetrievalSystem(pages, {"doc": chunks.units}, embed_fn).retrieve(req).status == "not_run"


def test_query_multiquery_multihop_cpu():
    pages = sample_pages()
    chunks = sample_units(pages)["doc"]
    bm25 = BM25System(pages)
    dense = DenseSystem({"doc": chunks.units}, embed_fn)
    mq = MultiQuerySystem(bm25, dense, query_fn=lambda q: ["başvuru süresi", "kişisel veri", "ceza"])
    res = mq.retrieve(RetrievalRequest("başvuru", "doc"))
    assert res.status == "completed"
    assert len(res.extra["queries"]) == 4
    assert res.final_ranked_pages
    assert MultiQuerySystem(bm25, dense).retrieve(RetrievalRequest("q", "doc")).status == "not_run"
    hops = MultiHopSystem(
        bm25, dense,
        hop_fn=lambda q, step, visited: "kişisel veri" if step == 1 else None,
    )
    res2 = hops.retrieve(RetrievalRequest("başvuru", "doc"))
    assert res2.status == "completed" and len(res2.extra["hops"]) == 2
    assert MultiHopSystem(bm25, dense).retrieve(RetrievalRequest("q", "doc")).status == "not_run"


def test_tree_graph_reflective_cpu():
    pages = sample_pages()
    chunks = sample_units(pages)["doc"]
    tree = build_raptor_tree(chunks.units, lambda texts: "özet: " + " ".join(texts))
    assert tree["root_ids"]
    assert all(node["source_leaf_ids"] for node in tree["nodes"])
    raptor = RaptorSystem({"doc": chunks.units}, summarize_fn=lambda texts: "özet " + " ".join(texts))
    r = raptor.retrieve(RetrievalRequest("başvuru süresi", "doc"))
    assert r.status == "completed" and r.final_ranked_pages
    assert RaptorSystem({"doc": chunks.units}).retrieve(RetrievalRequest("q", "doc")).status == "not_run"

    def tree_search(query, page_tree):
        return [page_tree["root_ids"][0]]

    pi = PageIndexTreeSearchSystem(pages, search_fn=tree_search)
    pi_res = pi.retrieve(RetrievalRequest("başvuru", "doc"))
    assert pi_res.status == "completed"
    assert set(pi_res.final_ranked_pages) == {1, 2, 3}
    assert PageIndexTreeSearchSystem(pages).retrieve(RetrievalRequest("q", "doc")).status == "not_run"

    def extract(page, text):
        return [{"text_unit_id": f"u{page}", "source_pages": [page], "entities": [f"e{page}"], "relations": []}]

    def graph_search(query, graph, mode, k):
        return [f"u3", f"u1"]

    graph = GraphRAGSystem(pages, extract_fn=extract, search_fn=graph_search)
    gres = graph.retrieve(RetrievalRequest("başvuru", "doc"))
    assert gres.status == "completed" and gres.final_ranked_pages == [3, 1]
    assert GraphRAGSystem(pages).retrieve(RetrievalRequest("q", "doc")).status == "not_run"
    light = LightRAGSystem(pages, extract_fn=extract, search_fn=lambda q, g, m, k: ["e2"])
    assert light.retrieve(RetrievalRequest("q", "doc")).final_ranked_pages == [2]

    base = BM25System(pages)
    selfrag = SelfRAGInspiredSystem(
        base,
        reflect_fn=lambda q, pages, cycle: {"sufficient": cycle >= 1, "selected_pages": pages[:1], "query": "ceza" if cycle == 0 else None},
        max_cycles=2,
        page_count_by_document={"doc": 3},
    )
    sres = selfrag.retrieve(RetrievalRequest("başvuru", "doc"))
    assert sres.status == "completed" and sres.extra["cycles"] == 2
    crag = CRAGInspiredSystem(
        base,
        evaluator_fn=lambda q, pages: {"confidence": "low"},
        corrector_fn=lambda q, pages: [3],
        page_count_by_document={"doc": 3},
    )
    cres = crag.retrieve(RetrievalRequest("başvuru", "doc"))
    assert cres.status == "completed" and cres.final_ranked_pages == [3]
    assert cres.extra["closed_corpus_only"] is True


def test_agent_k2_and_visual_adapters_cpu():
    pages = sample_pages()
    final = json.dumps({"action": "final", "ranked_pages": [1], "cited_pages": [1]})
    grep = GrepAgentSystem(pages, budgeted([
        json.dumps({"action": "call_tool", "tool": "search", "args": {"query": "x"}}),
        json.dumps({"action": "call_tool", "tool": "grep", "args": {"regex": "MADDE"}}),
        final,
    ]))
    res = grep.retrieve(RetrievalRequest("başvuru", "doc"))
    assert res.status == "completed"
    assert any(t.get("kind") == "tool_call" and t.get("error") == "tool_not_allowed" for t in res.trace)

    hybrid_search = lambda query, k: [(1, 0.9), (3, 0.5)]
    hybrid = HybridAgentSystem(pages, budgeted([final]), search_fn=hybrid_search)
    hres = hybrid.retrieve(RetrievalRequest("başvuru", "doc"))
    assert hres.status == "completed" and hres.final_ranked_pages == [1]
    pageindex = PageIndexAgentSystem(pages, budgeted([final]), search_fn=hybrid_search)
    assert pageindex.retrieve(RetrievalRequest("q", "doc")).status == "completed"
    assert PageIndexAgentSystem(pages, budgeted([final])).retrieve(RetrievalRequest("q", "doc")).status == "not_run"

    tokenizer = SimpleTokenizer()
    compiled = K2LongContextSystem(pages, tokenizer=tokenizer, max_context_tokens=500, rank_fn=lambda q, text, n: [2, 1])
    kres = compiled.retrieve(RetrievalRequest("başvuru", "doc"))
    assert kres.status == "completed" and kres.final_ranked_pages == [2, 1]
    assert "[Sayfa 1]" in compiled.prepare_document("doc")["text"]
    overflow = K2LongContextSystem(pages, tokenizer=tokenizer, max_context_tokens=20)
    prep = overflow.prepare_document("doc")
    assert prep["fits"] is False and prep["truncated"] is False and 0 <= prep["coverage_ratio"] < 1
    assert overflow.retrieve(RetrievalRequest("q", "doc")).status == "not_run"

    for cls in (ColQwen2System, ColiVaraSystem, GeminiEmbedding2System):
        system = cls()
        not_run = system.retrieve(RetrievalRequest("q", "doc"))
        assert not_run.status == "not_run" and not_run.error_reason == "requires_gpu_or_external_service"
        injected = cls(backend_fn=lambda req: [2, 1], page_count_by_document={"doc": 3})
        assert injected.retrieve(RetrievalRequest("q", "doc")).final_ranked_pages == [2, 1]


def test_chunking_axis_variants_cpu():
    pages = [
        PageRecord("doc", 1, "MADDE 1 Amaç. Kişisel veri süresi on beş gündür. Başvuru yazılıdır."),
        PageRecord("doc", 2, "MADDE 2 Ceza. İdari para cezası uygulanır. Veri sorumlusu kayıt tutar."),
        PageRecord("doc", 3, ""),
    ]
    tokenizer = SimpleTokenizer()
    assert set(CHUNKING_VARIANTS) == {"structural", "page", "fixed_512_15", "semantic", "small_to_big"}
    for variant in ("structural", "page", "fixed_512_15", "small_to_big"):
        chunk_set = build_chunks_for_variant(
            variant, pages, tokenizer, embed_fn=embed_fn, max_tokens=24,
        )
        assert chunk_set.units, variant
        assert all(1 <= unit.page_number <= 3 for unit in chunk_set.units), variant
        assert chunk_set.extraction_stats["variant"] == variant
    page_set = build_chunks_for_variant("page", pages, tokenizer)
    assert [u.page_number for u in page_set.units] == [1, 2]
    fixed = build_chunks_for_variant("fixed_512_15", pages, tokenizer, max_tokens=12)
    assert fixed.extraction_stats["uncovered_tokens"] == 0
    assert all(u.token_count <= 12 for u in fixed.units)
    semantic = build_chunks_for_variant("semantic", pages, tokenizer, embed_fn=embed_fn, max_tokens=40, semantic_threshold=0.3)
    assert semantic.units and all(u.page_number in (1, 2) for u in semantic.units)
    with pytest.raises(ValueError):
        build_chunks_for_variant("semantic", pages, tokenizer)
    with pytest.raises(ValueError):
        build_chunks_for_variant("unknown", pages, tokenizer)
    small = build_chunks_for_variant("small_to_big", pages, tokenizer, max_tokens=24)
    assert all(u.provided_context_pages == [u.page_number] for u in small.units)


def test_metadata_filter_axis_and_page_metadata_cpu():
    assert extract_query_metadata_filter("Başvuru süresi kaç gündür?") is None
    assert extract_query_metadata_filter("Madde 5'e göre süre nedir?") == {
        "source": "query_only", "filters": {"article": "5"}
    }
    meta = {
        1: extract_page_metadata(1, "MADDE 5 Süre\nBaşvuru süresi 15 gündür."),
        2: extract_page_metadata(2, "TABLO 1\nKalem 10 20\nMADDE 6 Ceza"),
        3: extract_page_metadata(3, "KAYNAKÇA\nKaynak 1"),
    }
    assert meta[1]["article"] == "5"
    assert meta[2]["table"] == "1"
    assert meta[3]["reference"] is True
    metadata = build_page_metadata({1: "MADDE 5 Süre", 2: "MADDE 6 Ceza", 3: "KAYNAKÇA"})
    kept, stats = apply_query_metadata_filter([1, 2, 3], metadata, "Madde 5'e göre süre nedir?")
    assert kept == [1] and stats["eliminated_pages"] == 2
    ref_kept, ref_stats = apply_query_metadata_filter([1, 2, 3], metadata, "Kaynakça nedir?", mode="reference_filter")
    assert ref_kept == [3] and ref_stats["eliminated_pages"] == 2
    noop_kept, noop_stats = apply_query_metadata_filter([1, 2, 3], metadata, "Madde 5", mode="field_filter_noop")
    assert noop_kept == [1, 2, 3] and noop_stats["noop_control"] is True
    effect = metadata_filter_effect(
        candidate_pages=[1, 2, 3], page_metadata=metadata,
        query="Madde 6'ya göre süre nedir?", gold_pages=[1, 3],
    )
    assert effect["gold_elimination_rate"] == 1.0
    assert effect["field_filter_noop_control"] is False
    noop_effect = metadata_filter_effect(
        candidate_pages=[1, 2, 3], page_metadata=metadata, query="Madde 6",
        gold_pages=[1, 3], mode="field_filter_noop",
    )
    assert noop_effect["field_filter_noop_control"] is True
    assert noop_effect["eliminated_pages"] == 0
