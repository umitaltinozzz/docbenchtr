"""Frozen constants and registry metadata for DocBenchTR v1.

Every value here mirrors docs/plan/PROTOKOL.md and V1-DENETIM-RAPORU.md.
Values that still require dev measurement (for example throughput) are not
included here; they are recorded with their run and marked as measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PROTOCOL_VERSION = "1.0.0"
GUIDE_VERSION = "0.2"

# Main seed and named independent sub-seeds (PROTOKOL §2).
MAIN_SEED = 20261217
SUBSEEDS = {
    "sampling": 20261217 + 1,
    "split": 20261217 + 2,
    "bootstrap": 20261217 + 3,
    "human_audit": 20261217 + 4,
    "stability": 20261217 + 5,
    "filter_calibration": 20261217 + 6,
}

FIELDS = (
    ("hukuk", "Hukuk ve mevzuat"),
    ("saglik", "Sağlık ve tıp"),
    ("finans", "Finans ve ekonomi"),
    ("egitim", "Eğitim ve akademi"),
    ("muhendislik", "Mühendislik ve teknoloji"),
)
FIELD_IDS = tuple(field_id for field_id, _ in FIELDS)
FIELD_LABELS = dict(FIELDS)

# Dataset targets (DENETIM §2, §5).
DOCUMENTS_PER_FIELD = 4
QUESTIONS_PER_FIELD = 150
TOTAL_DOCUMENTS = 20
TOTAL_QUESTIONS = 750
DEV_QUESTIONS = 75
TEST_QUESTIONS = 675
TEST_ANSWERABLE = 642
TEST_UNANSWERABLE = 33
PILOT_QUESTION_COUNT = 36
PILOT_PAGE_COUNT = 500

# Primary question type priority order (first satisfied condition wins).
TYPE_PRIORITY = (
    "unanswerable",
    "table_visual",
    "cross_section",
    "distractor",
    "paraphrase",
    "direct_fact",
)
TYPE_TARGETS = {
    # type: (total, dev, test)
    "direct_fact": (188, 19, 169),
    "paraphrase": (187, 19, 168),
    "cross_section": (150, 15, 135),
    "distractor": (150, 15, 135),
    "unanswerable": (37, 4, 33),
    "table_visual": (38, 3, 35),
}

# Backbone and embedding (DENETIM §1, §3 K3, §6 Ö30).
BACKBONE_MODEL = "Qwen/Qwen3.5-9B"
BACKBONE_DTYPE = "bfloat16"
BACKBONE_SERVER = "vllm"
START_GPU = "A100 80GB"
SUPPORTED_A100_GB = (80, 40)
TOTAL_CONTEXT = 65_536
MAX_OUTPUT_PER_CALL = 4_096
ENABLE_THINKING = False
TEMPERATURE = 0.0
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
EMBEDDING_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
E5_MAX_TOKENS = 512
E5_OVERLAP_FRACTION = 0.15
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Common online LLM retrieval budget (K4, PROTOKOL §2).
BUDGET_MAX_CALLS = 8
BUDGET_MAX_INPUT_TOKENS = 60_000
BUDGET_MAX_OUTPUT_TOKENS = 8_192
BUDGET_MAX_OUTPUT_PER_CALL = 4_096

# Ranking contract (K2, K5).
MAX_RANKED_PAGES = 10
MAX_RERANK_CANDIDATES = 20
ANSWER_TOP_K = 5
MAX_EVIDENCE_PAGES = 5
RR_CUTOFF = 10
RRF_K = 60
KS = (1, 5, 10)

# Filter flags before calibration (Ö3; inspection flags only during calibration).
OVERLAP_FLAG_THRESHOLD = 0.70
NEAR_DUPLICATE_COSINE = 0.92
MIN_USABLE_TEXT_CHARS = 80

# Human audit strata per field (KILAVUZ §6.2).
HUMAN_AUDIT_PER_FIELD = 20
HUMAN_AUDIT_TOTAL = 100
HUMAN_AUDIT_STRATA = (
    ("unanswerable", 2),
    ("visual_or_scanned", 2),
    ("disagreement", 3),
    ("rejected_remaining", 3),
    ("accepted_remaining", 10),
)
STABILITY_SUBSET_TOTAL = 100
STABILITY_SUBSET_PER_FIELD = 20
STABILITY_EXTRA_REPEATS = 2
ANSWER_JUDGE_CALIBRATION_QUESTIONS = 50
ANSWER_JUDGE_CALIBRATION_ANSWERS = 2

# S16: distinct system availability states (never conflate with a zero score).
SYSTEM_STATUSES = ("completed", "not_available", "not_funded", "failed")
# K6/S11: explicit per-query status; ``budget_exhausted`` is its own state.
RUN_STATUSES = ("completed", "budget_exhausted", "failed", "not_run")
EXECUTION_STATES = ("ran", "partial", "failed", "not_run")

# K8: unanswerable record requirements.
UNANSWERABLE_REQUIRED_EMPTY = (
    "evidence_groups",
    "required_claims",
    "evidence_spans",
)

# S4: article/section/figure/table number patterns are rejected in the main set.
DIRECT_LOCATION_PATTERNS = (
    r"\bmadde\s*\d+",
    r"\bm\.\s*\d+",
    r"\b\d{1,4}[a-z]?\.\s*madde(?:si|yi|ye|de|den|ler)?\b",
    r"\bsayfa\s*\d+",
    r"\btablo\s*\d+",
    r"\bşekil\s*\d+",
    r"\bgrafik\s*\d+",
    r"\bçizelge\s*\d+",
)

# S10: concrete extraction configurations (numbered for reporting).
EXTRACTION_CONFIGS = {
    "pdftotext_ocr_base": {
        "label": "pdftotext -layout + fixed OCR for pages without text layer (base)",
        "extractors": ("pdftotext", "tesseract"),
    },
    "tika": {"label": "Apache Tika", "extractors": ("tika",)},
    "docling": {"label": "Docling", "extractors": ("docling",)},
    "tesseract": {"label": "OCR: Tesseract", "extractors": ("tesseract",)},
    "paddleocr": {"label": "OCR: PaddleOCR", "extractors": ("paddleocr",)},
    "olmocr": {"label": "OCR: olmOCR", "extractors": ("olmocr",)},
}

# Optional side study; keep the frozen seven-axis budget unchanged.
SUPPLEMENTARY_EXTRACTION_CONFIGS = {
    "oxr": {"label": "OCR: SoMark OXR (local)", "extractors": ("oxr",)},
}
OCR_ENGINE_OPTIONS = ("tesseract", "paddleocr", "olmocr", "oxr")

# S9: latency scope labels separate queue/network/model-load/batching.
LATENCY_SCOPES = (
    "cold_includes_model_load",
    "warm_after_warmup",
    "queue_wait",
    "network",
    "batch_amortized",
)


@dataclass(frozen=True)
class SystemSpec:
    id: str
    name: str
    family: str
    group: str  # classical_preindexed_visual | agent | other_online | k2_reference
    online_llm: bool
    status: str = "not_run"
    implementation: str = ""
    version: str = ""
    mode: str = ""
    deviation: str = ""
    notes: str = ""


SYSTEM_SPECS: tuple[SystemSpec, ...] = (
    SystemSpec("1", "BM25", "Sözcüksel arama", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.lexical:BM25System",
               notes="Türkçe tokenizer, k1, b ve belge içi IDF sabit."),
    SystemSpec("2", "BM25 + Türkçe kökleme", "Sözcüksel arama", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.lexical:StemmedBM25System",
               notes="Türkçe Snowball kökleyici."),
    SystemSpec("3", "Grep ajanı", "Sözcüksel + ajan", "agent", True,
               implementation="docbenchtr.v1.systems.agent:GrepAgentSystem",
               notes="Yalnızca grep(regex) ve read_page(n) araçları."),
    SystemSpec("4", "Naive RAG (Dense)", "Naive RAG", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.dense:DenseSystem",
               notes="e5, tam arama."),
    SystemSpec("5", "Hybrid (RRF)", "Hybrid search", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.hybrid:HybridRRFSystem",
               notes="Tam BM25 ve Dense sayfa listeleri, RRF sabiti 60."),
    SystemSpec("6", "Hybrid + LLM rerank", "Re-ranking", "other_online", True,
               implementation="docbenchtr.v1.systems.hybrid:HybridLLMRerankSystem",
               notes="İlk 20 benzersiz sayfanın tam permütasyonu."),
    SystemSpec("7", "Contextual Retrieval", "Hybrid + bağlamlı parça", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.hybrid:ContextualRetrievalSystem",
               notes="Bağlam hem BM25 hem Dense girdisine katılır."),
    SystemSpec("8", "Multi-query RAG", "Multi-query", "other_online", True,
               implementation="docbenchtr.v1.systems.query:MultiQuerySystem",
               notes="Özgün + 4 yeni sorgu (toplam 5), RRF."),
    SystemSpec("9", "Multi-hop RAG", "Multi-hop", "agent", True,
               implementation="docbenchtr.v1.systems.query:MultiHopSystem",
               notes="En fazla 3 adım ve RRF."),
    SystemSpec("10", "RAPTOR", "Ağaç (özet kümeleri)", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.tree:RaptorSystem",
               notes="Yaprak kökenleri saklanır."),
    SystemSpec("11", "PageIndex LLM Tree Search", "Vektörsüz / ağaç", "other_online", True,
               implementation="docbenchtr.v1.systems.tree:PageIndexTreeSearchSystem",
               notes="Ağaç omurgayla kurulur; doğal aralık genişletmesi kaydedilir."),
    SystemSpec("12", "PageIndex ajan", "Vektörsüz / ajan", "agent", True,
               implementation="docbenchtr.v1.systems.agent:PageIndexAgentSystem",
               notes="Keşif sırası ve nihai kanıt sıralaması ayrı."),
    SystemSpec("13", "GraphRAG", "Graph RAG", "other_online", True,
               implementation="docbenchtr.v1.systems.graph:GraphRAGSystem",
               notes="Microsoft graphrag local search; kaynak text_unit sıralaması."),
    SystemSpec("14", "LightRAG", "Graph RAG (hafif)", "other_online", True,
               implementation="docbenchtr.v1.systems.graph:LightRAGSystem",
               notes="Hybrid mod; kaynak parça sırası korunur."),
    SystemSpec("15", "Prompted Self-Reflective RAG (Self-RAG-inspired)", "Self-RAG", "agent", True,
               implementation="docbenchtr.v1.systems.reflective:SelfRAGInspiredSystem",
               deviation="Eğitilmiş yansıma token'ları yok; omurga ile istemli uyarlama."),
    SystemSpec("16", "Closed-Corpus Corrective RAG (CRAG-inspired)", "Corrective RAG", "agent", True,
               implementation="docbenchtr.v1.systems.reflective:CRAGInspiredSystem",
               deviation="T5 değerlendirici yerine omurga; web araması yok."),
    SystemSpec("17", "K1: Ajan tabanlı Hybrid", "Agentic RAG", "agent", True,
               implementation="docbenchtr.v1.systems.agent:HybridAgentSystem",
               notes="PageIndex ajanıyla aynı denetleyici ve bütçe, arama aracı Hybrid."),
    SystemSpec("18", "K2: Uzun bağlam", "Tam belge referansı", "k2_reference", True,
               implementation="docbenchtr.v1.systems.k2:K2LongContextSystem",
               notes="Ayrı referans; tam belge sığdığında değerlendirilir."),
    SystemSpec("19", "ColQwen2", "Görsel RAG", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.visual:ColQwen2System",
               notes="colpali kütüphanesi, sabit DPI ve piksel sınırı."),
    SystemSpec("20", "ColiVara", "Görsel RAG (servis)", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.visual:ColiVaraSystem",
               notes="Temel model ve servis farkı açıklanır."),
    SystemSpec("21", "Gemini Embedding 2", "Görsel/çok kipli", "classical_preindexed_visual", False,
               implementation="docbenchtr.v1.systems.visual:GeminiEmbedding2System",
               deviation="Harici servis; model kimliği, tarih, fiyat ve girdi biçimi kaydedilir."),
)
SYSTEMS_BY_ID = {spec.id: spec for spec in SYSTEM_SPECS}
HYBRID_SYSTEM_ID = "5"
K2_SYSTEM_ID = "18"

# Seven single-variable ablation axes (Ö20-Ö28, PROTOKOL §3).
AXES = {
    "extraction": ("pdftotext_ocr_base", "tika", "docling", "tesseract", "paddleocr", "olmocr"),
    "chunking": ("structural", "page", "fixed_512_15", "semantic", "small_to_big"),
    "embedding": ("e5_base", "bge_m3"),
    "store": ("numpy_exact", "qdrant_exact", "qdrant_hnsw", "opensearch"),
    "query": ("original", "rewrite", "hyde", "multi_query", "decomposition"),
    "postprocessing": ("none", "llm_rerank", "cross_encoder_rerank", "context_compression"),
    "metadata": ("none", "section_filter", "reference_filter", "field_filter_noop"),
}
BASE_CONFIGURATION = {
    "extraction": "pdftotext_ocr_base",
    "chunking": "structural",
    "embedding": "e5_base",
    "store": "numpy_exact",
    "query": "original",
    "postprocessing": "none",
    "metadata": "none",
}

# Diagnostic rows outside the 21 systems (Ö28).
DIAGNOSTICS = (
    "random_order",
    "first_five",
    "title_bm25",
    "page_position",
    "oracle_evidence",
    "no_evidence_control",
    "range_expansion_sensitivity",
)


def protocol_snapshot() -> dict[str, Any]:
    """Serializable snapshot used to lock and hash the protocol."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "guide_version": GUIDE_VERSION,
        "main_seed": MAIN_SEED,
        "subseeds": dict(SUBSEEDS),
        "fields": list(FIELD_IDS),
        "documents_per_field": DOCUMENTS_PER_FIELD,
        "questions_per_field": QUESTIONS_PER_FIELD,
        "total_documents": TOTAL_DOCUMENTS,
        "total_questions": TOTAL_QUESTIONS,
        "dev_questions": DEV_QUESTIONS,
        "test_questions": TEST_QUESTIONS,
        "type_priority": list(TYPE_PRIORITY),
        "type_targets": {k: list(v) for k, v in TYPE_TARGETS.items()},
        "backbone": {
            "model": BACKBONE_MODEL,
            "dtype": BACKBONE_DTYPE,
            "server": BACKBONE_SERVER,
            "start_gpu": START_GPU,
            "supported_a100_gb": list(SUPPORTED_A100_GB),
            "context": TOTAL_CONTEXT,
            "max_output_per_call": MAX_OUTPUT_PER_CALL,
            "enable_thinking": ENABLE_THINKING,
            "temperature": TEMPERATURE,
        },
        "embedding": {
            "model": EMBEDDING_MODEL,
            "revision": EMBEDDING_REVISION,
            "max_tokens": E5_MAX_TOKENS,
            "overlap_fraction": E5_OVERLAP_FRACTION,
        },
        "budget": {
            "max_calls": BUDGET_MAX_CALLS,
            "max_input_tokens": BUDGET_MAX_INPUT_TOKENS,
            "max_output_tokens": BUDGET_MAX_OUTPUT_TOKENS,
            "max_output_per_call": BUDGET_MAX_OUTPUT_PER_CALL,
        },
        "ranking": {
            "max_ranked_pages": MAX_RANKED_PAGES,
            "max_rerank_candidates": MAX_RERANK_CANDIDATES,
            "answer_top_k": ANSWER_TOP_K,
            "rrf_k": RRF_K,
            "ks": list(KS),
        },
        "systems": {
            spec.id: {
                "name": spec.name,
                "family": spec.family,
                "group": spec.group,
                "online_llm": spec.online_llm,
                "deviation": spec.deviation,
            }
            for spec in SYSTEM_SPECS
        },
        "axes": {axis: list(variants) for axis, variants in AXES.items()},
        "base_configuration": dict(BASE_CONFIGURATION),
        "statuses": {
            "systems": list(SYSTEM_STATUSES),
            "runs": list(RUN_STATUSES),
        },
    }
