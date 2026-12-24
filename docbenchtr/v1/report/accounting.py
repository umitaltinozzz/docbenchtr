"""47,625 planned v1 jobs: resource distribution and cache reductions.

The 47,625 figure is the sum of:
  * 21 systems x 675 test questions = 14,175 main retrieval jobs
  * 12 online LLM systems (incl. K2) x 2 repeats x 100 stability questions = 2,400
  * 23 extra single-variable axis configs x 675 = 15,525 axis retrieval jobs
  * 23 answer conditions (21 systems + oracle + no-evidence) x 675 = 15,525 answers

Everything here is a planning count, not a measured run.
"""
from __future__ import annotations

from typing import Any

from ..protocol import TEST_QUESTIONS

PLANNED_JOB_TOTAL = 47_625

# Primary execution resource per system at query time. CPU includes local
# non-LLM retrieval/search and classical/embedding lookup; E5 query embedding
# may run on CPU or GPU but its GPU time is negligible and recorded separately
# in the measured ledger.
SYSTEM_RESOURCE: dict[str, str] = {
    "1": "cpu", "2": "cpu", "3": "gpu", "4": "cpu", "5": "cpu", "6": "gpu",
    "7": "cpu", "8": "gpu", "9": "gpu", "10": "cpu", "11": "gpu", "12": "gpu",
    "13": "gpu", "14": "gpu", "15": "gpu", "16": "gpu", "17": "gpu", "18": "gpu",
    "19": "gpu", "20": "gpu", "21": "api",
}
ONLINE_LLM_IDS = ("3", "6", "8", "9", "11", "12", "13", "14", "15", "16", "17", "18")
E5_QUERY_SYSTEM_IDS = ("4", "5", "6", "7", "8", "9", "10", "13", "14", "15", "16", "17")

# Axis extra configs (23 over base) with primary execution resource.
AXIS_EXTRA = (
    ("extraction", "tika", "cpu"),
    ("extraction", "docling", "cpu"),
    ("extraction", "tesseract", "cpu"),
    ("extraction", "paddleocr", "cpu"),
    ("extraction", "olmocr", "cpu"),
    ("chunking", "page", "cpu"),
    ("chunking", "fixed_512_15", "cpu"),
    ("chunking", "semantic", "cpu"),
    ("chunking", "small_to_big", "cpu"),
    ("embedding", "bge_m3", "gpu"),
    ("store", "qdrant_exact", "cpu"),
    ("store", "qdrant_hnsw", "cpu"),
    ("store", "opensearch", "cpu"),
    ("query", "rewrite", "gpu"),
    ("query", "hyde", "gpu"),
    ("query", "multi_query", "gpu"),
    ("query", "decomposition", "gpu"),
    ("postprocessing", "llm_rerank", "gpu"),
    ("postprocessing", "cross_encoder_rerank", "gpu"),
    ("postprocessing", "context_compression", "gpu"),
    ("metadata", "section_filter", "cpu"),
    ("metadata", "reference_filter", "cpu"),
    ("metadata", "field_filter_noop", "cpu"),
)


def build_resource_distribution(test_questions: int = TEST_QUESTIONS) -> dict[str, Any]:
    main: dict[str, list[dict[str, Any]]] = {"cpu": [], "gpu": [], "api": []}
    for system_id, resource in SYSTEM_RESOURCE.items():
        main[resource].append({
            "system_id": system_id,
            "jobs": test_questions,
            "group": "main_system",
        })

    stability_jobs = len(ONLINE_LLM_IDS) * 2 * 100
    axis_by_resource: dict[str, list[dict[str, Any]]] = {"cpu": [], "gpu": [], "api": []}
    for axis, variant, resource in AXIS_EXTRA:
        axis_by_resource[resource].append({
            "axis": axis,
            "variant": variant,
            "jobs": test_questions,
            "group": "axis_extra",
        })
    answer_jobs = (21 + 2) * test_questions

    totals = {
        "cpu": sum(item["jobs"] for item in main["cpu"])
        + sum(item["jobs"] for item in axis_by_resource["cpu"]),
        "gpu": sum(item["jobs"] for item in main["gpu"])
        + stability_jobs
        + sum(item["jobs"] for item in axis_by_resource["gpu"])
        + answer_jobs,
        "api": sum(item["jobs"] for item in main["api"]),
    }
    if sum(totals.values()) != PLANNED_JOB_TOTAL:
        raise AssertionError(f"Resource totals {totals} do not sum to {PLANNED_JOB_TOTAL}")

    gpu_stages = {
        "online_llm_main_retrieval": len(ONLINE_LLM_IDS) * test_questions,
        "visual_gpu_systems_19_20": 2 * test_questions,
        "stability_extra_online_llm": stability_jobs,
        "axes_gpu_embedding": 1 * test_questions,
        "axes_gpu_query": 4 * test_questions,
        "axes_gpu_postprocessing": 3 * test_questions,
        "common_answer_generation_23_conditions": answer_jobs,
    }
    cpu_stages = {
        "main_cpu_systems_1_2_4_5_7_10": 6 * test_questions,
        "axes_cpu_extraction": 5 * test_questions,
        "axes_cpu_chunking": 4 * test_questions,
        "axes_cpu_store": 3 * test_questions,
        "axes_cpu_metadata": 3 * test_questions,
    }
    return {
        "planning_only": True,
        "planned_job_total": PLANNED_JOB_TOTAL,
        "test_questions": test_questions,
        "primary_resource_totals": totals,
        "primary_resource_share": {
            key: value / PLANNED_JOB_TOTAL for key, value in totals.items()
        },
        "gpu_stages": gpu_stages,
        "cpu_stages": cpu_stages,
        "api_stages": {
            "system_21_gemini_embedding_2_query": test_questions,
            "note": "External Gemini Embedding 2 query jobs; one-time index embeddings and paid-tier approval are separate.",
        },
        "main_system_breakdown": {
            resource: [item["system_id"] for item in items]
            for resource, items in main.items()
        },
        "definitions": {
            "cpu": "local non-LLM retrieval/search (BM25, Hybrid exact search, RAPTOR lookup, extraction/chunking/store/metadata axis query jobs)",
            "gpu": "neural model inference on the A100 ledger: Qwen3.5-9B online retrieval systems, visual systems 19-20, axes embedding/query/postprocessing, all common answer generations",
            "api": "external Gemini Embedding 2 query jobs (system 21)",
            "answer_generation": "23 conditions x 675 = 21 systems + oracle + no-evidence control, all using the common GPU answer generator",
            "excluded_from_47625": [
                "one-time index/OCR/embedding/tree/graph builds",
                "external answer-judge inputs (estimated 15,525 separate)",
                "question generation, two blind annotations and adjudication",
                "human 100-item audit and optional 50x2 judge calibration",
                "visual-required additional image answer pass and retries",
            ],
        },
    }


def build_cache_plan(test_questions: int = TEST_QUESTIONS) -> dict[str, Any]:
    main_e5_systems = len(E5_QUERY_SYSTEM_IDS) * test_questions
    stability_e5_jobs = len(set(E5_QUERY_SYSTEM_IDS) & set(ONLINE_LLM_IDS)) * 2 * 100
    axis_e5_configs = len(AXIS_EXTRA) - 1  # embedding:bge_m3 does not use E5
    axis_e5_jobs = axis_e5_configs * test_questions
    e5_consumer_jobs = main_e5_systems + stability_e5_jobs + axis_e5_jobs
    unique_test_query_vectors = test_questions  # stability subset is drawn from test questions
    # Already deduplicated before publishing the 47,625 figure:
    already_deduped = test_questions  # base axis config == system 5 Hybrid
    # Exact config duplicate candidate inside 47,625:
    conditional_retrieval_dup = test_questions  # axis postprocessing:llm_rerank == system 6
    conditional_answer_dup = test_questions
    answer_inputs = 23 * test_questions
    # Axis index-build reuse (outside 47,625): distinct (extraction, chunking, embedding) tuples.
    unique_vector_configs = 1 + 5 + 4 + 1  # base + extraction extras + chunking extras + bge_m3
    axis_config_total = 1 + len(AXIS_EXTRA)

    return {
        "planning_only": True,
        "published_planned_jobs": PLANNED_JOB_TOTAL,
        "already_deduplicated_before_count": {
            "jobs_removed": already_deduped,
            "would_have_been_total": PLANNED_JOB_TOTAL + already_deduped,
            "reason": "axis base configuration is identical to system 5 Hybrid; job key includes config hash",
        },
        "conditional_exact_config_dedupe_inside_count": {
            "status": "verify config hashes at experiment lock",
            "retrieval_jobs_reused": conditional_retrieval_dup,
            "answer_jobs_reused": conditional_answer_dup,
            "total_reducible_jobs_if_verified": conditional_retrieval_dup + conditional_answer_dup,
            "reason": "axis postprocessing:llm_rerank uses the same base Hybrid+LLM-rerank configuration as system 6; identical top-5 pages also make answer input identical",
            "effective_job_total_if_verified": PLANNED_JOB_TOTAL - (conditional_retrieval_dup + conditional_answer_dup),
        },
        "data_dependent_answer_cache": {
            "total_answer_inputs": answer_inputs,
            "key": "sha256(question_id, ordered top-5 page ids, answer prompt/template hash, model revision, generation config)",
            "savings_formula": "sum over duplicate answer keys: count - 1",
            "theory_upper_bound": answer_inputs - test_questions,
            "measured_savings": None,
            "when": "computed from the first full run's actual top-5 pages",
        },
        "embedding_vector_cache": {
            "operation": "E5 original-query embedding (deterministic, cacheable separately from job output)",
            "job_consumers": e5_consumer_jobs,
            "breakdown": {
                "main_systems": main_e5_systems,
                "stability_repeats": stability_e5_jobs,
                "axis_configs": axis_e5_jobs,
            },
            "max_unique_query_vectors": unique_test_query_vectors,
            "subcalls_saved": e5_consumer_jobs - unique_test_query_vectors,
            "note": "This reduces embedding sub-operations, not the 47,625 job count; retrieval/LLM/answer jobs still execute.",
        },
        "stability_repeat_cache_rule": {
            "jobs": 2_400,
            "answer_and_llm_output_cache": "disabled; repeats are independent executions with the same index",
            "note": "Generated answers and retrieval LLM outputs are never reused across repeats.",
        },
        "one_time_axis_index_build_cache": {
            "outside_planned_47625": True,
            "axis_config_total_including_base": axis_config_total,
            "unique_extraction_chunking_embedding_indexes": unique_vector_configs,
            "vector_index_builds_reused": axis_config_total - unique_vector_configs,
            "note": "Store/query/postprocessing/metadata axes reuse the base vectors; store backends still need their own index structure.",
        },
    }
