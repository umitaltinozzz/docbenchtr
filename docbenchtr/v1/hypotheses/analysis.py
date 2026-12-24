"""Pre-registered analysis code for Nov-2026 midterm hypotheses H1-H7.

The code consumes already-computed retrieval scores, answer outcomes and
resource records; it never assumes PageIndex is better or causal direction.
All decision rules and thresholds are fixed in docs/plan/HIPOTEZ-DOGRULAMA-PLANI.md.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from ..evaluate.stats import (
    document_sign_flip_test,
    hierarchical_paired_bootstrap,
    holm_adjust,
    paired_sign_summary,
)

ALPHA = 0.05
MIN_PAIRS = 10
MIN_STRATUM_N = 10
NON_INFERIORITY_MARGIN = 0.05
BALANCE_STRATUM_MARGIN = 0.10
H7_ABSENCE_MARGIN = 0.05
PRIMARY_METRIC = "recall@5"

DECISION_THRESHOLDS = {
    "alpha": ALPHA,
    "min_pairs": MIN_PAIRS,
    "min_stratum_n": MIN_STRATUM_N,
    "non_inferiority_margin": NON_INFERIORITY_MARGIN,
    "h3_balance_stratum_margin": BALANCE_STRATUM_MARGIN,
    "h7_absence_margin": H7_ABSENCE_MARGIN,
    "h1_primary_type": "paraphrase",
    "h1_strong_paraphrase_level": 2,
    "h2_primary_subsets": ["has_proper_name", "has_date"],
    "h3_primary_types": [
        "direct_fact", "paraphrase", "cross_section",
        "distractor", "unanswerable", "table_visual",
    ],
    "h4_long_document_min_pages": 201,
    "h5_cost_higher_ratio": 1.0,
    "h7_weak_heading_class": "weak",
    "h7_strong_heading_class": "strong",
}


def _stable_seed(*parts: str) -> int:
    digest = hashlib.sha256(("docbenchtr-hypotheses|" + "|".join(parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _mean(values: Sequence[float]) -> float | None:
    vals = [float(v) for v in values]
    return float(sum(vals) / len(vals)) if vals else None


def _main_qids(question_meta: Mapping[str, Mapping[str, Any]]) -> list[str]:
    result = []
    for qid, meta in question_meta.items():
        if not meta.get("answerable", True):
            continue
        if meta.get("evaluation_group", "main") != "main":
            continue
        result.append(qid)
    return sorted(result)


def _paired_contrast(
    scores_a: Mapping[str, Mapping[str, float]],
    scores_b: Mapping[str, Mapping[str, float]],
    qids: Sequence[str],
    question_meta: Mapping[str, Mapping[str, Any]],
    *,
    seed_key: str,
    resamples: int = 10_000,
) -> dict[str, Any]:
    pairs = [
        qid for qid in qids
        if scores_a.get(qid) is not None and scores_b.get(qid) is not None
    ]
    if not pairs:
        return {
            "n": 0, "mean_difference": None, "bootstrap_95_ci": None,
            "permutation_p": None, "exact_sign_p": None, "wins": 0, "losses": 0,
            "ties": 0, "status": "insufficient_data",
        }
    a = {q: float(scores_a[q]) for q in pairs}
    b = {q: float(scores_b[q]) for q in pairs}
    field_of = {q: str(question_meta.get(q, {}).get("field", "unknown")) for q in pairs}
    doc_of = {q: str(question_meta.get(q, {}).get("document_id", "unknown")) for q in pairs}
    cluster_of = {
        q: str(question_meta.get(q, {}).get("evidence_cluster_id", q)) for q in pairs
    }
    try:
        boot = hierarchical_paired_bootstrap(
            a, b,
            field_of_question=field_of,
            document_of_question=doc_of,
            cluster_of_question=cluster_of,
            resamples=resamples,
            seed_key=seed_key,
        )
    except Exception:
        boot = {"observed_mean_difference": None, "bootstrap_95_ci": None}
    diffs = {q: a[q] - b[q] for q in pairs}
    try:
        signflip = document_sign_flip_test(
            diffs, document_of_question=doc_of, resamples=resamples, seed_key=seed_key + "|flip"
        )
        permutation_p = signflip["permutation_p_two_sided"]
    except Exception:
        permutation_p = None
    sign = paired_sign_summary(list(diffs.values()))
    return {
        "n": len(pairs),
        "mean_difference": boot.get("observed_mean_difference"),
        "bootstrap_95_ci": boot.get("bootstrap_95_ci"),
        "permutation_p": permutation_p,
        "exact_sign_p": sign["exact_two_sided_sign_test_p"],
        "wins": sign["wins"],
        "losses": sign["losses"],
        "ties": sign["ties"],
        "status": "computed",
    }


def _sub_scores(scores: Mapping[str, Mapping[str, float]], qids: Sequence[str]) -> dict[str, float]:
    return {qid: float(scores[qid]) for qid in qids if qid in scores and scores[qid] is not None}


def _superiority_decision(
    contrast: Mapping[str, Any],
    *,
    p_adjusted: float | None,
    min_pairs: int = MIN_PAIRS,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    n = int(contrast.get("n", 0))
    if n < min_pairs or contrast.get("bootstrap_95_ci") is None:
        return {
            "status": "insufficient_data",
            "reason": f"n={n} < min_pairs={min_pairs} or missing bootstrap CI; not a rejection of the hypothesis",
        }
    low, high = contrast["bootstrap_95_ci"]
    diff = contrast["mean_difference"]
    p = p_adjusted if p_adjusted is not None else contrast.get("permutation_p")
    if low > 0 and (p is None or p <= alpha):
        return {"status": "supported", "reason": "positive difference, 95% CI lower > 0, adjusted p <= alpha"}
    if high < 0:
        return {"status": "contradicted", "reason": "95% CI entirely negative (opposite direction)"}
    if p is not None and p <= alpha and high >= 0:
        return {"status": "inconclusive", "reason": "p <= alpha but CI includes 0"}
    return {
        "status": "inconclusive",
        "reason": "95% CI includes 0 or does not meet adjusted significance; insufficient evidence is not rejection",
    }


def _non_inferiority_decision(
    contrast: Mapping[str, Any],
    *,
    margin: float = NON_INFERIORITY_MARGIN,
    min_pairs: int = MIN_PAIRS,
) -> dict[str, Any]:
    n = int(contrast.get("n", 0))
    if n < min_pairs or contrast.get("bootstrap_95_ci") is None:
        return {"status": "insufficient_data", "reason": f"n={n} < {min_pairs} or missing CI"}
    low, high = contrast["bootstrap_95_ci"]
    if low >= -margin:
        return {"status": "supported", "reason": f"95% CI lower {low:.4f} >= -margin {-margin}"}
    if high < -margin:
        return {"status": "contradicted", "reason": f"95% CI upper {high:.4f} < -margin {-margin}"}
    return {"status": "inconclusive", "reason": "CI includes the non-inferiority boundary"}


def _apply_holm_to_tests(tests: Mapping[str, Mapping[str, Any]], alpha: float = ALPHA) -> dict[str, Any]:
    pvals = {}
    for name, test in tests.items():
        p = test.get("permutation_p")
        if p is None:
            p = test.get("exact_sign_p")
        if p is not None:
            pvals[name] = float(p)
    if not pvals:
        return {"raw": {}, "adjusted_p": {}, "rejected": {}, "alpha": alpha}
    return holm_adjust(pvals, alpha=alpha)


def analyze_h1(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    resamples: int = 10_000,
) -> dict[str, Any]:
    """H1: Dense (4) better than BM25 (1) on paraphrased questions."""
    main = _main_qids(question_meta)
    primary_q = [
        q for q in main if question_meta[q].get("question_type") == "paraphrase"
    ]
    strong_q = [
        q for q in main
        if (question_meta[q].get("metadata") or {}).get("paraphrase_level") == 2
    ]
    tests = {
        "primary_paraphrase": _paired_contrast(
            _sub_scores(scores.get("4", {}), primary_q),
            _sub_scores(scores.get("1", {}), primary_q),
            primary_q, question_meta, seed_key="H1|primary", resamples=resamples,
        ),
        "secondary_strong_paraphrase": _paired_contrast(
            _sub_scores(scores.get("4", {}), strong_q),
            _sub_scores(scores.get("1", {}), strong_q),
            strong_q, question_meta, seed_key="H1|strong", resamples=resamples,
        ),
        "sensitivity_bm25_stemmed": _paired_contrast(
            _sub_scores(scores.get("4", {}), primary_q),
            _sub_scores(scores.get("2", {}), primary_q),
            primary_q, question_meta, seed_key="H1|stemmed", resamples=resamples,
        ),
    }
    holm = _apply_holm_to_tests(tests)
    for name, test in tests.items():
        test["p_adjusted"] = holm["adjusted_p"].get(name)
    decision = _superiority_decision(tests["primary_paraphrase"], p_adjusted=holm["adjusted_p"].get("primary_paraphrase"))
    return {
        "hypothesis": "H1",
        "definition": "Dense (E5, system 4) Recall@5 > BM25 (system 1) on main answerable questions with primary type paraphrase; strong paraphrase_level==2 is secondary.",
        "systems": {"treatment": "4", "comparator": "1", "sensitivity": ["2"]},
        "metric": PRIMARY_METRIC,
        "primary_subset": {"name": "question_type==paraphrase (main)", "n": len(primary_q)},
        "tests": tests,
        "holm": holm,
        "decision": decision,
        "status": decision["status"],
        "human_audit_required": False,
    }


def analyze_h2(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    resamples: int = 10_000,
) -> dict[str, Any]:
    """H2: BM25 competitive on proper-name/date/article-number questions."""
    main = _main_qids(question_meta)
    def meta_flag(q: str, name: str) -> bool:
        return bool((question_meta[q].get("metadata") or {}).get(name))
    proper_q = [q for q in main if meta_flag(q, "has_proper_name")]
    date_q = [q for q in main if meta_flag(q, "has_date")]
    primary_q = [q for q in main if meta_flag(q, "has_proper_name") or meta_flag(q, "has_date")]
    # Article-number questions live in a separate control group (main rule unchanged).
    article_q = sorted(
        q for q, meta in question_meta.items()
        if meta.get("answerable", True)
        and meta.get("evaluation_group", "main") == "control_direct_location"
        and (meta.get("metadata") or {}).get("has_article_number")
    )
    tests = {
        "primary_proper_or_date_vs_hybrid": _paired_contrast(
            _sub_scores(scores.get("1", {}), primary_q),
            _sub_scores(scores.get("5", {}), primary_q),
            primary_q, question_meta, seed_key="H2|primary|hybrid", resamples=resamples,
        ),
        "primary_proper_or_date_vs_dense": _paired_contrast(
            _sub_scores(scores.get("1", {}), primary_q),
            _sub_scores(scores.get("4", {}), primary_q),
            primary_q, question_meta, seed_key="H2|primary|dense", resamples=resamples,
        ),
        "proper_name_vs_hybrid": _paired_contrast(
            _sub_scores(scores.get("1", {}), proper_q),
            _sub_scores(scores.get("5", {}), proper_q),
            proper_q, question_meta, seed_key="H2|proper", resamples=resamples,
        ),
        "date_vs_hybrid": _paired_contrast(
            _sub_scores(scores.get("1", {}), date_q),
            _sub_scores(scores.get("5", {}), date_q),
            date_q, question_meta, seed_key="H2|date", resamples=resamples,
        ),
        "article_control_vs_hybrid": _paired_contrast(
            _sub_scores(scores.get("1", {}), article_q),
            _sub_scores(scores.get("5", {}), article_q),
            article_q, question_meta, seed_key="H2|article_control", resamples=resamples,
        ),
        "article_control_vs_dense": _paired_contrast(
            _sub_scores(scores.get("1", {}), article_q),
            _sub_scores(scores.get("4", {}), article_q),
            article_q, question_meta, seed_key="H2|article_dense", resamples=resamples,
        ),
    }
    decisions = {
        name: _non_inferiority_decision(test)
        for name, test in tests.items()
    }
    article_decision = decisions["article_control_vs_hybrid"]
    return {
        "hypothesis": "H2",
        "definition": "BM25 is competitive if the lower 95% CI bound of Recall@5 difference BM25 - Hybrid is >= -0.05 on main proper-name OR date questions; article-number questions are evaluated separately in control_direct_location group with the same margin.",
        "systems": {"bm25": "1", "comparator": "5", "secondary": ["4"]},
        "metric": PRIMARY_METRIC,
        "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        "subsets": {
            "proper_name_n": len(proper_q), "date_n": len(date_q),
            "primary_proper_or_date_n": len(primary_q),
            "article_control_n": len(article_q),
        },
        "tests": tests,
        "decisions": decisions,
        "article_control_separate": {
            "evaluation_group": "control_direct_location",
            "n": len(article_q),
            "decision": article_decision,
            "note": "Main set rule rejecting direct article locations is unchanged; control group is reported separately.",
        },
        "decision": decisions["primary_proper_or_date_vs_hybrid"],
        "status": decisions["primary_proper_or_date_vs_hybrid"]["status"],
    }


def analyze_h3(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    resamples: int = 10_000,
) -> dict[str, Any]:
    """H3: Hybrid balanced overall relative to BM25 and Dense."""
    main = _main_qids(question_meta)
    c_bm25 = _paired_contrast(
        _sub_scores(scores.get("5", {}), main), _sub_scores(scores.get("1", {}), main),
        main, question_meta, seed_key="H3|hybrid|bm25", resamples=resamples,
    )
    c_dense = _paired_contrast(
        _sub_scores(scores.get("5", {}), main), _sub_scores(scores.get("4", {}), main),
        main, question_meta, seed_key="H3|hybrid|dense", resamples=resamples,
    )
    noninf_bm25 = _non_inferiority_decision(c_bm25)
    noninf_dense = _non_inferiority_decision(c_dense)
    strata: dict[str, Any] = {}
    for qtype in DECISION_THRESHOLDS["h3_primary_types"]:
        qids = [q for q in main if question_meta[q].get("question_type") == qtype]
        n = len(qids)
        means = {
            sid: _mean([scores.get(sid, {}).get(q) for q in qids if scores.get(sid, {}).get(q) is not None])
            for sid in ("1", "4", "5")
        }
        if n >= MIN_STRATUM_N and all(v is not None for v in means.values()):
            gap = means["5"] - max(means["1"], means["4"])
            strata[qtype] = {"n": n, "means": means, "hybrid_gap_to_best_baseline": gap,
                            "within_margin": gap >= -BALANCE_STRATUM_MARGIN}
        else:
            strata[qtype] = {"n": n, "means": means, "hybrid_gap_to_best_baseline": None,
                            "within_margin": None, "note": "n<min_stratum_n or missing scores; not used as a hard criterion"}
    evaluated = [s for s in strata.values() if s["within_margin"] is not None]
    balance_ok = bool(evaluated) and all(s["within_margin"] for s in evaluated)
    if noninf_bm25["status"] == "insufficient_data" or noninf_dense["status"] == "insufficient_data":
        decision = {"status": "insufficient_data", "reason": "overall paired sample too small or missing"}
    elif noninf_bm25["status"] == "contradicted" or noninf_dense["status"] == "contradicted":
        decision = {"status": "contradicted", "reason": "Hybrid is significantly worse than a baseline beyond the 0.05 margin"}
    elif noninf_bm25["status"] == "inconclusive" or noninf_dense["status"] == "inconclusive":
        decision = {"status": "inconclusive", "reason": "overall non-inferiority CI crosses the margin"}
    elif not balance_ok:
        decision = {"status": "contradicted", "reason": f"Hybrid loses by more than {BALANCE_STRATUM_MARGIN} in at least one evaluable primary type stratum"}
    else:
        decision = {"status": "supported", "reason": "Hybrid non-inferior to both baselines overall (margin 0.05) and no evaluated type stratum worse than best baseline by >0.10"}
    return {
        "hypothesis": "H3",
        "definition": "Balanced means: (i) Hybrid overall Recall@5 non-inferior to BM25 and Dense (95% CI lower >= -0.05 for both); (ii) every primary question type with n>=10 has Hybrid Recall@5 >= max(BM25,Dense) - 0.10.",
        "systems": {"hybrid": "5", "baselines": ["1", "4"]},
        "metric": PRIMARY_METRIC,
        "tests": {"hybrid_vs_bm25": c_bm25, "hybrid_vs_dense": c_dense},
        "non_inferiority": {"vs_bm25": noninf_bm25, "vs_dense": noninf_dense},
        "type_strata": strata,
        "decision": decision,
        "status": decision["status"],
    }


def analyze_h4(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    resamples: int = 10_000,
) -> dict[str, Any]:
    """H4: PageIndex better on long docs and cross-section/multi-step questions."""
    main = _main_qids(question_meta)
    def doc_len(q: str) -> int:
        doc = question_meta[q].get("document_features") or {}
        return int(doc.get("pdf_page_count") or question_meta[q].get("pdf_page_count") or 0)
    long_q = [q for q in main if doc_len(q) > 200]
    cross_q = [
        q for q in main
        if question_meta[q].get("question_type") == "cross_section"
        or bool((question_meta[q].get("metadata") or {}).get("requires_multi_step"))
    ]
    long_cross_q = sorted(set(long_q) & set(cross_q))
    subsets = {
        "long_documents": long_q,
        "cross_section_or_multi_step": cross_q,
        "long_and_cross_or_multi_step": long_cross_q,
    }
    tests: dict[str, Any] = {}
    for subset_name, qids in subsets.items():
        for pi_system, pi_label in (("11", "pageindex_tree"), ("12", "pageindex_agent")):
            for baseline, label in (("5", "hybrid"), ("10", "raptor")):
                key = f"{subset_name}|{pi_label}_vs_{label}"
                tests[key] = _paired_contrast(
                    _sub_scores(scores.get(pi_system, {}), qids),
                    _sub_scores(scores.get(baseline, {}), qids),
                    qids, question_meta, seed_key="H4|" + key, resamples=resamples,
                )
    holm = _apply_holm_to_tests(tests)
    for key, test in tests.items():
        test["p_adjusted"] = holm["adjusted_p"].get(key)
    primary_keys = [
        "long_documents|pageindex_tree_vs_hybrid",
        "long_documents|pageindex_tree_vs_raptor",
        "cross_section_or_multi_step|pageindex_tree_vs_hybrid",
        "cross_section_or_multi_step|pageindex_tree_vs_raptor",
    ]
    decisions = {
        key: _superiority_decision(tests[key], p_adjusted=holm["adjusted_p"].get(key))
        for key in primary_keys
    }
    if any(d["status"] == "supported" for d in decisions.values()) and all(d["status"] == "supported" for d in decisions.values()):
        overall = {"status": "supported", "reason": "PageIndex tree search positive vs both Hybrid and RAPTOR in both primary subgroups after Holm"}
    elif all(d["status"] == "insufficient_data" for d in decisions.values()):
        overall = {"status": "insufficient_data", "reason": "No primary subgroup has enough paired observations"}
    elif all(d["status"] == "contradicted" for d in decisions.values()):
        overall = {"status": "contradicted", "reason": "All primary PageIndex contrasts significantly favor baselines"}
    else:
        overall = {"status": "inconclusive", "reason": "Mixed or non-significant primary contrasts; do not treat as rejection or support"}
    return {
        "hypothesis": "H4",
        "definition": "PageIndex (primary system 11 Tree Search; secondary 12 agent) Recall@5 > Hybrid (5) and RAPTOR (10) in long-document subgroup (>200 physical pages) and in cross_section OR multi_step_required subgroup; Holm within H4 contrast family.",
        "systems": {"pageindex_primary": "11", "pageindex_secondary": "12", "baselines": ["5", "10"]},
        "metric": PRIMARY_METRIC,
        "subsets": {name: len(qids) for name, qids in subsets.items()},
        "tests": tests,
        "holm": holm,
        "primary_decisions": decisions,
        "decision": overall,
        "status": overall["status"],
    }


def analyze_h5(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    latency_ms: Mapping[str, Mapping[str, float]] | None = None,
    cost_usd_per_query: Mapping[str, Mapping[str, float]] | None = None,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """H5: PageIndex accuracy gain (not assumed) comes with higher latency and cost."""
    main = _main_qids(question_meta)
    accuracy = _paired_contrast(
        _sub_scores(scores.get("11", {}), main),
        _sub_scores(scores.get("5", {}), main),
        main, question_meta, seed_key="H5|accuracy", resamples=resamples,
    )
    acc_decision = _superiority_decision(accuracy, p_adjusted=accuracy.get("permutation_p"))
    resource_results: dict[str, Any] = {}
    missing_resources: list[str] = []
    for label, resource_map in (("latency", latency_ms), ("cost", cost_usd_per_query)):
        if not resource_map or "11" not in resource_map or "5" not in resource_map:
            missing_resources.append(label)
            resource_results[label] = {"status": "pending_measurement", "n": 0}
            continue
        qids = sorted(
            q for q in main
            if resource_map["11"].get(q) is not None and resource_map["5"].get(q) is not None
        )
        if not qids:
            missing_resources.append(label)
            resource_results[label] = {"status": "pending_measurement", "n": 0}
            continue
        vals_pi = [float(resource_map["11"][q]) for q in qids]
        vals_hy = [float(resource_map["5"][q]) for q in qids]
        diffs = np.asarray(vals_pi, dtype=float) - np.asarray(vals_hy, dtype=float)
        rng = np.random.default_rng(_stable_seed("H5", label))
        indices = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
        draw_means = diffs[indices].mean(axis=1)
        ci = [float(x) for x in np.quantile(draw_means, [0.025, 0.975])]
        median_pi = float(np.median(vals_pi))
        median_hy = float(np.median(vals_hy))
        ratio = median_pi / median_hy if median_hy > 0 else None
        higher = ci[0] > 0 and (ratio is None or ratio > 1.0)
        resource_results[label] = {
            "n": len(qids),
            "pageindex_median": median_pi,
            "hybrid_median": median_hy,
            "median_ratio": ratio,
            "mean_difference_ci95": ci,
            "higher": bool(higher),
            "status": "measured_paired_bootstrap",
        }
    accuracy_gain = acc_decision["status"] == "supported"
    if acc_decision["status"] == "contradicted":
        overall = {"status": "not_supported_premise_missing", "reason": "PageIndex accuracy gain is contradicted; do not assume a tradeoff"}
    elif acc_decision["status"] in ("inconclusive", "insufficient_data"):
        overall = {"status": "inconclusive", "reason": "Accuracy gain not established; H5 premise cannot be assumed"}
    elif missing_resources:
        overall = {"status": "pending_measurement", "reason": "Accuracy gain established but resource measurements missing: " + ", ".join(missing_resources)}
    elif resource_results["latency"].get("higher") and resource_results["cost"].get("higher"):
        overall = {"status": "supported", "reason": "Accuracy gain established and both latency and cost per query higher"}
    else:
        overall = {"status": "contradicted", "reason": "Accuracy gain established but either latency or cost per query is not higher"}
    return {
        "hypothesis": "H5",
        "definition": "First test whether PageIndex (11) Accuracy (Recall@5) > Hybrid (5); never assume it. If positive, support tradeoff only if paired latency and cost per query are both higher (95% bootstrap CI lower > 0 and median ratio > 1).",
        "systems": {"pageindex": "11", "comparator": "5"},
        "accuracy_test": accuracy,
        "accuracy_decision": acc_decision,
        "accuracy_gain_assumed": False,
        "resource_results": resource_results,
        "missing_resources": missing_resources,
        "decision": overall,
        "status": overall["status"],
    }


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) < 3:
        return float("nan")
    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        sorted_vals = v[order]
        i = 0
        while i < len(v):
            j = i + 1
            while j < len(v) and sorted_vals[j] == sorted_vals[i]:
                j += 1
            avg_rank = (i + 1 + j) / 2.0
            r[order[i:j]] = avg_rank
            i = j
        return r
    rx = ranks(x_arr)
    ry = ranks(y_arr)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _cluster_spearman(
    observations: Sequence[Mapping[str, Any]],
    *,
    x_field: str,
    y_field: str,
    resamples: int = 2_000,
    seed_key: str = "H6",
) -> dict[str, Any]:
    obs = [o for o in observations if o.get(x_field) is not None and o.get(y_field) is not None]
    n = len(obs)
    if n < 20:
        return {"n": n, "spearman_rho": None, "bootstrap_95_ci": None, "status": "insufficient_data"}
    rho = _spearman([o[x_field] for o in obs], [o[y_field] for o in obs])
    if math.isnan(rho):
        return {"n": n, "spearman_rho": None, "bootstrap_95_ci": None, "status": "insufficient_data"}
    docs: dict[str, list[int]] = defaultdict(list)
    clusters: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, o in enumerate(obs):
        doc = str(o.get("document_id", "unknown"))
        docs[doc].append(idx)
        cluster = str(o.get("evidence_cluster_id", o.get("question_id", idx)))
        clusters[(doc, cluster)].append(idx)
    rng = np.random.default_rng(_stable_seed(seed_key, x_field, y_field))
    samples = []
    for _ in range(resamples):
        selected: list[int] = []
        doc_keys = list(docs.keys())
        for _doc_i in rng.integers(0, len(doc_keys), size=len(doc_keys)):
            doc = doc_keys[int(_doc_i)]
            doc_clusters = [key for key in clusters if key[0] == doc]
            if not doc_clusters:
                continue
            for _c_i in rng.integers(0, len(doc_clusters), size=len(doc_clusters)):
                selected.extend(clusters[doc_clusters[int(_c_i)]])
        if len(selected) >= 3:
            value = _spearman(
                [obs[i][x_field] for i in selected],
                [obs[i][y_field] for i in selected],
            )
            if not math.isnan(value):
                samples.append(value)
    ci = [float(x) for x in np.quantile(samples, [0.025, 0.975])] if samples else None
    if ci and ci[0] > 0:
        decision = "positive_association"
    elif ci and ci[1] < 0:
        decision = "negative_association"
    else:
        decision = "inconclusive"
    return {
        "n": n, "spearman_rho": rho, "bootstrap_95_ci": ci,
        "status": decision, "bootstrap_resamples": len(samples),
        "note": "Cluster bootstrap over document and evidence cluster; association is not causation.",
    }


def analyze_h6(
    *,
    scores: Mapping[str, Mapping[str, float]],
    answer_outcomes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    question_meta: Mapping[str, Mapping[str, Any]],
    resamples: int = 2_000,
) -> dict[str, Any]:
    """H6: association between retrieval success and answer correctness/faithfulness."""
    verdict_value = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "abstain": 0.0}
    faith_value = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}
    observations: list[dict[str, Any]] = []
    condition_table: dict[str, dict[str, int]] = defaultdict(
        lambda: {"correct": 0, "partial": 0, "wrong": 0, "abstain": 0, "faithful": 0, "partial_faithful": 0, "unfaithful": 0, "technical_error": 0}
    )
    for system_id, by_q in answer_outcomes.items():
        for qid, outcome in by_q.items():
            if question_meta.get(qid, {}).get("answerable") is False:
                continue
            if outcome.get("technical_error"):
                cond = str(outcome.get("evidence_condition", "unknown"))
                condition_table[cond]["technical_error"] += 1
                continue
            verdict = str(outcome.get("verdict", "wrong"))
            faith = str(outcome.get("faithfulness", "unsupported"))
            cond = str(outcome.get("evidence_condition", "unknown"))
            condition_table[cond][verdict if verdict in condition_table[cond] else "wrong"] += 1
            faith_key = {"supported": "faithful", "partially_supported": "partial_faithful", "unsupported": "unfaithful"}.get(faith, "unfaithful")
            condition_table[cond][faith_key] += 1
            score_val = scores.get(system_id, {}).get(qid)
            if score_val is None:
                continue
            meta = question_meta.get(qid, {})
            observations.append({
                "system_id": system_id,
                "question_id": qid,
                "document_id": meta.get("document_id"),
                "evidence_cluster_id": meta.get("evidence_cluster_id", qid),
                "recall_at_5": float(score_val),
                "correctness": verdict_value.get(verdict, 0.0),
                "faithfulness": faith_value.get(faith, 0.0),
            })
    correctness = _cluster_spearman(observations, x_field="recall_at_5", y_field="correctness", resamples=resamples, seed_key="H6|correct")
    faithfulness = _cluster_spearman(observations, x_field="recall_at_5", y_field="faithfulness", resamples=resamples, seed_key="H6|faith")
    if correctness["status"] == "positive_association" and faithfulness["status"] == "positive_association":
        decision = {"status": "supported_association_only", "reason": "Positive cluster-bootstrap CI for both correctness and faithfulness; association, not causation"}
    elif correctness["status"] == "negative_association" and faithfulness["status"] == "negative_association":
        decision = {"status": "contradicted", "reason": "Negative association for both outcomes"}
    elif correctness["status"] == "insufficient_data" and faithfulness["status"] == "insufficient_data":
        decision = {"status": "insufficient_data", "reason": "Fewer than 20 valid answer observations"}
    else:
        decision = {"status": "inconclusive", "reason": "CI includes 0 for at least one outcome; insufficient evidence is not rejection"}
    return {
        "hypothesis": "H6",
        "definition": "Spearman association between per-question Recall@5 and judged correctness/faithfulness across systems; hierarchical document/evidence-cluster bootstrap 95% CI; no causal claim.",
        "note": "Technical errors excluded from correlation and reported separately; correctness 1/0.5/0; faithfulness 1/0.5/0.",
        "correctness_association": correctness,
        "faithfulness_association": faithfulness,
        "evidence_condition_table": dict(condition_table),
        "decision": decision,
        "status": decision["status"],
    }


def _document_delta_mean(
    delta_by_q: Mapping[str, float],
    qids: Sequence[str],
    question_meta: Mapping[str, Mapping[str, Any]],
    *,
    resamples: int = 2_000,
    seed_key: str,
) -> dict[str, Any]:
    pairs = [q for q in qids if q in delta_by_q]
    if not pairs:
        return {"n": 0, "mean_delta": None, "bootstrap_95_ci": None, "status": "insufficient_data"}
    doc_groups: dict[str, list[float]] = defaultdict(list)
    field_of_doc: dict[str, str] = {}
    for q in pairs:
        meta = question_meta.get(q, {})
        doc = str(meta.get("document_id", "unknown"))
        doc_groups[doc].append(float(delta_by_q[q]))
        field_of_doc[doc] = str(meta.get("field", "unknown"))
    docs = sorted(doc_groups)
    by_field: dict[str, list[str]] = defaultdict(list)
    for doc in docs:
        by_field[field_of_doc[doc]].append(doc)
    observed = _mean([delta_by_q[q] for q in pairs])
    rng = np.random.default_rng(_stable_seed(seed_key))
    samples = []
    for _ in range(resamples):
        selected_docs: list[str] = []
        for field, field_docs in by_field.items():
            draws = rng.integers(0, len(field_docs), size=len(field_docs))
            selected_docs.extend(field_docs[int(i)] for i in draws)
        vals = [v for doc in selected_docs for v in doc_groups[doc]]
        if vals:
            samples.append(float(np.mean(vals)))
    ci = [float(x) for x in np.quantile(samples, [0.025, 0.975])] if samples else None
    return {
        "n": len(pairs), "n_documents": len(docs), "mean_delta": observed,
        "bootstrap_95_ci": ci, "bootstrap_resamples": len(samples),
        "status": "computed",
    }


def analyze_h7(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    resamples: int = 2_000,
) -> dict[str, Any]:
    """H7: PageIndex advantage disappears in weak heading-structure documents."""
    main = _main_qids(question_meta)
    def heading_class(q: str) -> str | None:
        features = question_meta[q].get("document_features") or {}
        return features.get("heading_quality_class")
    def is_scanned(q: str) -> bool:
        features = question_meta[q].get("document_features") or {}
        return float(features.get("scan_like_ratio") or 0.0) >= 0.5
    weak = [q for q in main if heading_class(q) == "weak"]
    strong = [q for q in main if heading_class(q) == "strong"]
    delta_all = {
        q: float(scores.get("11", {}).get(q, float("nan"))) - float(scores.get("5", {}).get(q, float("nan")))
        for q in main
        if scores.get("11", {}).get(q) is not None and scores.get("5", {}).get(q) is not None
    }
    delta_all = {q: v for q, v in delta_all.items() if not math.isnan(v)}
    weak_res = _document_delta_mean(delta_all, weak, question_meta, resamples=resamples, seed_key="H7|weak")
    strong_res = _document_delta_mean(delta_all, strong, question_meta, resamples=resamples, seed_key="H7|strong")
    effects = {}
    for label, qids in (("weak", weak), ("strong", strong)):
        effects[label] = _paired_contrast(
            _sub_scores(scores.get("11", {}), qids), _sub_scores(scores.get("5", {}), qids),
            qids, question_meta, seed_key=f"H7|{label}", resamples=min(resamples, 10_000),
        )
    interaction = None
    if weak_res.get("bootstrap_95_ci") and strong_res.get("bootstrap_95_ci"):
        interaction = strong_res["mean_delta"] - weak_res["mean_delta"]
    weak_upper = weak_res.get("bootstrap_95_ci", [None, None])[1] if weak_res.get("bootstrap_95_ci") else None
    absence_ok = weak_upper is not None and weak_upper <= H7_ABSENCE_MARGIN
    sensitivity_ex_scans = None
    if weak:
        weak_nonscan = [q for q in weak if not is_scanned(q)]
        sensitivity_ex_scans = _paired_contrast(
            _sub_scores(scores.get("11", {}), weak_nonscan), _sub_scores(scores.get("5", {}), weak_nonscan),
            weak_nonscan, question_meta, seed_key="H7|weak_nonscan", resamples=min(resamples, 10_000),
        )
    if weak_res.get("status") == "insufficient_data" or strong_res.get("status") == "insufficient_data":
        decision = {"status": "insufficient_data", "reason": "Weak or strong heading group has too few paired observations"}
    elif not absence_ok:
        decision = {"status": "contradicted", "reason": f"Weak-heading PageIndex-Hybrid 95% CI upper bound > {H7_ABSENCE_MARGIN}; advantage does not disappear"}
    elif interaction is not None and interaction > 0:
        decision = {"status": "supported", "reason": "Weak-heading advantage within absence margin and strong-minus-weak interaction positive"}
    else:
        decision = {"status": "inconclusive", "reason": "Weak-heading advantage absent but strong-vs-weak interaction not positive"}
    return {
        "hypothesis": "H7",
        "definition": "Heading quality class from fixed document features (weak: coverage<0.20 or quality<0.30; strong: quality>=0.65). Weak-heading PageIndex(11)-Hybrid(5) advantage disappears if paired 95% CI upper bound <= 0.05; interaction strong-minus-weak also reported.",
        "systems": {"pageindex": "11", "comparator": "5"},
        "metric": PRIMARY_METRIC,
        "subsets": {"weak_n": len(weak), "strong_n": len(strong), "weak_excluding_scans_n": len([q for q in weak if not is_scanned(q)])},
        "weak_effect": weak_res,
        "strong_effect": strong_res,
        "paired_effects": effects,
        "strong_minus_weak_interaction": interaction,
        "weak_absence_margin": H7_ABSENCE_MARGIN,
        "weak_absence_ok": bool(absence_ok),
        "sensitivity_weak_excluding_scans": sensitivity_ex_scans,
        "decision": decision,
        "status": decision["status"],
    }


def apply_global_holm(results: Mapping[str, Mapping[str, Any]], alpha: float = ALPHA) -> dict[str, Any]:
    """Holm-adjust the seven hypothesis primary p-values as one confirmatory family."""
    pvals: dict[str, float] = {}
    for name, result in results.items():
        if name == "H1":
            p = result.get("tests", {}).get("primary_paraphrase", {}).get("permutation_p")
        elif name == "H2":
            p = result.get("tests", {}).get("primary_proper_or_date_vs_hybrid", {}).get("permutation_p")
        elif name == "H3":
            tests = result.get("tests", {})
            ps = [tests.get(k, {}).get("permutation_p") for k in ("hybrid_vs_bm25", "hybrid_vs_dense")]
            ps = [x for x in ps if x is not None]
            p = max(ps) if ps else None
        elif name == "H4":
            ps = [v.get("permutation_p") for v in result.get("tests", {}).values() if v.get("permutation_p") is not None]
            p = max(ps) if ps else None
        elif name == "H5":
            p = result.get("accuracy_test", {}).get("permutation_p")
        elif name == "H6":
            p = None  # CI-based association; not a single p-value
        elif name == "H7":
            p = result.get("paired_effects", {}).get("weak", {}).get("permutation_p")
        if p is not None:
            pvals[name] = float(p)
    return holm_adjust(pvals, alpha=alpha) if pvals else {"raw_p": {}, "adjusted_p": {}, "rejected": {}, "family_size": 0, "alpha": alpha}


def analyze_all_hypotheses(
    *,
    scores: Mapping[str, Mapping[str, float]],
    question_meta: Mapping[str, Mapping[str, Any]],
    semantic_verdicts: Mapping[str, str] | None = None,
    answer_outcomes: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    latency_ms: Mapping[str, Mapping[str, float]] | None = None,
    cost_usd_per_query: Mapping[str, Mapping[str, float]] | None = None,
    resamples: int = 10_000,
) -> dict[str, Any]:
    results = {
        "H1": analyze_h1(scores=scores, question_meta=question_meta, resamples=resamples),
        "H2": analyze_h2(scores=scores, question_meta=question_meta, resamples=resamples),
        "H3": analyze_h3(scores=scores, question_meta=question_meta, resamples=resamples),
        "H4": analyze_h4(scores=scores, question_meta=question_meta, resamples=resamples),
        "H5": analyze_h5(scores=scores, question_meta=question_meta, latency_ms=latency_ms, cost_usd_per_query=cost_usd_per_query, resamples=resamples),
        "H6": analyze_h6(scores=scores, answer_outcomes=answer_outcomes or {}, question_meta=question_meta, resamples=min(resamples, 2_000)),
        "H7": analyze_h7(scores=scores, question_meta=question_meta, resamples=min(resamples, 2_000)),
    }
    return {
        "thresholds": DECISION_THRESHOLDS,
        "hypotheses": results,
        "global_holm_primary": apply_global_holm(results),
        "semantic_verdicts": dict(semantic_verdicts or {}),
        "notes": [
            "insufficient power/data is not treated as rejection",
            "H5 does not assume PageIndex accuracy gain",
            "H6 reports association only, not causation",
            "H7 weak heading class is fixed from document features before results",
        ],
    }
