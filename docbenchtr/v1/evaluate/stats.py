"""Paired statistics, multiple testing and stability (Ö13-Ö15, K12)."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from ..protocol import MAIN_SEED


def _stable_seed(*parts: str) -> int:
    digest = hashlib.sha256((str(MAIN_SEED) + "|" + "|".join(parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def exact_sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test with ties removed."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = min(wins, losses)
    p = 2.0 * sum(math.comb(n, i) for i in range(tail + 1)) / (2 ** n)
    return min(1.0, p)


def paired_sign_summary(differences: Sequence[float]) -> dict[str, Any]:
    values = [float(v) for v in differences]
    wins = sum(v > 0 for v in values)
    losses = sum(v < 0 for v in values)
    ties = sum(v == 0 for v in values)
    return {
        "n": len(values),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "ties_removed_n": wins + losses,
        "exact_two_sided_sign_test_p": exact_sign_test(wins, losses),
    }


def _percentile_ci(samples: np.ndarray) -> list[float]:
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return [float(lower), float(upper)]


def hierarchical_paired_bootstrap(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    field_of_question: Mapping[str, str],
    document_of_question: Mapping[str, str],
    cluster_of_question: Mapping[str, str] | None = None,
    questions_per_field: int = 20,
    resamples: int = 10_000,
    seed_key: str = "bootstrap",
) -> dict[str, Any]:
    """Paired bootstrap: documents within field, evidence clusters within document.

    The same draw is used for both systems.  Questions are weighted by their
    inclusion in sampled evidence clusters within sampled documents.
    """
    cluster_of_question = cluster_of_question or {}
    paired_ids = [
        qid for qid in scores_a
        if qid in scores_b
        and field_of_question.get(qid) is not None
        and document_of_question.get(qid) is not None
    ]
    if not paired_ids:
        raise ValueError("No paired questions with metadata")
    diffs = {qid: float(scores_a[qid]) - float(scores_b[qid]) for qid in paired_ids}
    observed = float(np.mean([diffs[qid] for qid in paired_ids]))
    # Precompute cluster mean differences and doc key lists once; preserve the
    # exact RNG call sequence (choice -> integers in NumPy 2.2) so outputs are
    # bitwise identical to the reference implementation.
    structure: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for qid in paired_ids:
        field = field_of_question[qid]
        doc = document_of_question[qid]
        cluster = cluster_of_question.get(qid, qid)
        structure[field][doc][cluster].append(qid)
    fields: list[tuple[int, list[tuple[int, tuple[float, ...]]]]] = []
    for field, docs in structure.items():
        doc_keys = list(docs.keys())
        doc_entries: list[tuple[int, tuple[float, ...]]] = []
        for doc_key in doc_keys:
            clusters = docs[doc_key]
            cluster_keys = list(clusters.keys())
            means = tuple(
                float(np.mean([diffs[qid] for qid in clusters[cluster_key]]))
                for cluster_key in cluster_keys
            )
            doc_entries.append((len(cluster_keys), means))
        fields.append((len(doc_keys), doc_entries))
    rng = np.random.default_rng(_stable_seed(seed_key))
    draws = np.empty(resamples, dtype=float)
    integers = rng.integers
    for index in range(resamples):
        cluster_total = 0.0
        cluster_weight = 0.0
        for n_docs, doc_entries in fields:
            sampled_docs = integers(0, n_docs, size=n_docs).tolist()
            for doc_index in sampled_docs:
                n_clusters, means = doc_entries[doc_index]
                sampled_clusters = integers(0, n_clusters, size=n_clusters).tolist()
                for cluster_index in sampled_clusters:
                    cluster_total += means[cluster_index]
                    cluster_weight += 1.0
        draws[index] = cluster_total / cluster_weight if cluster_weight else 0.0
    return {
        "observed_mean_difference": observed,
        "bootstrap_95_ci": _percentile_ci(draws),
        "bootstrap_resamples": resamples,
        "n_questions": len(paired_ids),
        "n_documents": len({document_of_question[q] for q in paired_ids}),
        "hierarchy": "field -> document -> evidence_cluster -> question",
        "seed_key": seed_key,
    }


def paired_question_bootstrap(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    resamples: int = 10_000,
    seed_key: str = "question_bootstrap",
) -> dict[str, Any]:
    paired = [qid for qid in scores_a if qid in scores_b]
    if not paired:
        raise ValueError("No paired questions")
    diffs = np.asarray([float(scores_a[q]) - float(scores_b[q]) for q in paired], dtype=float)
    rng = np.random.default_rng(_stable_seed(seed_key))
    indices = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    samples = diffs[indices].mean(axis=1)
    return {
        "observed_mean_difference": float(diffs.mean()),
        "bootstrap_95_ci": _percentile_ci(samples),
        "bootstrap_resamples": resamples,
        "n_questions": len(paired),
    }


def document_sign_flip_test(
    differences_by_question: Mapping[str, float],
    *,
    document_of_question: Mapping[str, str],
    resamples: int = 10_000,
    seed_key: str = "signflip",
) -> dict[str, Any]:
    """Document-level paired sign-flip permutation test for the mean difference."""
    by_doc: dict[str, list[float]] = defaultdict(list)
    for qid, diff in differences_by_question.items():
        doc = document_of_question.get(qid)
        if doc is None:
            continue
        by_doc[doc].append(float(diff))
    if not by_doc:
        raise ValueError("No question differences with document metadata")
    docs = sorted(by_doc)
    counts = np.asarray([len(by_doc[d]) for d in docs], dtype=float)
    doc_sums = np.asarray([sum(by_doc[d]) for d in docs], dtype=float)
    total_n = counts.sum()
    observed = float(doc_sums.sum() / total_n)
    rng = np.random.default_rng(_stable_seed(seed_key))
    flips = rng.choice([-1.0, 1.0], size=(resamples, len(docs)))
    permuted = (flips * doc_sums).sum(axis=1) / total_n
    extreme = int(np.count_nonzero(np.abs(permuted) >= abs(observed) - 1e-12))
    p_value = (1 + extreme) / (resamples + 1)
    return {
        "observed_mean_difference": observed,
        "permutation_p_two_sided": p_value,
        "resamples": resamples,
        "n_documents": len(docs),
        "n_questions": int(total_n),
        "unit": "document (all question signs in a document flip together)",
    }


def holm_adjust(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, Any]:
    items = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items, start=1):
        value = min(1.0, (m - rank + 1) * float(p))
        running = max(running, value)
        adjusted[name] = running
    rejected = {name: adjusted[name] <= alpha for name in [k for k, _ in items]}
    return {
        "alpha": alpha,
        "family_size": m,
        "raw_p": {name: float(p) for name, p in p_values.items()},
        "adjusted_p": adjusted,
        "rejected": rejected,
        "order": [name for name, _ in items],
    }


def leave_one_document_out(
    scores_by_method: Mapping[str, Mapping[str, float]],
    *,
    document_of_question: Mapping[str, str],
    metric: str = "recall@5",
) -> dict[str, Any]:
    """Ranking sensitivity when each document is removed (AS7, K12)."""
    documents = sorted({document_of_question[q] for scores in scores_by_method.values() for q in scores})
    results = {}
    for removed in documents:
        means = {}
        for method, scores in scores_by_method.items():
            values = [
                float(score) for qid, score in scores.items()
                if document_of_question.get(qid) != removed
            ]
            means[method] = sum(values) / len(values) if values else None
        ranking = sorted(
            [m for m, v in means.items() if v is not None],
            key=lambda m: (-means[m], m),
        )
        results[removed] = {"means": means, "ranking": ranking, "metric": metric}
    return {"removed_documents": results, "n_documents": len(documents)}


def independent_binary_power_n(
    discordance_rate: float,
    n: int,
    alpha: float = 0.05,
) -> float:
    """Minimum detectable difference for paired binary outcomes (Ö6 example)."""
    z_alpha = 1.959963984540054  # two-sided 5%
    z_beta = 0.8416212335729143  # 80% power
    return (z_alpha + z_beta) * math.sqrt(max(0.0, discordance_rate) / n)


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def simulate_power_from_dev_diffs(
    dev_differences: Sequence[float],
    *,
    n_values: Sequence[int] = (642,),
    resamples: int = 1_000,
    alpha: float = 0.05,
    seed_key: str = "power",
) -> dict[str, Any]:
    """Planning simulation from observed dev question differences.

    Resamples n differences from the empirical dev distribution and evaluates
    the normal-approximation two-sided test on the mean difference.  Using the
    empirical distribution preserves fractional Recall and clustering only
    approximately; document-level clustering is reported separately.
    """
    observed = np.asarray([float(v) for v in dev_differences], dtype=float)
    if len(observed) < 2:
        raise ValueError("At least two dev differences are required")
    rng = np.random.default_rng(_stable_seed(seed_key))
    rows = []
    for n in n_values:
        samples = rng.choice(observed, size=(resamples, n), replace=True)
        means = samples.mean(axis=1)
        stds = samples.std(axis=1, ddof=1)
        z = np.where(stds > 0, means / (stds / math.sqrt(n)), 0.0)
        pvals = np.asarray([_normal_two_sided_p(float(value)) for value in z])
        rows.append({
            "n_questions": int(n),
            "power": float(np.mean(pvals < alpha)),
            "mean_sample_sd": float(np.mean(stds)),
            "resamples": resamples,
        })
    return {
        "method": "empirical bootstrap from dev differences; normal-approximation two-sided test",
        "alpha": alpha,
        "observed_dev_mean_difference": float(observed.mean()),
        "observed_dev_sd": float(observed.std(ddof=1)),
        "rows": rows,
        "note": "Planning simulation only; not a substitute for pre-registered equivalence tests.",
    }
