"""Automatic question filters with versioned Turkish normalization (Ö3, Ö4, S4)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from ..protocol import (
    DIRECT_LOCATION_PATTERNS,
    NEAR_DUPLICATE_COSINE,
    OVERLAP_FLAG_THRESHOLD,
)

NORMALIZATION_VERSION = "tr-normalize-v1"
STOPWORD_VERSION = "tr-stopwords-v1"
STEMMER_VERSION = "snowball-turkish-3.0.1"

TURKISH_STOPWORDS = frozenset({
    "acaba", "ama", "ancak", "artık", "aslında", "az", "bazı", "belki", "biri",
    "birkaç", "birşey", "biz", "bu", "buna", "bunda", "bundan", "bunlar",
    "bunları", "bunların", "bunu", "bunun", "çok", "çünkü", "da", "daha",
    "de", "defa", "diğer", "diye", "eğer", "en", "gibi", "hem", "hep",
    "hepsi", "her", "hiç", "için", "ile", "ise", "kez", "ki", "kim", "mı",
    "mu", "mü", "mi", "nasıl", "ne", "neden", "nedenle", "nerde", "nerede",
    "nereye", "niçin", "niye", "o", "olan", "olarak", "oldu", "olduğu",
    "olmak", "olması", "olsa", "olup", "olur", "olursa", "onda", "ondan",
    "onlar", "onları", "onların", "onu", "onun", "örneğin", "öyle", "sanki",
    "şayet", "şey", "siz", "şu", "şuna", "şunda", "şundan", "şunları",
    "şunu", "şunun", "tüm", "ve", "veya", "ya", "yani", "yine", "yoksa",
    "şöyle", "böyle", "herhangi", "kadar", "sonra", "önce", "altında",
    "üzerinde", "değil", "var", "yok", "mıdır", "midir", "mudur", "müdür",
    "nedir", "kimdir", "hangi", "hangisi", "kaç", "kaçtır", "nerede",
})

_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_DIRECT_LOCATION_RES = tuple(re.compile(p, re.IGNORECASE) for p in DIRECT_LOCATION_PATTERNS)

_stemmer = None


@dataclass(frozen=True)
class FilterConfig:
    overlap_flag_threshold: float = OVERLAP_FLAG_THRESHOLD
    near_duplicate_cosine: float = NEAR_DUPLICATE_COSINE
    reject_direct_location_main_set: bool = True


def normalize_turkish(text: str) -> str:
    """Versioned Turkish lowercase + NFKC + punctuation removal.

    Equivalent to the original translate + two regex passes, implemented with
    two single-character replacements and one Unicode non-word pass (verified
    on 10k fuzz strings by ``benchmarks/perf/verify_equivalence.py``).
    """
    value = unicodedata.normalize("NFKC", text or "")
    value = value.replace("İ", "i").replace("I", "ı").casefold()
    return _NON_WORD_RE.sub(" ", value).strip()


@lru_cache(maxsize=131072)
def _stem_turkish_cached(word: str) -> str:
    global _stemmer
    if _stemmer is None:
        try:
            from snowballstemmer import stemmer as make_stemmer  # type: ignore

            _stemmer = make_stemmer("turkish")
        except Exception:  # pragma: no cover - minimal fallback
            _stemmer = False
    if _stemmer is False:
        return word[:6]
    return str(_stemmer.stemWord(word))


def stem_turkish(word: str) -> str:
    """Pure Snowball Turkish stemmer with a bounded lru_cache."""
    return _stem_turkish_cached(word)


def content_words(text: str) -> list[str]:
    tokens = normalize_turkish(text).split()
    return [token for token in tokens if len(token) > 1 and token not in TURKISH_STOPWORDS]


def content_overlap(question: str, evidence_text: str) -> dict[str, Any]:
    """Share of question content words present in the evidence text.

    Raw and stemmed variants are reported separately.  If the question has no
    content word (or evidence text no comparable token), the ratio is undefined
    (``None``) rather than zero.
    """
    q_words = content_words(question)
    if not q_words:
        return {
            "raw": None,
            "stemmed": None,
            "content_word_count": 0,
            "raw_matched": [],
            "stemmed_matched": [],
        }
    evidence_tokens = set(normalize_turkish(evidence_text).split())
    evidence_stems = {stem_turkish(token) for token in evidence_tokens}
    if not evidence_tokens:
        return {
            "raw": None,
            "stemmed": None,
            "content_word_count": len(q_words),
            "raw_matched": [],
            "stemmed_matched": [],
        }
    raw_matched = [w for w in q_words if w in evidence_tokens]
    q_stems = [stem_turkish(w) for w in q_words]
    stemmed_matched = [w for w, s in zip(q_words, q_stems) if s in evidence_stems]
    return {
        "raw": len(raw_matched) / len(q_words),
        "stemmed": len(stemmed_matched) / len(q_words),
        "content_word_count": len(q_words),
        "raw_matched": raw_matched,
        "stemmed_matched": stemmed_matched,
    }


def direct_location_reference(question: str) -> str | None:
    normalized_input = unicodedata.normalize("NFKC", question or "")
    for pattern in _DIRECT_LOCATION_RES:
        match = pattern.search(normalized_input)
        if match:
            return match.group(0)
    # Also check the Turkish-normalized form for dotted capital İ variants.
    lowered = normalize_turkish(normalized_input)
    for pattern in _DIRECT_LOCATION_RES:
        match = pattern.search(lowered)
        if match:
            return match.group(0)
    return None


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(vector_a, vector_b))
    norm_a = sum(float(a) * float(a) for a in vector_a) ** 0.5
    norm_b = sum(float(b) * float(b) for b in vector_b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def filter_question(
    question: str,
    evidence_text: str,
    *,
    max_duplicate_cosine: float | None = None,
    control_group: bool = False,
    config: FilterConfig | None = None,
) -> dict[str, Any]:
    """Return filter measurements and flags.

    During the first-150 calibration, overlap/cosine thresholds are inspection
    flags (``calibration_flag_*``); the direct-location rule is enforced in the
    main set and only exempt for an explicitly labelled control group (S4).
    """
    config = config or FilterConfig()
    overlap = content_overlap(question, evidence_text)
    location = direct_location_reference(question)
    flags = {
        "normalization_version": NORMALIZATION_VERSION,
        "stopword_version": STOPWORD_VERSION,
        "stemmer_version": STEMMER_VERSION,
        "overlap_raw": overlap["raw"],
        "overlap_stemmed": overlap["stemmed"],
        "overlap_undefined": overlap["raw"] is None,
        "overlap_flag_raw": (
            overlap["raw"] is not None and overlap["raw"] > config.overlap_flag_threshold
        ),
        "overlap_flag_stemmed": (
            overlap["stemmed"] is not None
            and overlap["stemmed"] > config.overlap_flag_threshold
        ),
        "direct_location": location,
        "direct_location_reject_main": bool(
            location and config.reject_direct_location_main_set and not control_group
        ),
        "near_duplicate_cosine": max_duplicate_cosine,
        "near_duplicate_flag": (
            max_duplicate_cosine is not None
            and max_duplicate_cosine >= config.near_duplicate_cosine
        ),
    }
    flags["inspection_flags"] = [
        name for name in (
            "overlap_flag_raw",
            "overlap_flag_stemmed",
            "near_duplicate_flag",
            "overlap_undefined",
        )
        if flags[name]
    ]
    flags["reject_reasons"] = []
    if flags["direct_location_reject_main"]:
        flags["reject_reasons"].append("direct_location_reference")
    flags["accepted_main"] = not flags["reject_reasons"]
    return flags
