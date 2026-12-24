"""multilingual-e5-base tokenization limits and embedding cache (DENETIM K3)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ..chunking.windows import (
    TokenizerLike,
    Window,
    split_windows_and_verify,
)
from ..protocol import (
    E5_MAX_TOKENS,
    E5_OVERLAP_FRACTION,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
)


class QueryTooLongError(ValueError):
    """Raised instead of silently truncating an E5 query."""


class E5Tokenizer:
    """Lazy wrapper around the pinned E5 tokenizer (requires transformers)."""

    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        revision: str = EMBEDDING_REVISION,
    ) -> None:
        try:
            from transformers import AutoTokenizer  # type: ignore
        except Exception as error:  # pragma: no cover - environment problem
            raise RuntimeError("transformers is required for the real E5 tokenizer") from error
        self.model = model
        self.revision = revision
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=True)

    def count(self, text: str) -> int:
        # Includes the tokenizer's special tokens (<s>, </s>) exactly as E5 sees them.
        return len(self._tokenizer.encode(text, add_special_tokens=True))


def e5_query_text(query: str) -> str:
    return f"{QUERY_PREFIX}{query}"


def e5_passage_windows(
    tokenizer: TokenizerLike,
    text: str,
    *,
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = E5_OVERLAP_FRACTION,
) -> tuple[list[Window], dict[str, Any]]:
    """Split a page/context-added chunk with the E5 passage prefix."""
    windows, verification = split_windows_and_verify(
        tokenizer,
        text,
        prefix=PASSAGE_PREFIX,
        max_tokens=max_tokens,
        overlap_fraction=overlap_fraction,
    )
    if verification["clipped_tokens"] or verification["uncovered_tokens"]:
        raise AssertionError(f"E5 window truncation detected: {verification}")
    if windows and not verification["last_token_covered"]:
        raise AssertionError("Last token of the passage was not covered")
    stats = {
        "window_count": len(windows),
        "max_tokens": max_tokens,
        "overlap_fraction": overlap_fraction,
        "prefix": PASSAGE_PREFIX,
        **verification,
    }
    return windows, stats


def validate_query_length(tokenizer: TokenizerLike, query: str, max_tokens: int = E5_MAX_TOKENS) -> int:
    count = tokenizer.count(e5_query_text(query))
    if count > max_tokens:
        raise QueryTooLongError(
            f"Query uses {count} tokens including query prefix and special tokens "
            f"(limit {max_tokens}); refusing silent truncation"
        )
    return count


def embed_cache_key(
    *,
    kind: str,
    text: str,
    model: str = EMBEDDING_MODEL,
    revision: str = EMBEDDING_REVISION,
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = E5_OVERLAP_FRACTION,
    window_index: int = 0,
) -> str:
    if kind not in ("query", "passage"):
        raise ValueError("kind must be 'query' or 'passage'")
    prefix = QUERY_PREFIX if kind == "query" else PASSAGE_PREFIX
    payload = "|".join(
        [
            model,
            revision,
            kind,
            prefix,
            str(max_tokens),
            f"{overlap_fraction:.6f}",
            str(window_index),
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class EmbeddingCache:
    """Content-addressed cache; key changes when model/revision/text/limit change."""

    store: dict[str, list[float]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get_or_embed(
        self,
        key: str,
        embed_fn: Callable[[], Sequence[float]],
    ) -> list[float]:
        if key in self.store:
            self.hits += 1
            return list(self.store[key])
        self.misses += 1
        vector = [float(x) for x in embed_fn()]
        self.store[key] = vector
        return list(vector)

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self.store),
            "hits": self.hits,
            "misses": self.misses,
        }


def truncation_audit(
    tokenizer: TokenizerLike,
    texts: Sequence[str],
    *,
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = E5_OVERLAP_FRACTION,
) -> dict[str, Any]:
    """Audit all pages/chunks for silent E5 truncation."""
    over_limit_pages = 0
    over_limit_token_share = 0.0
    over_limit_text_token_share = 0.0
    total_tokens = 0
    total_full_tokens = 0
    tokens_over = 0
    tokens_beyond_limit = 0
    max_seen = 0
    clipped = 0
    uncovered = 0
    last_token_ok = True
    window_total = 0
    for text in texts:
        tokens = tokenizer.encode(text)
        content_count = len(tokens)
        full_count = tokenizer.count(PASSAGE_PREFIX + text)
        total_tokens += content_count
        total_full_tokens += full_count
        max_seen = max(max_seen, full_count)
        if full_count > max_tokens:
            over_limit_pages += 1
            tokens_over += content_count
            tokens_beyond_limit += full_count - max_tokens
        windows, stats = e5_passage_windows(
            tokenizer, text, max_tokens=max_tokens, overlap_fraction=overlap_fraction
        )
        window_total += len(windows)
        clipped += stats["clipped_tokens"]
        uncovered += stats["uncovered_tokens"]
        last_token_ok = last_token_ok and stats["last_token_covered"]
    if total_tokens:
        over_limit_text_token_share = tokens_over / total_tokens
    if total_full_tokens:
        over_limit_token_share = tokens_beyond_limit / total_full_tokens
    return {
        "texts": len(texts),
        "texts_over_limit": over_limit_pages,
        "total_content_tokens": total_tokens,
        "total_full_tokens": total_full_tokens,
        "tokens_in_over_limit_texts": tokens_over,
        "over_limit_text_token_share": over_limit_text_token_share,
        "tokens_beyond_limit": tokens_beyond_limit,
        "over_limit_token_share": over_limit_token_share,
        "max_full_tokens": max_seen,
        "max_tokens": max_tokens,
        "overlap_fraction": overlap_fraction,
        "window_count": window_total,
        "clipped_tokens": clipped,
        "uncovered_tokens": uncovered,
        "last_token_covered_all": last_token_ok,
    }
