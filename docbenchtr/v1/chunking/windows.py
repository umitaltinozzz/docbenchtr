"""Bounded token windows with explicit overlap and zero silent truncation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from ..protocol import E5_MAX_TOKENS, E5_OVERLAP_FRACTION, PASSAGE_PREFIX, QUERY_PREFIX


class TokenizerLike(Protocol):
    """Minimal tokenizer contract used by chunking and budget guards."""

    def encode(self, text: str) -> list[int]:
        """Raw content token ids without prefix or special tokens."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Decode content token ids back to text."""
        ...

    def count(self, text: str) -> int:
        """Exact total token count of ``text`` as sent to the model."""
        ...


class WindowError(ValueError):
    """Raised when a window cannot fit the token budget."""


class SimpleTokenizer:
    """Deterministic whitespace tokenizer for tests and synthetic corpora.

    ``count`` mirrors a tokenizer that adds ``special_tokens`` tokens and
    tokenizes whitespace-delimited words, so prefix overhead is counted.
    """

    def __init__(self, special_tokens: int = 2) -> None:
        self.special_tokens = special_tokens
        self._vocab: dict[str, int] = {}
        self._inverse: dict[int, str] = {}

    def _token_id(self, word: str) -> int:
        token_id = self._vocab.get(word)
        if token_id is None:
            token_id = len(self._vocab) + 1
            self._vocab[word] = token_id
            self._inverse[token_id] = word
        return token_id

    def encode(self, text: str) -> list[int]:
        vocab = self._vocab
        inverse = self._inverse
        words = text.split()
        ids = list(map(vocab.get, words))
        if None in ids:
            next_id = len(vocab) + 1
            for index, token_id in enumerate(ids):
                if token_id is None:
                    word = words[index]
                    token_id = vocab.get(word)
                    if token_id is None:
                        token_id = next_id
                        next_id += 1
                        vocab[word] = token_id
                        inverse[token_id] = word
                    ids[index] = token_id
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(map(self._inverse.__getitem__, ids))

    def count(self, text: str) -> int:
        return self.special_tokens + len(text.split())


@dataclass(frozen=True)
class Window:
    text: str
    token_start: int
    token_end: int
    token_count: int  # total including prefix/special tokens
    prefix: str = ""

    @property
    def content_tokens(self) -> int:
        return self.token_end - self.token_start


def _overhead_tokens(tokenizer: TokenizerLike, prefix: str) -> int:
    # count(prefix) includes special tokens; subtract count("") to keep only prefix tokens.
    return tokenizer.count(prefix) - tokenizer.count("")


def split_windows(
    tokenizer: TokenizerLike,
    text: str,
    *,
    prefix: str = "",
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = E5_OVERLAP_FRACTION,
) -> list[Window]:
    """Split ``text`` into windows that fit ``prefix + text <= max_tokens``.

    Overlap is computed from the usable text length after removing prefix and
    special-token overhead.  The union of all windows covers every content
    token: nothing is silently truncated.
    """
    if max_tokens < 1:
        raise WindowError("max_tokens must be positive")
    if not 0.0 <= overlap_fraction < 1.0:
        raise WindowError("overlap_fraction must be in [0, 1)")
    tokens = tokenizer.encode(text)
    if not tokens:
        return []
    overhead = _overhead_tokens(tokenizer, prefix)
    usable = max_tokens - overhead
    if usable < 1:
        raise WindowError(
            f"Prefix overhead {overhead} leaves no usable tokens in {max_tokens}"
        )
    overlap = int(math.floor(overlap_fraction * usable))
    step = max(1, usable - overlap)
    windows: list[Window] = []
    start = 0
    total = len(tokens)
    while start < total:
        end = min(start + usable, total)
        piece = tokenizer.decode(tokens[start:end])
        # Guard actual tokenization (BPE/SentencePiece boundaries can differ from slices).
        count = tokenizer.count(prefix + piece)
        while end > start and count > max_tokens:
            end -= 1
            piece = tokenizer.decode(tokens[start:end])
            count = tokenizer.count(prefix + piece)
        if end <= start:
            raise WindowError("Single token or prefix does not fit the token budget")
        windows.append(
            Window(
                text=piece,
                token_start=start,
                token_end=end,
                token_count=count,
                prefix=prefix,
            )
        )
        if end >= total:
            break
        next_start = end - overlap if end - overlap > start else start + 1
        # Cover continuity: never skip a token between windows.
        if next_start > end:
            raise WindowError("Internal window step error")
        start = next_start
    return windows


def split_windows_and_verify(
    tokenizer: TokenizerLike,
    text: str,
    *,
    prefix: str = "",
    max_tokens: int = E5_MAX_TOKENS,
    overlap_fraction: float = E5_OVERLAP_FRACTION,
    overhead: int | None = None,
) -> tuple[list[Window], dict[str, Any]]:
    """Combined split + verification using a single source encode.

    Output matches ``split_windows`` followed by ``assert_no_truncation``
    exactly; avoids a second encode and per-window set allocations.
    """
    if max_tokens < 1:
        raise WindowError("max_tokens must be positive")
    if not 0.0 <= overlap_fraction < 1.0:
        raise WindowError("overlap_fraction must be in [0, 1)")
    tokens = tokenizer.encode(text)
    total = len(tokens)
    if total == 0:
        return [], {
            "covered_tokens": 0,
            "uncovered_tokens": 0,
            "clipped_tokens": 0,
            "max_window_tokens": 0,
            "population_count": 0,
            "last_token_covered": True,
            "window_count": 0,
            "overlap_tokens": 0,
        }
    if overhead is None:
        overhead = _overhead_tokens(tokenizer, prefix)
    usable = max_tokens - overhead
    if usable < 1:
        raise WindowError(
            f"Prefix overhead {overhead} leaves no usable tokens in {max_tokens}"
        )
    overlap = int(math.floor(overlap_fraction * usable))
    windows: list[Window] = []
    start = 0
    while start < total:
        end = min(start + usable, total)
        piece = tokenizer.decode(tokens[start:end])
        count = tokenizer.count(prefix + piece)
        while end > start and count > max_tokens:
            end -= 1
            piece = tokenizer.decode(tokens[start:end])
            count = tokenizer.count(prefix + piece)
        if end <= start:
            raise WindowError("Single token or prefix does not fit the token budget")
        windows.append(
            Window(
                text=piece,
                token_start=start,
                token_end=end,
                token_count=count,
                prefix=prefix,
            )
        )
        if end >= total:
            break
        next_start = end - overlap if end - overlap > start else start + 1
        if next_start > end:
            raise WindowError("Internal window step error")
        start = next_start

    max_seen = 0
    covered_total = 0
    cursor = 0
    clipped = 0
    for window in windows:
        count = window.token_count
        if count > max_tokens:
            raise WindowError(f"Window has {count} tokens > {max_tokens}")
        if count > max_seen:
            max_seen = count
        start_i = window.token_start
        end_i = min(window.token_end, total)
        if end_i > cursor:
            covered_total += end_i - max(cursor, start_i)
            cursor = end_i
        if window.token_end - window.token_start > max_tokens:
            clipped += 1
    uncovered = total - covered_total
    last_token_covered = any(
        window.token_start <= total - 1 < window.token_end for window in windows
    )
    stats = {
        "covered_tokens": total - uncovered,
        "uncovered_tokens": uncovered,
        "clipped_tokens": clipped,
        "max_window_tokens": max_seen,
        "population_count": len(windows),
        "last_token_covered": last_token_covered,
        "window_count": len(windows),
        "overlap_tokens": window_overlap_total(windows),
    }
    return windows, stats


def assert_no_truncation(
    tokenizer: TokenizerLike,
    text: str,
    windows: Sequence[Window],
    *,
    prefix: str = "",
    max_tokens: int = E5_MAX_TOKENS,
) -> dict[str, Any]:
    """Verify full coverage, token bounds and zero clipped tokens."""
    tokens = tokenizer.encode(text)
    total = len(tokens)
    if total == 0:
        return {
            "covered_tokens": 0,
            "uncovered_tokens": 0,
            "clipped_tokens": 0,
            "max_window_tokens": 0,
            "population_count": 0 if windows else 0,
            "last_token_covered": True,
            "window_count": len(windows),
            "overlap_tokens": 0,
        }
    covered = [False] * total
    max_seen = 0
    for window in windows:
        count = tokenizer.count(prefix + window.text)
        max_seen = max(max_seen, count)
        if count > max_tokens:
            raise WindowError(f"Window has {count} tokens > {max_tokens}")
        for index in range(window.token_start, min(window.token_end, total)):
            covered[index] = True
    uncovered = sum(1 for flag in covered if not flag)
    clipped = sum(
        1
        for window in windows
        if window.token_end - window.token_start > max_tokens
    )
    return {
        "covered_tokens": total - uncovered,
        "uncovered_tokens": uncovered,
        "clipped_tokens": clipped,
        "max_window_tokens": max_seen,
        "population_count": len(windows),
        "last_token_covered": covered[-1],
        "window_count": len(windows),
        "overlap_tokens": window_overlap_total(windows),
    }


def window_populations(windows: Sequence[Window]) -> list[set[int]]:
    return [set(range(w.token_start, w.token_end)) for w in windows]


def window_overlap_total(windows: Sequence[Window]) -> int:
    if len(windows) < 2:
        return 0
    total = 0
    ordered = sorted(windows, key=lambda w: w.token_start)
    for previous, current in zip(ordered, ordered[1:]):
        total += max(0, min(previous.token_end, current.token_end) - current.token_start)
    return total


def window_statistics(windows: Sequence[Window], prefix: str = "") -> dict[str, Any]:
    if not windows:
        return {"window_count": 0, "max_tokens": 0, "min_tokens": 0, "mean_tokens": 0.0}
    counts = [w.token_count for w in windows]
    return {
        "window_count": len(windows),
        "max_tokens": max(counts),
        "min_tokens": min(counts),
        "mean_tokens": sum(counts) / len(counts),
        "overlap_total_tokens": window_overlap_total(windows),
        "prefix": prefix,
    }
