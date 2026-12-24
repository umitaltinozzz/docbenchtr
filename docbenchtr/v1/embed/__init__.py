"""Embedding contracts: E5 512-token windows, prefixes and cache keys (K3)."""
from .local import LocalE5
from .e5 import (
    EmbeddingCache,
    E5Tokenizer,
    QueryTooLongError,
    embed_cache_key,
    e5_passage_windows,
    e5_query_text,
    truncation_audit,
    validate_query_length,
)

__all__ = [
    "LocalE5",
    "EmbeddingCache",
    "E5Tokenizer",
    "QueryTooLongError",
    "embed_cache_key",
    "e5_passage_windows",
    "e5_query_text",
    "truncation_audit",
    "validate_query_length",
]
