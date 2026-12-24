"""Chunking, page mapping and fusion contracts (K2, K3)."""
from .windows import (
    SimpleTokenizer,
    Window,
    WindowError,
    assert_no_truncation,
    split_windows,
    window_statistics,
)
from .structure import (
    ChunkSet,
    ChunkUnit,
    build_common_units,
    detect_headings,
    heading_density,
    leaf_scores_to_page_scores,
    resolve_node_source_pages,
)
from .fusion import fused_ranking, rrf_fuse, tie_rate
from .variants import CHUNKING_VARIANTS, build_chunks_for_variant

__all__ = [
    "CHUNKING_VARIANTS",
    "build_chunks_for_variant",
    "SimpleTokenizer",
    "Window",
    "WindowError",
    "assert_no_truncation",
    "split_windows",
    "window_statistics",
    "ChunkSet",
    "ChunkUnit",
    "build_common_units",
    "detect_headings",
    "heading_density",
    "leaf_scores_to_page_scores",
    "resolve_node_source_pages",
    "fused_ranking",
    "rrf_fuse",
    "tie_rate",
]
