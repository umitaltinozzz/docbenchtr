"""Vector store contracts and exact NumPy baseline (Ö22-Ö23)."""
from .numpy_store import (
    NumpyExactStore,
    ann_quality_report,
    ann_recall_at_k,
    cosine_search,
)
from .descriptors import STORE_BACKENDS, store_descriptor

__all__ = [
    "NumpyExactStore",
    "ann_quality_report",
    "ann_recall_at_k",
    "cosine_search",
    "STORE_BACKENDS",
    "store_descriptor",
]
