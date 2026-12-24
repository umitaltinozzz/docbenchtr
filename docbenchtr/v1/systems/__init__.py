"""System interface contracts, agent controller and 21-system registry."""
from .base import (
    InvalidRankingError,
    RetrievalRequest,
    SystemResult,
    make_request_from_question,
    normalize_ranking,
    validate_system_result,
)
from .registry import (
    AxisConfiguration,
    SystemMatrix,
    build_worklist,
    resolve_system_class,
    resolve_system_spec,
    system_registry_report,
    validate_system_status,
)

__all__ = [
    "InvalidRankingError",
    "RetrievalRequest",
    "SystemResult",
    "make_request_from_question",
    "normalize_ranking",
    "validate_system_result",
    "AxisConfiguration",
    "SystemMatrix",
    "build_worklist",
    "resolve_system_class",
    "resolve_system_spec",
    "system_registry_report",
    "validate_system_status",
]
