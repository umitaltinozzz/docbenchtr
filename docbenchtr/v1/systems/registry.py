"""21-system and 7-axis worklist contract (PROTOKOL §3, S16)."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..protocol import (
    AXES,
    BASE_CONFIGURATION,
    K2_SYSTEM_ID,
    STABILITY_EXTRA_REPEATS,
    STABILITY_SUBSET_TOTAL,
    SYSTEM_SPECS,
    SYSTEM_STATUSES,
    SYSTEMS_BY_ID,
    TEST_QUESTIONS,
)


def validate_system_status(status: str) -> str:
    # "not_run" is the planning state before execution; the four final states
    # (completed/not_available/not_funded/failed) have distinct meanings.
    allowed = ("not_run",) + SYSTEM_STATUSES
    if status not in allowed:
        raise ValueError(
            f"Unknown system status {status!r}; allowed: {allowed}"
        )
    return status


def resolve_system_spec(spec_or_id: Any) -> Any:
    """Return the SystemSpec for an id or spec, raising a clear error otherwise."""
    if isinstance(spec_or_id, str):
        spec = SYSTEMS_BY_ID.get(spec_or_id)
        if spec is None:
            raise KeyError(f"unknown_system_id:{spec_or_id}")
        return spec
    if hasattr(spec_or_id, "implementation") and hasattr(spec_or_id, "id"):
        return spec_or_id
    raise TypeError("spec_or_id must be a system id or SystemSpec")


def resolve_system_class(spec_or_id: Any) -> type:
    """Import and return the implementation class declared in the registry."""
    spec = resolve_system_spec(spec_or_id)
    target = str(spec.implementation)
    if ":" not in target:
        raise ValueError(f"invalid implementation path for system {spec.id}: {target!r}")
    module_name, class_name = target.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ImportError(f"implementation class not found: {target}")
    if not isinstance(cls, type):
        raise TypeError(f"implementation is not a class: {target}")
    return cls


@dataclass
class AxisConfiguration:
    axis: str
    variant: str
    is_base: bool
    config: dict[str, str] = field(default_factory=dict)

    @property
    def config_id(self) -> str:
        return f"axis={self.axis}|variant={self.variant}"


@dataclass
class SystemMatrix:
    systems: list[dict[str, Any]]
    axes: dict[str, list[str]]
    base_configuration: dict[str, str]
    single_variable_axis_rows: list[AxisConfiguration]

    def validate(self) -> list[str]:
        errors = []
        if len(self.systems) != 21:
            errors.append(f"expected 21 systems, found {len(self.systems)}")
        allowed_statuses = ("not_run",) + SYSTEM_STATUSES
        for system in self.systems:
            if system["status"] not in allowed_statuses:
                errors.append(f"invalid status for system {system['id']}: {system['status']}")
        if len(self.axes) != 7:
            errors.append(f"expected 7 axes, found {len(self.axes)}")
        for row in self.single_variable_axis_rows:
            changes = [
                axis for axis in AXES
                if row.config[axis] != BASE_CONFIGURATION[axis]
            ]
            if row.is_base and changes:
                errors.append("base row differs from BASE_CONFIGURATION")
            if not row.is_base and len(changes) != 1:
                errors.append(
                    f"axis row {row.config_id} changes {len(changes)} variables; expected one"
                )
        return errors


def system_registry_report(
    statuses: Mapping[str, str] | None = None,
) -> SystemMatrix:
    statuses = statuses or {}
    systems = []
    for spec in SYSTEM_SPECS:
        status = validate_system_status(statuses.get(spec.id, spec.status))
        try:
            resolved = True
            resolve_error = None
            resolve_system_class(spec)
        except Exception as error:  # registry must report, not crash
            resolved = False
            resolve_error = f"{type(error).__name__}: {error}"
        systems.append({
            "id": spec.id,
            "name": spec.name,
            "family": spec.family,
            "group": spec.group,
            "online_llm": spec.online_llm,
            "status": status,
            "implementation": spec.implementation,
            "implementation_resolvable": resolved,
            "implementation_error": resolve_error,
            "version": spec.version,
            "mode": spec.mode,
            "deviation": spec.deviation,
            "notes": spec.notes,
            "separate_reference": spec.id == K2_SYSTEM_ID,
        })
    rows: list[AxisConfiguration] = []
    base_row = AxisConfiguration(
        axis="base", variant="base", is_base=True, config=dict(BASE_CONFIGURATION)
    )
    rows.append(base_row)
    for axis, variants in AXES.items():
        for variant in variants:
            config = dict(BASE_CONFIGURATION)
            config[axis] = variant
            rows.append(
                AxisConfiguration(
                    axis=axis,
                    variant=variant,
                    is_base=config[axis] == BASE_CONFIGURATION[axis],
                    config=config,
                )
            )
    return SystemMatrix(
        systems=systems,
        axes={axis: list(variants) for axis, variants in AXES.items()},
        base_configuration=dict(BASE_CONFIGURATION),
        single_variable_axis_rows=rows,
    )


def build_worklist(
    *,
    test_questions: int = TEST_QUESTIONS,
    online_system_ids: Sequence[str] | None = None,
    extra_repeats: int = STABILITY_EXTRA_REPEATS,
    stability_questions: int = STABILITY_SUBSET_TOTAL,
) -> dict[str, Any]:
    """Enumerate deduplicated retrieval jobs and answer jobs (PROTOKOL §3).

    The two extra stability repeats apply only to online-LLM retrieval systems
    and the K2 reference, on the pre-selected 100-question subset.
    """
    if online_system_ids is None:
        online_system_ids = [
            spec.id for spec in SYSTEM_SPECS if spec.online_llm
        ]
        if K2_SYSTEM_ID not in online_system_ids:
            online_system_ids.append(K2_SYSTEM_ID)
    main = []
    for system in system_registry_report().systems:
        for index in range(test_questions):
            main.append((system["id"], f"test_{index:03d}", "main"))
    extra = []
    for system_id in online_system_ids:
        for repeat in range(1, extra_repeats + 1):
            for index in range(stability_questions):
                extra.append((system_id, f"stability_{index:02d}", f"repeat_{repeat:02d}"))
    dedup = set(main) | set(extra)
    retrieval_jobs = {
        "main_count": len(main),
        "extra_stability_count": len(extra),
        "total_retrieval_runs": len(dedup),
        "online_system_count_for_repeats": len(online_system_ids),
        "k2_included_in_repeats": K2_SYSTEM_ID in online_system_ids,
    }
    # Standard answer inputs: 21 systems + K2 reference + no-evidence control + oracle control.
    answer_inputs = (len(SYSTEM_SPECS) + 2) * test_questions
    return {
        "systems": len(SYSTEM_SPECS),
        "axes": len(AXES),
        "test_questions_per_system": test_questions,
        "retrieval": retrieval_jobs,
        "standard_answer_inputs": answer_inputs,
        "planned_main_pairs": len(SYSTEM_SPECS) * test_questions,
        "planned_stability_pairs": len(online_system_ids) * extra_repeats * stability_questions,
        "note": "Counts are planned work units, not measured model calls.",
    }
