"""Fixed-budget model allocations for five-agent Main experiments."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


MODEL_ALLOCATIONS: dict[str, tuple[int, ...]] = {
    "M00": (),
    "M01": (0, 1),
    "M02": (0, 2),
    "M03": (0, 3),
    "M04": (0, 4),
    "M05": (1, 2),
    "M06": (1, 3),
    "M07": (1, 4),
    "M08": (2, 3),
    "M09": (2, 4),
    "M10": (3, 4),
    "M11": (0, 1, 2, 3, 4),
}


def apply_model_allocation(spec: Mapping[str, Any], allocation: str) -> dict[str, Any]:
    """Return a copied case with employee tiers set by one predefined allocation."""
    if allocation not in MODEL_ALLOCATIONS:
        raise ValueError(f"unknown model allocation: {allocation}")
    updated = deepcopy(dict(spec))
    employees = updated["initialization"]["employees"]
    agent_ids = sorted(employees)
    if len(agent_ids) != 5:
        raise ValueError("Main model allocations require exactly five agents")
    strong_positions = set(MODEL_ALLOCATIONS[allocation])
    for index, agent_id in enumerate(agent_ids):
        employees[agent_id]["model_tier"] = "strong" if index in strong_positions else "light"
    updated["initialization"]["model_allocation"] = allocation
    updated["initialization"]["strong_agent_ids"] = [
        agent_id for index, agent_id in enumerate(agent_ids) if index in strong_positions
    ]
    updated["scenario_id"] = f"{updated['scenario_id']}__models_{allocation}"
    return updated


__all__ = ["MODEL_ALLOCATIONS", "apply_model_allocation"]
