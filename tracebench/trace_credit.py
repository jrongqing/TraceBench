"""Public-trajectory credit estimates for TRACE-EVO Research v1.

This online estimator deliberately excludes hidden checks and gold per-role
scores.  Optional intervention records can later calibrate it against offline
delete/replay experiments without making replay a requirement at inference.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any, Mapping


TRACE_CREDIT_VERSION = "trace-credit-public-v1"


def estimate_trace_credit(
    history: list[dict[str, Any]],
    *, intervention_records: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    employee_role: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"local": 0.0, "downstream": 0.0, "knowledge": 0.0, "coalition": 0.0, "count": 0.0}
    )
    knowledge_credit: dict[str, list[float]] = defaultdict(list)
    coalition_credit: dict[str, list[float]] = defaultdict(list)

    for episode in history:
        stages = [stage for stage in episode.get("stages", []) if isinstance(stage, Mapping)]
        task_value = {"pass": 1.0, "partial": 0.45, "fail": 0.0}.get(
            str(episode.get("task_score_band", "fail")), 0.0,
        )
        stage_by_id = {str(stage.get("stage_id", "")): stage for stage in stages}
        for index, stage in enumerate(stages):
            if stage.get("observation_status") == "blocked_by_upstream":
                continue
            agent = str(stage.get("agent_id", ""))
            role = str(stage.get("role", ""))
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            local = sum(bool(item.get("ok")) for item in actions) / len(actions) if actions else 0.0
            later = stages[index + 1:]
            downstream = (
                sum(bool(item.get("stage_execution_valid")) for item in later) / len(later)
                if later else task_value
            )
            knowledge_ids = _knowledge_ids(stage)
            knowledge = task_value if knowledge_ids else 0.0
            visible = [str(item) for item in stage.get("visible_artifact_ids", [])]
            coalition = task_value if visible else 0.0
            bucket = employee_role[(agent, role)]
            bucket["local"] += local
            bucket["downstream"] += downstream
            bucket["knowledge"] += knowledge
            bucket["coalition"] += coalition
            bucket["count"] += 1.0
            for identifier in knowledge_ids:
                knowledge_credit[identifier].append(task_value)
            for source_stage_id in visible:
                source = stage_by_id.get(source_stage_id, {})
                edge = f"{source.get('role', 'unknown')}->{role}"
                coalition_credit[edge].append(task_value)

    interventions = list(intervention_records or [])
    calibration: dict[tuple[str, str], list[float]] = defaultdict(list)
    for item in interventions:
        agent, role = str(item.get("agent_id", "")), str(item.get("role", ""))
        delta = item.get("outcome_delta")
        if agent and role and isinstance(delta, (int, float)) and not isinstance(delta, bool):
            calibration[(agent, role)].append(float(delta))

    profiles: dict[str, dict[str, Any]] = defaultdict(dict)
    for (agent, role), totals in employee_role.items():
        count = max(1.0, totals["count"])
        components = {key: totals[key] / count for key in ("local", "downstream", "knowledge", "coalition")}
        online = (
            0.40 * components["local"]
            + 0.30 * components["downstream"]
            + 0.20 * components["knowledge"]
            + 0.10 * components["coalition"]
        )
        deltas = calibration.get((agent, role), [])
        calibrated = sum(deltas) / len(deltas) if deltas else None
        score = 0.8 * online + 0.2 * _bounded_delta(calibrated) if calibrated is not None else online
        profiles[agent][role] = {
            "score": score, "components": components, "observations": int(count),
            "confidence": min(1.0, count / 6.0),
            "intervention_calibration": calibrated,
        }
    return {
        "version": TRACE_CREDIT_VERSION,
        "agent_role": deepcopy(dict(profiles)),
        "knowledge": {
            identifier: {"mean_outcome": sum(values) / len(values), "uses": len(values)}
            for identifier, values in knowledge_credit.items()
        },
        "coalitions": {
            edge: {"mean_outcome": sum(values) / len(values), "uses": len(values)}
            for edge, values in coalition_credit.items()
        },
        "intervention_records": len(interventions),
    }


def _knowledge_ids(stage: Mapping[str, Any]) -> list[str]:
    context = stage.get("knowledge_context", {})
    if not isinstance(context, Mapping):
        return []
    return [
        str(identifier)
        for key in ("memory_ids", "skill_ids")
        for identifier in context.get(key, [])
    ]


def _bounded_delta(value: float | None) -> float:
    if value is None:
        return 0.0
    return max(0.0, min(1.0, 0.5 + value / 2.0))


__all__ = ["TRACE_CREDIT_VERSION", "estimate_trace_credit"]
