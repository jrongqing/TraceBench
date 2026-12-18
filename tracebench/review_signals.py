"""Structured process and peer signals for profile-guided evolution.

These signals may influence organization control, but never replace executable
environment outcomes in the benchmark scorecard.
"""

from __future__ import annotations

from copy import deepcopy
from statistics import mean
from typing import Any, Mapping

from .agents import AgentAdapter, AgentRequest


JUDGE_DIMENSIONS = (
    "decision_quality", "evidence_use", "risk_awareness", "collaboration_quality",
    "knowledge_governance", "organization_quality", "artifact_quality", "outcome_consistency",
)


class CodingReviewSignalProvider:
    """Collect bounded public Judge and cross-peer observations at checkpoints."""

    def __init__(self, adapters: Mapping[str, AgentAdapter], judge_adapter: AgentAdapter) -> None:
        self.adapters = dict(adapters)
        self.judge_adapter = judge_adapter

    def collect(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> dict[str, Any]:
        compact = _compact_history(history[-6:])
        roles = deepcopy(state.get("organization", {}).get("roles", {}))
        peer_records: list[dict[str, Any]] = []
        usages: list[dict[str, Any]] = []
        for evaluator in sorted(employees):
            request = AgentRequest(
                agent_id=evaluator, role_id="peer_evaluator",
                task_id=f"review-{review_window}", stage_id=f"cpe_{review_window}_{evaluator}",
                public_goal=(
                    "Evaluate every other employee from completed public evidence only. "
                    "Do not self-evaluate. Scores are 0-10. Cite one completed episode_id per rating."
                ),
                observation={
                    "review_window": review_window, "evaluator": evaluator,
                    "organization_roles": roles, "recent_completed_work": compact,
                }, memory={}, artifacts={}, output_schema=_peer_schema(),
            )
            try:
                response = self.adapters[evaluator].run(request)
                usages.append(deepcopy(dict(response.usage)))
                value = response.answer.get("value", {})
                ratings = value.get("ratings", []) if isinstance(value, Mapping) else []
                for rating in ratings if isinstance(ratings, list) else []:
                    if not isinstance(rating, Mapping) or rating.get("target_agent") == evaluator:
                        continue
                    target = str(rating.get("target_agent", ""))
                    if target not in employees:
                        continue
                    peer_records.append({
                        "evaluator": evaluator, "target_agent": target,
                        "collaboration": _score(rating.get("collaboration")),
                        "reliability": _score(rating.get("reliability")),
                        "evidence_id": str(rating.get("evidence_id", "")),
                    })
            except Exception as exc:
                peer_records.append({"evaluator": evaluator, "status": "unavailable", "error": type(exc).__name__})

        judge_request = AgentRequest(
            agent_id="coding-judge", role_id="process_judge",
            task_id=f"review-{review_window}", stage_id=f"judge_{review_window}",
            public_goal=(
                "Score the completed work process, not prose style. Use only public task outcomes, role scores, "
                "tool-result status and evidence identifiers. Return 0-10 scores and role-level process assessments."
            ),
            observation={
                "review_window": review_window, "organization_roles": roles,
                "recent_completed_work": compact, "peer_ratings": peer_records,
            }, memory={}, artifacts={}, output_schema=_judge_schema(),
        )
        judge_value: Mapping[str, Any] = {}
        judge_status = "unavailable"
        try:
            response = self.judge_adapter.run(judge_request)
            usages.append(deepcopy(dict(response.usage)))
            value = response.answer.get("value", {})
            if isinstance(value, Mapping):
                judge_value = value
                judge_status = "observed"
        except Exception as exc:
            judge_value = {"error": type(exc).__name__}

        cpe_metrics = _cpe_metrics(peer_records)
        judge_metrics = {
            dimension: _score(judge_value.get(dimension))
            for dimension in JUDGE_DIMENSIONS if _numeric(judge_value.get(dimension)) is not None
        }
        return {
            "provider": "review-api", "review_window": review_window,
            "cpe_evaluation": {
                "status": "observed" if cpe_metrics else "unavailable",
                "metrics": cpe_metrics, "ratings": peer_records,
            },
            "checkpoint_judge": {
                "status": judge_status, "metrics": judge_metrics,
                "role_assessments": deepcopy(judge_value.get("role_assessments", []))
                if isinstance(judge_value.get("role_assessments"), list) else [],
            },
            "profile_signals": _profile_signals(peer_records, judge_value, roles),
            "usages": usages,
        }


def _compact_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for item in history:
        stages = []
        for stage in item.get("stages", []):
            results = stage.get("tool_results", [])
            stages.append({
                "role": stage.get("role"), "agent_id": stage.get("agent_id"),
                "tool_successes": sum(bool(result.get("success")) for result in results if isinstance(result, Mapping)),
                "tool_failures": sum(not bool(result.get("success")) for result in results if isinstance(result, Mapping)),
                "evidence": list(stage.get("summary", {}).get("evidence", []))[:3]
                if isinstance(stage.get("summary"), Mapping) else [],
            })
        output.append({
            "episode_id": item.get("episode_id"), "score": item.get("score"),
            "success": item.get("success"), "per_role": item.get("per_role", {}), "stages": stages,
        })
    return output


def _cpe_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    valid = [item for item in records if "target_agent" in item]
    if not valid:
        return {}
    collaboration = mean(item["collaboration"] for item in valid)
    reliability = mean(item["reliability"] for item in valid)
    return {
        "proposal_quality": reliability,
        "evidence_coverage": 10.0 * mean(bool(item.get("evidence_id")) for item in valid),
        "calibration": reliability,
        "objection_value": collaboration,
        "review_calibration": reliability,
        "novel_information": collaboration,
        "groupthink_rate": max(0.0, 10.0 - collaboration),
    }


def _profile_signals(
    peer_records: list[dict[str, Any]], judge: Mapping[str, Any], roles: Mapping[str, str],
) -> dict[str, Any]:
    by_agent: dict[str, list[float]] = {}
    for item in peer_records:
        target = item.get("target_agent")
        if target:
            by_agent.setdefault(str(target), []).append((item["collaboration"] + item["reliability"]) / 2.0)
    role_to_agent = {str(role): str(agent) for role, agent in roles.items()}
    judge_by_agent: dict[str, list[float]] = {}
    assessments = judge.get("role_assessments", [])
    for item in assessments if isinstance(assessments, list) else []:
        if not isinstance(item, Mapping):
            continue
        agent = role_to_agent.get(str(item.get("role", "")))
        if agent:
            judge_by_agent.setdefault(agent, []).append(_score(item.get("process_quality")))
    return {
        agent: {
            "peer_mean": mean(by_agent.get(agent, [])) if by_agent.get(agent) else None,
            "judge_mean": mean(judge_by_agent.get(agent, [])) if judge_by_agent.get(agent) else None,
            "peer_observations": len(by_agent.get(agent, [])),
            "judge_observations": len(judge_by_agent.get(agent, [])),
        }
        for agent in sorted(set(by_agent) | set(judge_by_agent))
    }


def _peer_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {"value": {"type": "object", "properties": {
        "ratings": {"type": "array", "items": {"type": "object", "properties": {
            "target_agent": {"type": "string"}, "collaboration": {"type": "number"},
            "reliability": {"type": "number"}, "evidence_id": {"type": "string"},
        }, "required": ["target_agent", "collaboration", "reliability", "evidence_id"], "additionalProperties": False}},
    }, "required": ["ratings"], "additionalProperties": False}}, "required": ["value"], "additionalProperties": False}


def _judge_schema() -> dict[str, Any]:
    properties: dict[str, Any] = {dimension: {"type": "number"} for dimension in JUDGE_DIMENSIONS}
    properties["role_assessments"] = {"type": "array", "items": {"type": "object", "properties": {
        "role": {"type": "string"}, "process_quality": {"type": "number"}, "evidence_id": {"type": "string"},
    }, "required": ["role", "process_quality", "evidence_id"], "additionalProperties": False}}
    return {"type": "object", "properties": {"value": {"type": "object", "properties": properties,
        "required": [*JUDGE_DIMENSIONS, "role_assessments"], "additionalProperties": False}},
        "required": ["value"], "additionalProperties": False}


def _numeric(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _score(value: Any) -> float:
    numeric = _numeric(value)
    return max(0.0, min(10.0, numeric if numeric is not None else 0.0))


__all__ = ["CodingReviewSignalProvider", "JUDGE_DIMENSIONS"]
