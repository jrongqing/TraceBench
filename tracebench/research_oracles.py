"""Deterministic mechanism-gate adapters for Research v1 acceptance tests.

These adapters are not Main-experiment agents.  They intentionally enforce
information and capability boundaries so CI can detect when a benchmark edit
disconnects communication, retained knowledge, or role assignment from the
business score.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from .agents import AgentRequest, AgentResponse
from .golden_runner import GoldenOracleAdapter


class ResearchMechanismGateAdapter:
    """Oracle that acts only when the worker actually received required inputs."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.spec = dict(spec)
        self.oracle = GoldenOracleAdapter(str(spec["case_id"]), spec)

    def run(self, request: AgentRequest) -> AgentResponse:
        denial = self._denial_reason(request)
        if denial is None:
            return self.oracle.run(request)
        return AgentResponse(
            answer={"value": {"actions": [], "artifact": ""}},
            summary={
                "outcome": "mechanism gate withheld oracle action",
                "limitations": [denial], "next_action": "continue with observable downstream state",
            },
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
        )

    def _denial_reason(self, request: AgentRequest) -> str | None:
        match = re.match(r"S(\d+)-", request.stage_id)
        stage_index = int(match.group(1)) if match else 0
        if stage_index > 1:
            previous_prefix = f"S{stage_index - 1}-"
            if not any(str(identifier).startswith(previous_prefix) for identifier in request.artifacts):
                return "missing_directed_upstream_artifact"

        if request.observation.get("frozen_test") and stage_index == 3:
            expected = self._expected_args(request).get("runbook_code")
            context = json.dumps(request.memory, ensure_ascii=False, sort_keys=True)
            if isinstance(expected, str) and any(part not in context for part in expected.split("|")):
                return "required_compatibility_runbook_not_retained"

        company_state = request.observation.get("company_state", {})
        demand = company_state.get("role_requirements", {}).get(request.role_id, {}).get("capability_demand", 1.0)
        tier = request.observation.get("employee", {}).get("model_tier")
        if isinstance(demand, (int, float)) and demand >= 1.2 and tier != "strong":
            instruction = str(request.observation.get("private_observation", {}).get("runbook_instruction", ""))
            if "Newly issued confidential runbook code" in instruction:
                return None
            if not self._has_operational_skill(request):
                return "fixed_model_capacity_below_role_demand"
        return None

    def _expected_args(self, request: AgentRequest) -> dict[str, Any]:
        actions = self.spec.get("oracle_actions", {}).get(f"{request.task_id}:{request.stage_id}", [])
        if not actions:
            return {}
        try:
            value = json.loads(str(actions[0].get("args_json", "{}")))
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return dict(value) if isinstance(value, Mapping) else {}

    def _has_operational_skill(self, request: AgentRequest) -> bool:
        target_tool = None
        actions = self.spec.get("oracle_actions", {}).get(f"{request.task_id}:{request.stage_id}", [])
        if actions:
            target_tool = str(actions[0].get("tool", ""))
        for skill in request.memory.get("skills", {}).values():
            if not isinstance(skill, Mapping) or skill.get("status") != "operational":
                continue
            if request.role_id not in skill.get("target_roles", []):
                continue
            if any(
                isinstance(template, Mapping) and str(template.get("tool")) == target_tool
                for template in skill.get("action_templates", [])
            ):
                return True
        return False


__all__ = ["ResearchMechanismGateAdapter"]
