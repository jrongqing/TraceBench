"""Runner helpers and deterministic oracle for the 24-case suite."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Mapping

from .agents import AgentRequest, AgentResponse
from .declarative_simulator import DeclarativeCaseSimulator
from .golden_runner import GoldenCaseRunner, GoldenOracleAdapter, GoldenRunResult
from .scenario_suite import ANCHOR_CASE_IDS, build_suite_case


class DeclarativeOracleAdapter:
    """Execute the hidden valid action path used only for environment tests."""

    def __init__(self, spec: Mapping[str, object]) -> None:
        self.spec = deepcopy(dict(spec))

    def run(self, request: AgentRequest) -> AgentResponse:
        if request.stage_id == "team_meeting_share":
            covered = request.observation.get("covered_growth_tasks", [])
            return AgentResponse(
                answer={"value": {
                    "covered_tasks": [str(item) for item in covered],
                    "completed_work": [f"completed assigned work as {request.role_id}"],
                    "learned_experience": ["reuse completed-task evidence"],
                    "new_skill_or_memory": [], "failures_and_uncertainty": [],
                    "dependencies_and_handoffs": [],
                    "next_recommendations": ["continue role-scoped verification"],
                }},
                summary={"outcome": "meeting note shared", "evidence": [request.task_id]},
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
            )
        if request.stage_id.startswith("review_"):
            actions = deepcopy(self.spec["review_oracle"].get(request.stage_id, []))
        else:
            key = f"{request.task_id}:{request.stage_id}"
            actions = deepcopy(self.spec["oracle_actions"].get(key, []))
        return AgentResponse(
            answer={"value": {"actions": actions, "artifact": f"oracle artifact for {request.task_id}/{request.stage_id}"}},
            summary={"outcome": "suite oracle actions submitted", "evidence": [request.task_id, request.stage_id]},
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
        )


def run_suite_oracle(case_id: str, output_root: str | Path) -> GoldenRunResult:
    spec = build_suite_case(case_id)
    if case_id in ANCHOR_CASE_IDS:
        adapter = GoldenOracleAdapter(case_id, spec)
        simulator_factory = None
    else:
        adapter = DeclarativeOracleAdapter(spec)
        simulator_factory = DeclarativeCaseSimulator
    adapters = {employee_id: adapter for employee_id in spec["initialization"]["employees"]}
    kwargs = {
        "model_assignments": {employee_id: "oracle" for employee_id in adapters},
    }
    if simulator_factory is not None:
        kwargs["simulator_factory"] = simulator_factory
    return GoldenCaseRunner(spec, adapters, output_root, **kwargs).run()


def run_suite_method_oracle(
    case_id: str, method: str, output_root: str | Path, *, role_seed: int | None = None,
) -> GoldenRunResult:
    """Run one registered method with the deterministic task-action oracle."""
    from .method_controllers import build_method_controller

    spec = build_suite_case(case_id, role_seed=role_seed)
    controller = build_method_controller(method)
    controller.configure_spec(spec)
    if case_id in ANCHOR_CASE_IDS:
        adapter = GoldenOracleAdapter(case_id, spec)
        simulator_factory = None
    else:
        adapter = DeclarativeOracleAdapter(spec)
        simulator_factory = DeclarativeCaseSimulator
    adapters = {employee_id: adapter for employee_id in spec["initialization"]["employees"]}
    kwargs = {
        "model_assignments": {employee_id: "oracle" for employee_id in adapters},
        "method_controller": controller,
        "organization_updates_enabled": controller.organization_changes,
    }
    if simulator_factory is not None:
        kwargs["simulator_factory"] = simulator_factory
    return GoldenCaseRunner(spec, adapters, output_root, **kwargs).run()


def suite_simulator_factory(case_id: str):
    return None if case_id in ANCHOR_CASE_IDS else DeclarativeCaseSimulator


__all__ = ["DeclarativeOracleAdapter", "run_suite_oracle", "run_suite_method_oracle", "suite_simulator_factory"]
