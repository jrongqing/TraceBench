"""Variable-size public-artifact runner for TRACEBench Main teams."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .agents import AgentAdapter, AgentRequest, AgentResponse
from .evaluator import EvaluationResult, evaluate_episode
from .ledger import EventLedger


@dataclass(frozen=True)
class OrganizationEpisodeRun:
    task_id: str
    answer: Any
    evaluation: EvaluationResult
    events: tuple[dict[str, Any], ...]
    model_requests: int


def run_organization_episode(
    episode: Mapping[str, Any], adapters: Mapping[str, AgentAdapter], *,
    memories: Mapping[str, Mapping[str, Any]] | None = None,
    organization: Mapping[str, Any] | None = None,
) -> OrganizationEpisodeRun:
    """Run one 3/5/8-person episode using its explicit organization plan.

    Agents exchange only public structured artifacts.  The hidden expected
    answer is read by the deterministic evaluator after the leader submits.
    """
    organization = organization or episode.get("organization")
    if not isinstance(organization, Mapping):
        raise ValueError("organization episode must contain an organization mapping")
    roles = organization.get("roles")
    if not isinstance(roles, Mapping) or not roles:
        raise ValueError("organization must contain role assignments")
    leader = roles.get("leader")
    if not isinstance(leader, str) or leader not in adapters:
        raise ValueError("organization leader must have an adapter")
    missing = [agent_id for agent_id in set(roles.values()) if not isinstance(agent_id, str) or agent_id not in adapters]
    if missing:
        raise ValueError(f"missing adapters for organization members: {missing}")

    memory_store = memories or {}
    ledger = EventLedger()
    artifacts: dict[str, Any] = {}
    responses: dict[str, AgentResponse] = {}
    for stage_id, role_id, agent_id in _stage_plan(roles):
        response = _run_stage(
            episode, adapters[agent_id], agent_id, role_id, stage_id,
            memory_store.get(agent_id, {}), artifacts, ledger,
        )
        artifacts[stage_id] = response.answer
        responses[stage_id] = response
    final = responses["decide"]
    answer = final.answer.get("value")
    event_count = len(ledger.events)
    evaluation = evaluate_episode({
        "expected_answer": episode["truth"]["expected_answer"], "answer": answer,
        "cost": event_count / 100, "latency": event_count / 100,
    })
    return OrganizationEpisodeRun(str(episode["task_id"]), answer, evaluation, tuple(event.to_dict() for event in ledger.events), event_count)


def write_organization_episode_run(run: OrganizationEpisodeRun, destination: str | Path) -> None:
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trace.jsonl").write_text("".join(json.dumps(event, sort_keys=True) + "\n" for event in run.events), encoding="utf-8")
    (directory / "event_graph.json").write_text(json.dumps({"events": list(run.events)}, indent=2, sort_keys=True), encoding="utf-8")
    (directory / "evaluation.json").write_text(json.dumps(run.evaluation.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    usage = {"model_requests": run.model_requests, "synthetic": False, "per_event": [event["payload"].get("usage", {}) for event in run.events]}
    (directory / "usage.json").write_text(json.dumps(usage, indent=2, sort_keys=True), encoding="utf-8")


def _stage_plan(roles: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    plan: list[tuple[str, str, str]] = []
    for stage, role in (
        ("scout", "scout"), ("plan", "planner"), ("collect", "specialist"),
        ("execute", "executor"), ("execute_2", "executor_2"),
        ("review", "reviewer"), ("review_2", "reviewer_2"),
    ):
        agent_id = roles.get(role)
        if isinstance(agent_id, str):
            plan.append((stage, role, agent_id))
    plan.append(("decide", "leader", str(roles["leader"])))
    return tuple(plan)


def _run_stage(
    episode: Mapping[str, Any], adapter: AgentAdapter, agent_id: str, role_id: str, stage_id: str,
    memory: Mapping[str, Any], artifacts: Mapping[str, Any], ledger: EventLedger,
) -> AgentResponse:
    active_rule = episode["truth"]["rule_change"]["after"] if episode["truth"]["rule_change"]["active"] else episode["truth"]["rule_change"]["before"]
    request = AgentRequest(
        agent_id=agent_id, role_id=role_id, task_id=str(episode["task_id"]), stage_id=stage_id,
        public_goal=str(episode["public_goal"]),
        observation={"task_prompt": episode["prompt"], "active_rule": active_rule, "role": role_id},
        memory=memory, artifacts=artifacts, output_schema={"type": "object", "required": ["value"]},
    )
    response = adapter.run(request)
    if not isinstance(response, AgentResponse):
        raise TypeError("AgentAdapter.run must return an AgentResponse")
    ledger.append(
        "organization_agent_artifact",
        {"stage_id": stage_id, "artifact_type": f"{stage_id}_artifact", "answer": response.answer, "public_summary": response.summary, "usage": response.usage},
        source={"agent_id": agent_id, "role_id": role_id}, dependencies=[event.event_id for event in ledger.events[-2:]],
        provenance={"task_id": episode["task_id"], "stream_id": episode["stream_id"], "task_index": episode["task_index"], "assigned_agent_id": agent_id, "actor_type": "agent", "agent_id": agent_id, "role_id": role_id, "memory_read_ids": list(memory), "environment_snapshot_id": f"{episode['task_id']}:initial"},
        event_id=f"{episode['task_id']}:{stage_id}", timestamp=f"1970-01-01T00:00:{len(ledger.events):02d}+00:00",
    )
    return response


__all__ = ["OrganizationEpisodeRun", "run_organization_episode", "write_organization_episode_run"]
