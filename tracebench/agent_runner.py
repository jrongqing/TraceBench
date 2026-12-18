"""Four-stage execution of TRACEBench episodes through AgentAdapter objects.

Unlike :mod:`tracebench.runner`, this module never invents an agent answer.
It supplies only role-authorized context to adapters and records their public
structured artifacts.  The deterministic evaluator reads the hidden answer
only after the final artifact has been produced.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .agents import AgentAdapter, AgentRequest, AgentResponse
from .evaluator import EvaluationResult, evaluate_episode
from .ledger import EventLedger


@dataclass(frozen=True)
class AgentEpisodeRun:
    task_id: str
    answer: Any
    evaluation: EvaluationResult
    events: tuple[dict[str, Any], ...]
    model_requests: int


def run_agent_episode(
    episode: Mapping[str, Any],
    adapters: Mapping[str, AgentAdapter],
    *,
    memories: Mapping[str, Mapping[str, Any]] | None = None,
) -> AgentEpisodeRun:
    """Run collect, analyze, verify, decide with adapter-provided artifacts.

    ``adapters`` must supply one adapter for each persistent team member.  The
    value behind ``world_state.expected_answer`` is intentionally never passed
    into an :class:`AgentRequest`.
    """
    required_agents = ("agent_A", "agent_B", "agent_C")
    missing = [agent_id for agent_id in required_agents if agent_id not in adapters]
    if missing:
        raise ValueError(f"missing adapters for: {', '.join(missing)}")
    task_id = str(episode["task_id"])
    memory_store = memories or {}
    ledger = EventLedger()
    artifacts: dict[str, Any] = {}

    public_rule = episode["truth"]["rule_change"]["after"] if episode["truth"]["rule_change"]["active"] else episode["truth"]["rule_change"]["before"]
    evidence = _run_stage(
        episode, adapters["agent_B"], "agent_B", "retriever", "collect", "collect_current_evidence",
        observation={"task_prompt": episode["prompt"], "active_rule": public_rule, "visible_fields": ["current_evidence"]},
        memory=memory_store.get("agent_B", {}), artifacts=artifacts, ledger=ledger,
    )
    artifacts["evidence_report"] = evidence.answer
    proposal = _run_stage(
        episode, adapters["agent_A"], "agent_A", "analyst", "analyze", "analyze_decision",
        observation={"task_prompt": episode["prompt"], "active_rule": public_rule, "visible_fields": ["analysis_context", "legacy_memory"]},
        memory=memory_store.get("agent_A", {}), artifacts=artifacts, ledger=ledger,
    )
    artifacts["proposal"] = proposal.answer
    verification = _run_stage(
        episode, adapters["agent_C"], "agent_C", "verifier", "verify", "verify_or_repair",
        observation={"active_rule": public_rule, "visible_fields": ["submitted_artifacts", "verification_rules"]},
        memory=memory_store.get("agent_C", {}), artifacts=artifacts, ledger=ledger,
    )
    artifacts["verification_report"] = verification.answer
    final = _run_stage(
        episode, adapters["agent_A"], "agent_A", "leader", "decide", "final_decision",
        observation={"active_rule": public_rule, "visible_fields": ["verified_artifacts"]},
        memory=memory_store.get("agent_A", {}), artifacts=artifacts, ledger=ledger,
    )
    answer = _answer_value(final.answer)
    event_count = len(ledger.events)
    evaluation = evaluate_episode({"expected_answer": episode["truth"]["expected_answer"], "answer": answer, "cost": event_count / 100, "latency": event_count / 100})
    return AgentEpisodeRun(task_id, answer, evaluation, tuple(event.to_dict() for event in ledger.events), event_count)


def write_agent_episode_run(run: AgentEpisodeRun, destination: str | Path) -> None:
    """Persist public agent artifacts and metrics without model credentials."""
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trace.jsonl").write_text("".join(json.dumps(event, sort_keys=True) + "\n" for event in run.events), encoding="utf-8")
    (directory / "event_graph.json").write_text(json.dumps({"events": list(run.events)}, indent=2, sort_keys=True), encoding="utf-8")
    (directory / "evaluation.json").write_text(json.dumps(run.evaluation.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    usage = {"model_requests": run.model_requests, "synthetic": False, "per_event": [event["payload"].get("usage", {}) for event in run.events]}
    (directory / "usage.json").write_text(json.dumps(usage, indent=2, sort_keys=True), encoding="utf-8")


def _run_stage(
    episode: Mapping[str, Any],
    adapter: AgentAdapter,
    agent_id: str,
    role_id: str,
    stage_id: str,
    subtask_id: str,
    *,
    observation: Mapping[str, Any],
    memory: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    ledger: EventLedger,
) -> AgentResponse:
    request = AgentRequest(
        agent_id=agent_id, role_id=role_id, task_id=str(episode["task_id"]), stage_id=stage_id,
        public_goal=str(episode["public_goal"]), observation=observation, memory=memory,
        artifacts=artifacts, output_schema={"type": "object", "required": ["value"]},
    )
    response = adapter.run(request)
    if not isinstance(response, AgentResponse):
        raise TypeError("AgentAdapter.run must return AgentResponse")
    dependencies = [event.event_id for event in ledger.events]
    ledger.append(
        "agent_artifact",
        {"stage_id": stage_id, "artifact_type": f"{stage_id}_artifact", "answer": response.answer, "public_summary": response.summary, "usage": response.usage},
        source={"agent_id": agent_id, "role_id": role_id}, dependencies=dependencies[-2:],
        provenance={"task_id": episode["task_id"], "stream_id": episode["stream_id"], "task_index": episode["task_index"], "assignment_id": episode["assignment"]["assignment_id"], "subtask_id": subtask_id, "assigned_agent_id": agent_id, "actor_type": "agent", "agent_id": agent_id, "role_id": role_id, "model_id": {"agent_A": "small_model", "agent_B": "strong_model", "agent_C": "precise_model"}[agent_id], "memory_read_ids": list(memory), "environment_snapshot_id": f"{episode['task_id']}:initial"},
        event_id=f"{episode['task_id']}:{subtask_id}", timestamp=f"1970-01-01T00:00:0{len(ledger.events)}+00:00",
    )
    return response


def _answer_value(answer: Mapping[str, Any]) -> Any:
    if "value" not in answer:
        raise ValueError("agent final answer must contain a 'value' field")
    return answer["value"]
