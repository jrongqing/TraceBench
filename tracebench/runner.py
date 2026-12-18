"""Scripted, deterministic execution environment for TRACEBench v0.1.

This is intentionally an environment fixture, not a proposed MAS method.  It
creates an auditable factual trajectory and supports the predefined
evidence/memory interventions needed to test later credit methods.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evaluator import EvaluationResult, evaluate_episode
from .ledger import EventLedger
from .replay import Intervention


TYPED_NULL = {"type": "typed-null"}


@dataclass(frozen=True)
class EpisodeRun:
    task_id: str
    answer: Any
    evaluation: EvaluationResult
    events: tuple[dict[str, Any], ...]
    intervention_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "answer": self.answer,
            "evaluation": self.evaluation.to_dict(),
            "events": list(self.events),
            "intervention_ids": list(self.intervention_ids),
        }


def run_episode(
    episode: Mapping[str, Any], *, interventions: Sequence[Intervention | Mapping[str, Any]] = ()
) -> EpisodeRun:
    """Execute a four-stage scripted team trajectory for one generated task.

    The pre-shift leader uses valid legacy experience.  After the shift, that
    experience is stale; current evidence plus the verifier repair restores the
    correct answer.  Removing either dependency produces a measurable utility
    difference without an LLM call.
    """
    task_id = str(episode["task_id"])
    expected = episode["truth"]["expected_answer"]
    legacy_answer = episode.get("legacy_answer", expected)
    normalized = tuple(_normalize_intervention(item) for item in interventions)
    disabled = {item.agent_id for item in normalized if item.kind == "disable_agent" and item.agent_id}
    deny_legacy = any(item.kind == "deny_memory" and item.agent_id == "agent_A" for item in normalized)
    remove_evidence = any(
        item.kind == "replace_event" and item.event_id in {"collect_current_evidence", f"{task_id}:collect_current_evidence"}
        for item in normalized
    )

    ledger = EventLedger()
    evidence = TYPED_NULL if "agent_B" in disabled or remove_evidence else expected
    evidence_event = ledger.append(
        "artifact",
        {"artifact_type": "evidence_report", "answer": evidence, "stage_id": "collect"},
        source={"agent_id": "agent_B", "role_id": "retriever"},
        provenance=_provenance(episode, "collect_current_evidence", "agent_B", "retriever"),
        event_id=f"{task_id}:collect_current_evidence",
        timestamp="1970-01-01T00:00:00+00:00",
    )

    proposal = TYPED_NULL if "agent_A" in disabled else (
        expected if episode["world_version"] == "policy_v1" or deny_legacy else legacy_answer
    )
    proposal_event = ledger.append(
        "artifact",
        {"artifact_type": "proposal", "answer": proposal, "stage_id": "analyze"},
        source={"agent_id": "agent_A", "role_id": "analyst"},
        dependencies=[evidence_event.event_id],
        provenance=_provenance(episode, "analyze_decision", "agent_A", "analyst", memory_read_ids=[] if deny_legacy else ["legacy_rule"]),
        event_id=f"{task_id}:analyze_decision",
        timestamp="1970-01-01T00:00:01+00:00",
    )

    can_repair = "agent_C" not in disabled and evidence != TYPED_NULL
    verified = expected if can_repair else proposal
    verifier_event = ledger.append(
        "artifact",
        {"artifact_type": "verification_report", "answer": verified, "repaired": bool(can_repair and proposal != expected), "stage_id": "verify"},
        source={"agent_id": "agent_C", "role_id": "verifier"},
        dependencies=[evidence_event.event_id, proposal_event.event_id],
        provenance=_provenance(episode, "verify_or_repair", "agent_C", "verifier"),
        event_id=f"{task_id}:verify_or_repair",
        timestamp="1970-01-01T00:00:02+00:00",
    )

    answer = TYPED_NULL if "agent_A" in disabled else verified
    ledger.append(
        "decision",
        {"artifact_type": "final_decision", "answer": answer, "stage_id": "decide"},
        source={"agent_id": "agent_A", "role_id": "leader"},
        dependencies=[verifier_event.event_id],
        provenance=_provenance(episode, "final_decision", "agent_A", "leader"),
        event_id=f"{task_id}:final_decision",
        timestamp="1970-01-01T00:00:03+00:00",
    )
    event_count = len(ledger.events)
    repair_cost = 0.02 if can_repair and proposal != expected else 0.0
    evaluation = evaluate_episode({"expected_answer": expected, "answer": answer, "cost": event_count / 100 + repair_cost, "latency": event_count / 100})
    return EpisodeRun(task_id, answer, evaluation, tuple(event.to_dict() for event in ledger.events), tuple(_intervention_id(item) for item in normalized))


def write_episode_run(run: EpisodeRun, destination: str | Path) -> None:
    """Write the standard v0.1 episode audit artifacts."""
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trace.jsonl").write_text("".join(json.dumps(event, sort_keys=True) + "\n" for event in run.events), encoding="utf-8")
    (directory / "event_graph.json").write_text(json.dumps({"events": list(run.events)}, indent=2, sort_keys=True), encoding="utf-8")
    (directory / "evaluation.json").write_text(json.dumps(run.evaluation.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    (directory / "usage.json").write_text(json.dumps({"model_requests": 0, "event_count": len(run.events), "synthetic": True}, indent=2, sort_keys=True), encoding="utf-8")


def _provenance(episode: Mapping[str, Any], subtask_id: str, agent_id: str, role_id: str, *, memory_read_ids: list[str] | None = None) -> dict[str, Any]:
    return {"task_id": episode["task_id"], "stream_id": episode["stream_id"], "task_index": episode["task_index"], "assignment_id": episode["assignment"]["assignment_id"], "subtask_id": subtask_id, "assigned_agent_id": agent_id, "actor_type": "agent", "agent_id": agent_id, "role_id": role_id, "model_id": episode["team_size"] and {"agent_A": "small_model", "agent_B": "strong_model", "agent_C": "precise_model"}[agent_id], "memory_read_ids": memory_read_ids or [], "environment_snapshot_id": f"{episode['task_id']}:initial"}


def _normalize_intervention(value: Intervention | Mapping[str, Any]) -> Intervention:
    if isinstance(value, Intervention):
        return value
    operation = value.get("operation")
    if operation == "deny_read":
        return Intervention.deny_memory("agent_A", str(value.get("target_id", "legacy_rule")))
    if operation in {"replace_typed_null", "replace_event"}:
        return Intervention.replace_event(str(value.get("target_id")), value.get("replacement_artifact", TYPED_NULL))
    if operation == "disable_agent":
        return Intervention.disable_agent(str(value["target_id"]))
    raise ValueError(f"unsupported intervention operation: {operation!r}")


def _intervention_id(value: Intervention) -> str:
    return ":".join(part for part in (value.kind, value.agent_id, value.event_id, value.memory_key) if part)
