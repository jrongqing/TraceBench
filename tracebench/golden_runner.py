"""Multi-agent runner and deterministic oracle for executable golden cases."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from .agents import AgentAdapter, AgentRequest, AgentResponse
from .golden_simulator import GoldenSimulator
from .ledger import EventLedger, LedgerEvent
from .research_protocol import (
    RESEARCH_PROTOCOL_V11_VERSION, RESEARCH_PROTOCOL_V12_VERSION,
    RESEARCH_PROTOCOL_V13_VERSION, RESEARCH_PROTOCOL_V14_VERSION,
    RESEARCH_PROTOCOL_V15_VERSION,
    controller_history, controller_runtime_state, is_research_v1, protocol_settings,
    public_controller_feedback, visible_artifacts_for_role, worker_public_state,
)
from .scorecard import build_scorecard


@dataclass(frozen=True)
class GoldenRunResult:
    case_id: str
    scenario_id: str
    episode_results: tuple[dict[str, Any], ...]
    heldout_results: tuple[dict[str, Any], ...]
    usage: dict[str, Any]
    final_state: dict[str, Any]

    @property
    def completed(self) -> int:
        return len(self.episode_results) + len(self.heldout_results)

    @property
    def mean_score(self) -> float:
        records = self.episode_results + self.heldout_results
        return sum(float(record["evaluation"]["score"]) for record in records) / len(records) if records else 0.0


class _RunDirectoryLock:
    """Prevent two real runs from concurrently mutating one artifact directory."""

    def __init__(self, output_root: Path) -> None:
        self.path = output_root / ".tracebench_run.lock"
        self._handle: Any | None = None

    def __enter__(self) -> "_RunDirectoryLock":
        self._handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._handle.close()
            self._handle = None
            raise RuntimeError(
                f"another TRACEBench run is already writing {self.path.parent}; wait for it or use a new output directory"
            ) from exc
        self._handle.seek(0)
        self._handle.truncate()
        self._handle.write(json.dumps({"pid": os.getpid(), "kind": "tracebench_run_lock"}) + "\n")
        self._handle.flush()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._handle is None:
            return
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        self._handle.close()
        self._handle = None


class GoldenCaseRunner:
    def __init__(
        self, spec: Mapping[str, Any], adapters: Mapping[str, AgentAdapter], output_root: str | Path,
        *, model_assignments: Mapping[str, str] | None = None,
        simulator_factory: Callable[[Mapping[str, Any], str | Path], Any] = GoldenSimulator,
        learning_enabled: bool = True,
        organization_updates_enabled: bool = True,
        organization_policy: str = "leader_review",
        resume: bool = False,
        recompute_skipped_review_on_resume: bool = False,
        stop_after_episode_id: str | None = None,
        method_controller: Any | None = None,
        review_signal_provider: Any | None = None,
        guided_contract_repair_attempts: int = 0,
    ) -> None:
        self.spec = deepcopy(dict(spec))
        self._research_v1 = is_research_v1(self.spec)
        # The research evidence-series cases share the compact worker response
        # contract.  A newer protocol must not silently fall back to the
        # older, larger answer/summary envelope, because that turns a provider
        # formatting quirk into a false task failure.
        self._research_v11 = self.spec.get("benchmark_version") in {
            RESEARCH_PROTOCOL_V11_VERSION,
            RESEARCH_PROTOCOL_V12_VERSION,
            RESEARCH_PROTOCOL_V13_VERSION,
            RESEARCH_PROTOCOL_V14_VERSION,
            RESEARCH_PROTOCOL_V15_VERSION,
        }
        self._protocol_settings = protocol_settings(self.spec)
        self.adapters = dict(adapters)
        employees = self.spec["initialization"]["employees"]
        missing = set(employees) - set(self.adapters)
        if missing:
            raise ValueError(f"missing golden adapters for employees: {sorted(missing)}")
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.simulator_factory = simulator_factory
        self.simulator = simulator_factory(self.spec, self.output_root / "workspace")
        self.ledger = self._load_resume_ledger() if resume else EventLedger()
        self.model_assignments = dict(model_assignments or {})
        self.learning_enabled = learning_enabled
        self.organization_updates_enabled = organization_updates_enabled
        if organization_policy not in {"leader_review", "credit_guided"}:
            raise ValueError("organization_policy must be leader_review or credit_guided")
        self.organization_policy = organization_policy
        self.method_controller = method_controller
        self.review_signal_provider = review_signal_provider
        if guided_contract_repair_attempts < 0 or guided_contract_repair_attempts > 2:
            raise ValueError("guided_contract_repair_attempts must be between zero and two")
        self.guided_contract_repair_attempts = guided_contract_repair_attempts
        self._guided_repair_stats = {
            "attempted_stages": 0, "repair_requests": 0,
            "rejected_actions": 0, "repaired_actions": 0,
        }
        self.resume = resume
        self.recompute_skipped_review_on_resume = recompute_skipped_review_on_resume
        episode_ids = [str(item["episode_id"]) for item in self.spec["episodes"] + self.spec["heldout"]]
        if stop_after_episode_id is not None and stop_after_episode_id not in episode_ids:
            raise ValueError("stop_after_episode_id must identify an episode in the case")
        self.stop_after_episode_id = stop_after_episode_id
        integrity_marker = self.output_root / "resume_integrity.json"
        trace_path = self.output_root / "trace.jsonl"
        trace_missing = resume and (self.output_root / "episodes").exists() and (not trace_path.exists() or trace_path.stat().st_size == 0)
        self._resume_trace_missing = trace_missing or integrity_marker.exists()
        if trace_missing:
            integrity_marker.write_text(json.dumps({"trace_complete": False, "reason": "missing_trace_before_resume"}, indent=2), encoding="utf-8")
        self._usage = {"model_requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0}
        self._usage_by_phase: dict[str, dict[str, Any]] = {}
        self._episode_history: list[dict[str, Any]] = []

    def _load_resume_ledger(self) -> EventLedger:
        path = self.output_root / "trace.jsonl"
        if not path.exists():
            return EventLedger()
        completed_ids = {
            directory.name for directory in (self.output_root / "episodes").glob("*")
            if (directory / "episode_result.json").is_file()
        } if (self.output_root / "episodes").exists() else set()
        events: list[LedgerEvent] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            task_id = item.get("provenance", {}).get("task_id") or item.get("payload", {}).get("task_id")
            if task_id and str(task_id).split("-")[0] not in completed_ids:
                continue
            events.append(LedgerEvent(
                event_id=str(item["event_id"]), sequence=int(item["sequence"]),
                event_type=str(item["event_type"]), payload=dict(item.get("payload", {})),
                source=item.get("source"), dependencies=tuple(item.get("dependencies", [])),
                provenance=dict(item.get("provenance", {})), timestamp=str(item.get("timestamp", "")),
            ))
        return EventLedger(events)

    def run(self) -> GoldenRunResult:
        with _RunDirectoryLock(self.output_root):
            return self._run_locked()

    def _run_locked(self) -> GoldenRunResult:
        self._write_json("case_spec.json", self._exportable_case_spec())
        initial_state = self.output_root / "initial_state.json"
        if not self.resume or not initial_state.exists():
            self._write_json("initial_state.json", self.simulator.snapshot())
        episode_results: list[dict[str, Any]] = []
        heldout_results: list[dict[str, Any]] = []
        stopped = False
        for episode in self.spec["episodes"] + self.spec["heldout"]:
            record = self._run_or_restore_episode(episode)
            (heldout_results if episode.get("heldout") else episode_results).append(record)
            if self.stop_after_episode_id == str(episode["episode_id"]):
                stopped = True
                break
        final_state = self.simulator.snapshot()
        result = GoldenRunResult(
            case_id=self.spec["case_id"], scenario_id=self.spec["scenario_id"],
            episode_results=tuple(episode_results), heldout_results=tuple(heldout_results),
            usage=deepcopy(self._usage), final_state=final_state,
        )
        self.ledger.export_jsonl(self.output_root / "trace.jsonl")
        self._write_json("final_state.json", final_state)
        persistent_failures = _persistent_stage_failures(episode_results + heldout_results)
        model_output_failures = [
            failure for failure in persistent_failures
            if failure["error_category"] == "invalid_response"
        ]
        execution_channel_failures = [
            failure for failure in persistent_failures
            if failure["error_category"] != "invalid_response"
        ]
        execution_validity = _execution_validity(
            persistent_failures=persistent_failures,
            model_output_failures=model_output_failures,
            execution_channel_failures=execution_channel_failures,
            resume_trace_missing=self._resume_trace_missing,
        )
        scorecard = build_scorecard(
            episode_results, heldout_results, usage=result.usage, final_state=final_state,
            expected_roles=list(self.spec["initialization"]["roles"]),
            execution_valid=execution_validity["valid_for_comparison"],
        )
        strict_scorecard = None
        if self._research_v1:
            from .strict_scorecard import score_episode_strict, summarize_strict_scores

            episode_specs = {
                str(item["episode_id"]): item
                for item in self.spec["episodes"] + self.spec["heldout"]
            }
            strict_growth = [
                score_episode_strict(record, episode_specs[str(record["episode_id"])])
                for record in episode_results
            ]
            strict_heldout = [
                score_episode_strict(record, episode_specs[str(record["episode_id"])])
                for record in heldout_results
            ]
            strict_scorecard = {
                "growth": summarize_strict_scores(strict_growth) if strict_growth else None,
                "heldout": summarize_strict_scores(strict_heldout) if strict_heldout else None,
                "episode_scores": strict_growth + strict_heldout,
            }
            if strict_heldout:
                scorecard["legacy_primary_result"] = deepcopy(scorecard["primary_result"])
                scorecard["primary_result"] = {
                    "name": "heldout_chain_robust_score_v0.3",
                    "value": strict_scorecard["heldout"]["chain_robust_score"],
                    "scale": [0.0, 10.0],
                    "ranking_eligible": bool(execution_validity["valid_for_comparison"]),
                }
        diagnostics_method = getattr(self.method_controller, "diagnostics", None)
        method_diagnostics = diagnostics_method() if callable(diagnostics_method) else None
        if isinstance(method_diagnostics, Mapping) and method_diagnostics.get("latest_snapshot") is not None:
            from .profiles import evaluate_profile_predictions

            method_diagnostics = deepcopy(dict(method_diagnostics))
            profile_snapshot = method_diagnostics.pop("latest_snapshot")
            self._write_json("profile_snapshot.json", profile_snapshot)
            method_diagnostics["latest_snapshot_file"] = "profile_snapshot.json"
            method_diagnostics["heldout_prediction_validity"] = evaluate_profile_predictions(
                profile_snapshot, heldout_results,
            )
        metrics = {
            "case_id": result.case_id, "scenario_id": result.scenario_id,
            "growth_mean_score": _mean(episode_results), "heldout_mean_score": _mean(heldout_results),
            "overall_mean_score": result.mean_score, "completed_tasks": result.completed,
            "usage": result.usage,
            "call_accounting": {
                "by_phase": deepcopy(self._usage_by_phase),
                "worker_calls": sum(
                    len(record.get("stages", []))
                    for record in episode_results + heldout_results
                ),
                "worker_successful_responses": int(
                    self._usage_by_phase.get("worker", {}).get("model_requests", 0)
                ),
                "auxiliary_successful_responses": sum(
                    int(value.get("model_requests", 0))
                    for phase, value in self._usage_by_phase.items() if phase != "worker"
                ),
                "auxiliary_calls": sum(
                    int(value.get("model_requests", 0))
                    for phase, value in self._usage_by_phase.items() if phase != "worker"
                ),
                "quality_cost_reporting_required": bool(self._research_v1),
            },
            "organization": final_state["organization"],
            "protocol": {
                "experimental_protocol": deepcopy(self._protocol_settings),
                "learning_enabled": self.learning_enabled,
                "organization_updates_enabled": self.organization_updates_enabled,
                "organization_policy": self.organization_policy,
                "method_controller": getattr(self.method_controller, "name", None),
                "guided_contract_repair_attempts": self.guided_contract_repair_attempts,
                "stop_after_episode_id": self.stop_after_episode_id,
                "full_stream_completed": not stopped or result.completed == len(self.spec["episodes"]) + len(self.spec["heldout"]),
            },
            "memory_statuses": {key: value.get("status") for key, value in final_state["memories"].items()},
            "skill_statuses": {key: {"status": value.get("status"), "version": value.get("version"), "attempts": value.get("attempts")} for key, value in final_state["skills"].items()},
            "per_role_scores": _aggregate_role_scores(episode_results, heldout_results),
            "rke_scores": {
                "growth": _mean_rke(episode_results),
                "heldout": _mean_rke(heldout_results),
                "overall": _mean_rke(episode_results + heldout_results),
            },
            "rke_audit_events": len(final_state.get("rke_audit", [])),
            "execution_validity": execution_validity,
            "scorecard": scorecard,
            "strict_scorecard": strict_scorecard,
            "method_diagnostics": method_diagnostics,
            "guided_contract_repair": deepcopy(self._guided_repair_stats),
        }
        self._write_json("metrics.json", metrics)
        return result

    def _run_or_restore_episode(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        path = self.output_root / "episodes" / str(episode["episode_id"]) / "episode_result.json"
        if self.resume and path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            state = record.get("state_after")
            if not isinstance(state, Mapping):
                raise ValueError(f"cannot resume {episode['episode_id']}: state_after is missing")
            restore = getattr(self.simulator, "restore_snapshot", None)
            if callable(restore):
                restore(state)
            else:
                self.simulator.state = deepcopy(dict(state))
            controller_state = record.get("method_controller_state_after")
            if self.method_controller is not None:
                if not isinstance(controller_state, Mapping):
                    raise ValueError(
                        f"cannot safely resume {episode['episode_id']}: method_controller_state_after is missing"
                    )
                restore_controller = getattr(self.method_controller, "restore_state", None)
                if not callable(restore_controller):
                    raise ValueError("method controller does not support exact state restoration")
                restore_controller(controller_state)
            evaluation = record.get("evaluation", {})
            feedback = public_controller_feedback(
                episode, evaluation, list(record.get("stages", [])),
                world_version=_profile_world_version(state),
            )
            self._episode_history.append({
                "episode_id": str(episode["episode_id"]),
                "score": float(evaluation.get("score", 0.0)),
                "success": bool(evaluation.get("success")),
                "per_role": deepcopy(evaluation.get("per_role", {})),
                "rke": deepcopy(evaluation.get("rke", {})),
                "stages": deepcopy(record.get("stages", [])),
                "world_version": _profile_world_version(state),
                "shadow_observations": _shadow_observations(record),
                "review_signals": deepcopy(record.get("review_signals", {})),
                "controller_feedback": feedback,
            })
            review_window = self.spec.get("review_windows", {}).get(str(episode["episode_id"]))
            review = record.get("review")
            if (
                self.recompute_skipped_review_on_resume
                and review_window and review_window != "R4" and not episode.get("heldout")
                and isinstance(review, Mapping) and review.get("skipped") == "organization_updates_disabled"
                and self.organization_updates_enabled
            ):
                record["review"] = self._run_review(str(episode["episode_id"]), review_window)
                record["state_after"] = self.simulator.snapshot()
                self._write_json(path.relative_to(self.output_root), record)
            for stage in record.get("stages", []):
                usage = stage.get("usage")
                if isinstance(usage, Mapping):
                    self._record_usage(usage, phase="worker")
            review = record.get("review")
            if isinstance(review, Mapping) and isinstance(review.get("usage"), Mapping):
                self._record_usage(review["usage"], phase="controller_review")
            meeting = record.get("team_meeting")
            if isinstance(meeting, Mapping):
                for note in meeting.get("notes", []):
                    if isinstance(note, Mapping) and isinstance(note.get("usage"), Mapping):
                        self._record_usage(note["usage"], phase="team_meeting")
            return record
        return self._run_episode(episode)

    def _run_episode(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        episode_id = str(episode["episode_id"])
        episode_relative = Path("episodes") / episode_id
        (self.output_root / episode_relative).mkdir(parents=True, exist_ok=True)
        self.simulator.apply_business_change(episode.get("business_change"))
        shadow_base_state = self.simulator.snapshot()
        artifacts: dict[str, Any] = {}
        stage_records: list[dict[str, Any]] = []
        shadow_stage_records: dict[str, dict[str, Any]] = {}
        shadow_plan_method = getattr(self.method_controller, "shadow_plan", None)
        shadow_plan = shadow_plan_method() if callable(shadow_plan_method) else None
        for stage in episode["stages"]:
            if (
                not episode.get("heldout")
                and
                isinstance(shadow_plan, Mapping)
                and str(shadow_plan.get("role")) == str(stage["role"])
                and str(shadow_plan.get("candidate")) != self.simulator.state["organization"]["roles"][str(stage["role"])]
            ):
                shadow_stage_records[str(stage["stage_id"])] = self._run_shadow_stage(
                    episode, stage, artifacts, str(shadow_plan["candidate"]),
                )
            record = self._run_stage(episode, stage, artifacts)
            stage_records.append(record)
            artifacts[stage["stage_id"]] = {
                "role": str(stage["role"]),
                "artifact": record.get("artifact", ""), "tool_results": record.get("tool_results", []),
                "validated_handoff": _validated_handoff(
                    record.get("tool_results", []), record.get("visible_handoff_facts", {}),
                ),
                "public_summary": record.get("summary", {}),
            }
        shadow_record = self._evaluate_shadow_episode(
            episode, shadow_plan, shadow_base_state, stage_records, shadow_stage_records,
        ) if shadow_stage_records else None
        evaluation = self.simulator.evaluate(episode)
        _annotate_blocked_attribution(evaluation, episode, stage_records)
        if self.learning_enabled and bool(self._protocol_settings["environment_learning"]):
            self.simulator.apply_learning(episode, evaluation)
        feedback = public_controller_feedback(
            episode, evaluation, stage_records,
            world_version=_profile_world_version(self.simulator.snapshot()),
        )
        method_actions = self._run_method_after_episode(episode, evaluation, stage_records, feedback)
        self._episode_history.append({
            "episode_id": episode_id, "score": evaluation["score"], "success": evaluation["success"],
            "per_role": deepcopy(evaluation.get("per_role", {})), "rke": deepcopy(evaluation.get("rke", {})),
            "stages": deepcopy(stage_records),
            "world_version": _profile_world_version(self.simulator.snapshot()),
            "shadow_observations": _shadow_observations({"shadow": shadow_record}),
            "controller_feedback": feedback,
        })
        team_meeting_record = (
            self._run_team_meeting(episode_id)
            if not episode.get("heldout") else None
        )
        review_record = None
        review_window = self.spec.get("review_windows", {}).get(episode_id)
        method_review_enabled = bool(self.method_controller and self.method_controller.review_enabled)
        final_method_review = bool(
            review_window == "R4" and self.method_controller
            and getattr(self.method_controller, "final_review_enabled", False)
        )
        if review_window and not episode.get("heldout") and (
            (review_window != "R4" and (self.organization_updates_enabled or method_review_enabled))
            or final_method_review
        ):
            review_record = self._run_review(episode_id, review_window)
        elif review_window and review_window != "R4" and not episode.get("heldout"):
            review_record = {"window": review_window, "skipped": "organization_updates_disabled"}
        record = {
            "episode_id": episode_id, "title": episode["title"], "heldout": bool(episode.get("heldout")),
            "stages": stage_records, "evaluation": evaluation, "review": review_record,
            "method_actions": method_actions,
            "team_meeting": team_meeting_record,
            "shadow": shadow_record,
            "state_after": self.simulator.snapshot(),
            "method_controller_state_after": (
                self.method_controller.snapshot_state() if self.method_controller is not None else None
            ),
        }
        if isinstance(review_record, Mapping) and isinstance(review_record.get("review_signals"), Mapping):
            record["review_signals"] = deepcopy(review_record["review_signals"])
            record["cpe_evaluation"] = deepcopy(review_record["review_signals"].get("cpe_evaluation"))
            record["checkpoint_judge"] = deepcopy(review_record["review_signals"].get("checkpoint_judge"))
        self._write_json(episode_relative / "episode_result.json", record)
        self.ledger.export_jsonl(self.output_root / "trace.jsonl")
        return record

    def _run_shadow_stage(
        self, episode: Mapping[str, Any], stage: Mapping[str, Any], artifacts: Mapping[str, Any], candidate: str,
    ) -> dict[str, Any]:
        episode_id, role = str(episode["episode_id"]), str(stage["role"])
        knowledge = self.simulator.agent_memories(candidate)
        state = self.simulator.snapshot()
        state["_retrieval_world_versions"] = _episode_retrieval_worlds(episode)
        visible_artifacts = deepcopy(dict(artifacts))
        if self._research_v1 and bool(self._protocol_settings["communication_enforced"]):
            visible_artifacts = visible_artifacts_for_role(
                visible_artifacts, role=role, state=state,
            )
        if self.method_controller is not None:
            knowledge = self.method_controller.select_knowledge(
                agent_id=candidate, role=role, state=state, knowledge=knowledge,
            )
            visible_artifacts = self.method_controller.select_artifacts(
                role=role, state=state, artifacts=visible_artifacts,
            )
        request = AgentRequest(
            agent_id=candidate, role_id=role, task_id=episode_id, stage_id=str(stage["stage_id"]),
            public_goal=(
                str(episode["public_goal"]) + " Execute this target-role task in an isolated shadow branch. "
                "Your actions will be hard-evaluated but cannot modify the production state."
            ),
            observation={
                "private_observation": deepcopy(stage["private_observation"]),
                "company_state": worker_public_state(
                    self.simulator.public_state(episode_id), research_v1=self._research_v1,
                ),
                "available_tools": self.simulator.tool_docs(
                    list(stage["tools"]), episode_id=episode_id,
                ),
                "employee": deepcopy(self.spec["initialization"]["employees"][candidate]),
                "frozen_test": False, "shadow_target_role": role,
            },
            memory=knowledge, artifacts=visible_artifacts, output_schema=self._worker_action_schema(),
            compact_response=self._research_v11,
        )
        event = self.ledger.append(
            "profile_shadow_request", {"task_id": episode_id, "stage_id": stage["stage_id"], "target_role": role},
            source=candidate, provenance={"case_id": self.spec["case_id"], "scenario_id": self.spec["scenario_id"]},
        )
        try:
            response = self.adapters[candidate].run(request)
            self._record_usage(response.usage, phase="shadow")
            value = response.answer.get("value")
            if not isinstance(value, Mapping):
                raise ValueError("shadow response value must be an object")
            actions = _canonicalize_worker_actions(value.get("actions", []))
            if not isinstance(actions, list):
                raise ValueError("shadow actions must be a list")
            record = {
                "agent_id": candidate, "role": role, "stage_id": str(stage["stage_id"]),
                "actions": deepcopy(actions), "artifact": str(value.get("artifact", "")),
                "summary": deepcopy(dict(response.summary)), "usage": deepcopy(dict(response.usage)),
                "knowledge_context": {"memory_ids": sorted(knowledge.get("memories", {})), "skill_ids": sorted(knowledge.get("skills", {}))},
            }
            self.ledger.append(
                "profile_shadow_response", {"task_id": episode_id, "stage_id": stage["stage_id"], "actions": len(actions)},
                source=candidate, dependencies=[event.event_id], provenance={"target_role": role},
            )
            return record
        except Exception as exc:
            safe_error = _safe_error(exc)
            self.ledger.append("agent_failure", safe_error, source=candidate, dependencies=[event.event_id], provenance={"task_id": episode_id, "stage_id": f"shadow_{stage['stage_id']}"})
            return {"agent_id": candidate, "role": role, "stage_id": str(stage["stage_id"]), "actions": [], "error": safe_error}

    def _evaluate_shadow_episode(
        self, episode: Mapping[str, Any], shadow_plan: Mapping[str, Any] | None,
        base_state: Mapping[str, Any], actual_stages: list[dict[str, Any]],
        shadow_stages: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        role = str(shadow_plan["role"]) if isinstance(shadow_plan, Mapping) else ""
        candidate = str(shadow_plan["candidate"]) if isinstance(shadow_plan, Mapping) else ""
        shadow_root = self.output_root / "episodes" / str(episode["episode_id"]) / "shadow_workspace"
        simulator = self.simulator_factory(self.spec, shadow_root)
        restore = getattr(simulator, "restore_snapshot", None)
        if callable(restore):
            restore(base_state)
        else:
            simulator.state = deepcopy(dict(base_state))
        replay_errors: list[dict[str, str]] = []
        actual_by_stage = {str(record["stage_id"]): record for record in actual_stages}
        for stage in episode["stages"]:
            stage_id = str(stage["stage_id"])
            selected = shadow_stages.get(stage_id, actual_by_stage.get(stage_id, {}))
            actor = candidate if stage_id in shadow_stages else str(selected.get("agent_id", "shadow-replay"))
            for action in selected.get("actions", [])[:8]:
                try:
                    tool = str(action["tool"])
                    if tool not in stage["tools"]:
                        raise ValueError("tool_not_allowed")
                    args = json.loads(str(action.get("args_json", "{}")))
                    if not isinstance(args, Mapping):
                        raise ValueError("args_not_object")
                    simulator.execute(tool, args, actor=actor, episode_id=str(episode["episode_id"]))
                except Exception as exc:
                    replay_errors.append({"stage_id": stage_id, "error": type(exc).__name__})
        evaluation = simulator.evaluate(episode)
        role_metrics = evaluation.get("per_role", {}).get("roles", {}).get(role, {})
        observation = {
            "agent_id": candidate, "role": role,
            "normalized_score": role_metrics.get("normalized_score"),
            "score": role_metrics.get("score"), "max_score": role_metrics.get("max_score"),
            "world_version": _profile_world_version(base_state),
        }
        return {
            "plan": deepcopy(dict(shadow_plan or {})), "stages": deepcopy(dict(shadow_stages)),
            "evaluation": evaluation, "observation": observation,
            "replay_errors": replay_errors, "production_state_mutated": False,
        }

    def _run_stage(self, episode: Mapping[str, Any], stage: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
        episode_id = str(episode["episode_id"])
        role = str(stage["role"])
        organization = self.simulator.state["organization"]
        agent_id = organization["roles"][role]
        allowed_tools = list(stage["tools"])
        interactive_tools = _stage_interactive_tools(stage)
        business_tools = [tool for tool in allowed_tools if tool not in interactive_tools]
        if not business_tools:
            # Legacy one-shot stages may omit an explicit interaction list.
            # Their declared tools are outcome-bearing by construction.
            business_tools = list(allowed_tools)
        initial_allowed_tools = _stage_initial_round_tools(stage, allowed_tools)
        knowledge = self.simulator.agent_memories(agent_id)
        state = self.simulator.snapshot()
        state["_retrieval_world_versions"] = _episode_retrieval_worlds(episode)
        visible_artifacts = deepcopy(dict(artifacts))
        if self._research_v1 and bool(self._protocol_settings["communication_enforced"]):
            visible_artifacts = visible_artifacts_for_role(
                visible_artifacts, role=role, state=state,
            )
        if self.method_controller is not None:
            knowledge = self.method_controller.select_knowledge(
                agent_id=agent_id, role=role, state=state, knowledge=knowledge,
            )
            visible_artifacts = self.method_controller.select_artifacts(
                role=role, state=state, artifacts=visible_artifacts,
            )
        empty_action_response = (
            'If no supported action can be taken, return exactly {"value":{"actions":[]}}.'
            if self._research_v11
            else 'If no supported action can be taken, return exactly {"answer":{"value":{"actions":[],"artifact":""}},"summary":{"outcome":"no action","evidence":[]}}.'
        )
        visible_handoff_facts = _visible_handoff_facts(visible_artifacts)
        private_observation = _resolved_procedure_observation(
            stage["private_observation"], visible_handoff_facts,
        )
        procedure_hint = private_observation.get("procedure_call_hint", {})
        missing_handoff_input_fields = (
            list(procedure_hint.get("missing_handoff_input_fields", []))
            if isinstance(procedure_hint, Mapping) else []
        )
        # V1.2 semantic tasks use direct business tools rather than a
        # procedure hint. Their declared upstream fact is still required for
        # public attribution: a later rejected call without that fact is an
        # upstream block, not evidence that the later role is incapable.
        if not missing_handoff_input_fields:
            direct_handoff_fields = stage.get("handoff_input_fields", [])
            if isinstance(direct_handoff_fields, list):
                missing_handoff_input_fields = [
                    str(field) for field in direct_handoff_fields
                    if str(field) not in visible_handoff_facts
                ]
        request_observation = {
            "private_observation": private_observation,
            "company_state": worker_public_state(
                self.simulator.public_state(episode_id), research_v1=self._research_v1,
            ),
            "available_tools": self.simulator.tool_docs(
                initial_allowed_tools, episode_id=episode_id,
            ),
            "employee": deepcopy(self.spec["initialization"]["employees"][agent_id]),
            "frozen_test": bool(episode.get("heldout")),
        }
        request = AgentRequest(
            agent_id=agent_id, role_id=role, task_id=episode_id, stage_id=str(stage["stage_id"]),
            public_goal=(
                str(episode["public_goal"]) + " Execute supported operations with the available tools. "
                "Do not merely describe the plan. For each action, put its arguments in the normal nested "
                "JSON object named args; do not serialize arguments into a string. "
                + empty_action_response
            ),
            observation=request_observation,
            memory=knowledge, artifacts=visible_artifacts,
            output_schema=self._worker_action_schema(),
            compact_response=self._research_v11,
        )
        event = self.ledger.append(
            "agent_request", {"task_id": episode_id, "stage_id": stage["stage_id"], "role": role, "allowed_tools": initial_allowed_tools},
            source=agent_id, provenance={"case_id": self.spec["case_id"], "scenario_id": self.spec["scenario_id"], "model": self.model_assignments.get(agent_id, "unspecified")},
        )
        try:
            response = self.adapters[agent_id].run(request)
        except Exception as exc:
            safe_error = _safe_error(exc)
            self.ledger.append("agent_failure", safe_error, source=agent_id, dependencies=[event.event_id], provenance={"task_id": episode_id, "stage_id": stage["stage_id"]})
            return {"agent_id": agent_id, "role": role, "stage_id": stage["stage_id"], "actions": [], "tool_results": [], "artifact": "", "summary": {}, "error": safe_error, "interactive_tools": sorted(interactive_tools), "business_tools": business_tools, "visible_handoff_facts": visible_handoff_facts, "missing_handoff_input_fields": missing_handoff_input_fields}
        try:
            self._record_usage(response.usage, phase="worker")
            value = response.answer.get("value")
            if not isinstance(value, Mapping):
                raise ValueError("golden response value must be an object")
            actions = _canonicalize_worker_actions(value.get("actions", []))
            if not isinstance(actions, list):
                raise ValueError("golden response actions must be a list")
            artifact = value.get("artifact", "")
        except Exception as exc:
            safe_error = _safe_error(exc)
            self.ledger.append("agent_failure", safe_error, source=agent_id, dependencies=[event.event_id], provenance={"task_id": episode_id, "stage_id": stage["stage_id"]})
            return {"agent_id": agent_id, "role": role, "stage_id": stage["stage_id"], "actions": [], "tool_results": [], "artifact": "", "summary": {}, "error": safe_error, "interactive_tools": sorted(interactive_tools), "business_tools": business_tools, "visible_handoff_facts": visible_handoff_facts, "missing_handoff_input_fields": missing_handoff_input_fields}
        tool_results = self._execute_actions(actions, initial_allowed_tools, actor=agent_id, episode_id=episode_id, dependency=event.event_id)
        all_actions = deepcopy(list(actions))
        all_tool_results = deepcopy(tool_results)
        combined_usage = deepcopy(dict(response.usage))
        interaction_records: list[dict[str, Any]] = []
        interaction_error: str | None = None
        max_agent_rounds = _stage_max_agent_rounds(stage)
        current_actions, current_results = actions, tool_results
        while (
            len(interaction_records) + 1 < max_agent_rounds
            and _has_successful_interactive_tool(current_actions, current_results, interactive_tools)
        ):
            feedback = _public_tool_feedback(current_actions, current_results)
            followup_observation = deepcopy(request_observation)
            followup_observation["tool_feedback"] = feedback
            followup_observation["interaction_round"] = len(interaction_records) + 2
            followup_observation["available_tools"] = self.simulator.tool_docs(
                allowed_tools, episode_id=episode_id,
            )
            followup = AgentRequest(
                agent_id=agent_id, role_id=role, task_id=episode_id, stage_id=str(stage["stage_id"]),
                public_goal=(
                    str(episode["public_goal"]) + " You have received verified results from the tools you requested. "
                    "Use only those results, visible handoffs, current valid memory, and the available tools to complete "
                    "the work. If a business tool is available and the required signed evidence is present, submit exactly "
                    "one business operation now; do not spend this final interaction reading optional noise or archival "
                    "documents. Submit the business operation rather than merely describing it. "
                    + empty_action_response
                ),
                observation=followup_observation, memory=knowledge, artifacts=visible_artifacts,
                output_schema=self._worker_action_schema(), compact_response=self._research_v11,
            )
            followup_event = self.ledger.append(
                "agent_interaction_request", {
                    "task_id": episode_id, "stage_id": stage["stage_id"],
                    "role": role, "round": len(interaction_records) + 2,
                    "tool_feedback_count": len(feedback),
                }, source=agent_id, dependencies=[event.event_id],
                provenance={"case_id": self.spec["case_id"], "scenario_id": self.spec["scenario_id"], "model": self.model_assignments.get(agent_id, "unspecified")},
            )
            try:
                followup_response = self.adapters[agent_id].run(followup)
                self._record_usage(followup_response.usage, phase="worker")
                followup_value = followup_response.answer.get("value")
                if not isinstance(followup_value, Mapping):
                    raise ValueError("interactive response value must be an object")
                followup_actions = _canonicalize_worker_actions(followup_value.get("actions", []))
                if not isinstance(followup_actions, list):
                    raise ValueError("interactive response actions must be a list")
                followup_artifact = followup_value.get("artifact", "")
            except Exception as exc:
                interaction_error = _safe_error(exc)
                self.ledger.append(
                    "agent_failure", interaction_error, source=agent_id,
                    dependencies=[followup_event.event_id],
                    provenance={"task_id": episode_id, "stage_id": stage["stage_id"], "round": len(interaction_records) + 2},
                )
                break
            followup_results = self._execute_actions(
                followup_actions, allowed_tools, actor=agent_id, episode_id=episode_id,
                dependency=followup_event.event_id,
            )
            all_actions.extend(deepcopy(followup_actions))
            all_tool_results.extend(deepcopy(followup_results))
            combined_usage = _merge_usage(combined_usage, followup_response.usage)
            interaction_records.append({
                "round": len(interaction_records) + 2,
                "actions": deepcopy(followup_actions),
                "tool_results": deepcopy(followup_results),
                "tool_feedback": feedback,
                "summary": deepcopy(dict(followup_response.summary)),
                "usage": deepcopy(dict(followup_response.usage)),
            })
            self.ledger.append(
                "agent_interaction_response", {
                    "task_id": episode_id, "stage_id": stage["stage_id"],
                    "round": len(interaction_records) + 1, "actions": len(followup_actions),
                    "summary": followup_response.summary,
                }, source=agent_id, dependencies=[followup_event.event_id], provenance={"role": role},
            )
            response = followup_response
            artifact = followup_artifact or artifact
            current_actions, current_results = followup_actions, followup_results
        repair_records: list[dict[str, Any]] = []
        if interaction_error is None and not episode.get("heldout") and self.guided_contract_repair_attempts:
            repair_records = self._run_guided_contract_repairs(
                episode=episode, stage=stage, agent_id=agent_id, role=role,
                knowledge=knowledge, artifacts=visible_artifacts,
                actions=list(actions), tool_results=tool_results,
            )
            for repair in repair_records:
                all_actions.extend(deepcopy(repair["actions"]))
                all_tool_results.extend(deepcopy(repair["tool_results"]))
                combined_usage = _merge_usage(combined_usage, repair["usage"])
        self.ledger.append(
            "agent_response", {"task_id": episode_id, "stage_id": stage["stage_id"], "actions": len(all_actions), "summary": response.summary, "artifact": str(artifact), "guided_repair_attempts": len(repair_records)},
            source=agent_id, dependencies=[event.event_id], provenance={"role": role},
        )
        return {
            "agent_id": agent_id, "role": role, "stage_id": stage["stage_id"],
            "actions": all_actions, "tool_results": all_tool_results,
            "interactive_tools": sorted(interactive_tools), "business_tools": business_tools,
            "initial_actions": deepcopy(list(actions)), "initial_tool_results": deepcopy(tool_results),
            "interactive_rounds": interaction_records,
            "guided_repairs": repair_records,
            "artifact": str(artifact), "summary": deepcopy(dict(response.summary)), "usage": combined_usage,
            "knowledge_context": {
                "memory_ids": sorted(knowledge.get("memories", {})),
                "skill_ids": sorted(knowledge.get("skills", {})),
            },
            "visible_artifact_ids": sorted(visible_artifacts),
            "visible_handoff_facts": visible_handoff_facts,
            "missing_handoff_input_fields": missing_handoff_input_fields,
            **({"error": interaction_error} if interaction_error is not None else {}),
        }

    def _run_guided_contract_repairs(
        self, *, episode: Mapping[str, Any], stage: Mapping[str, Any], agent_id: str, role: str,
        knowledge: Mapping[str, Any], artifacts: Mapping[str, Any], actions: list[Any],
        tool_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        episode_id = str(episode["episode_id"])
        repairs: list[dict[str, Any]] = []
        current_actions = actions
        current_results = tool_results
        for attempt in range(1, self.guided_contract_repair_attempts + 1):
            diagnostics = _contract_argument_diagnostics(
                self.spec, episode_id, current_actions, current_results,
            )
            if not diagnostics:
                break
            self._guided_repair_stats["attempted_stages"] += int(not repairs)
            self._guided_repair_stats["repair_requests"] += 1
            self._guided_repair_stats["rejected_actions"] += len(diagnostics)
            repair_tools = sorted({item["tool"] for item in diagnostics})
            request = AgentRequest(
                agent_id=agent_id, role_id=role, task_id=episode_id,
                stage_id=f"{stage['stage_id']}_guided_repair_{attempt}",
                public_goal=(
                    "Repair the rejected operation using the exact validated tool requirements. "
                    "Execute only the rejected tools and do not repeat operations that already succeeded."
                ),
                observation={
                    "private_observation": deepcopy(stage["private_observation"]),
                    "company_state": worker_public_state(
                        self.simulator.public_state(episode_id), research_v1=self._research_v1,
                    ),
                    "available_tools": self.simulator.tool_docs(
                        repair_tools, episode_id=episode_id,
                    ),
                    "employee": deepcopy(self.spec["initialization"]["employees"][agent_id]),
                    "frozen_test": False, "guided_repair": True,
                    "repair_attempt": attempt, "tool_rejections": diagnostics,
                },
                memory=knowledge, artifacts=artifacts, output_schema=self._worker_action_schema(),
                compact_response=self._research_v11,
            )
            event = self.ledger.append(
                "guided_repair_request", {
                    "task_id": episode_id, "stage_id": stage["stage_id"],
                    "attempt": attempt, "tools": repair_tools, "diagnostics": diagnostics,
                }, source=agent_id,
                provenance={"case_id": self.spec["case_id"], "role": role},
            )
            try:
                response = self.adapters[agent_id].run(request)
                self._record_usage(response.usage, phase="guided_repair")
                value = response.answer.get("value")
                if not isinstance(value, Mapping) or not isinstance(value.get("actions"), list):
                    raise ValueError("guided repair response must contain actions")
                repair_actions = _canonicalize_worker_actions(value["actions"])
                repair_results = self._execute_actions(
                    repair_actions, repair_tools, actor=agent_id,
                    episode_id=episode_id, dependency=event.event_id,
                )
                repaired = sum(bool(item.get("ok")) for item in repair_results)
                self._guided_repair_stats["repaired_actions"] += repaired
                record = {
                    "attempt": attempt, "diagnostics": diagnostics,
                    "actions": deepcopy(repair_actions), "tool_results": deepcopy(repair_results),
                    "summary": deepcopy(dict(response.summary)), "usage": deepcopy(dict(response.usage)),
                    "successful_actions": repaired,
                }
                self.ledger.append(
                    "guided_repair_response", {
                        "task_id": episode_id, "stage_id": stage["stage_id"],
                        "attempt": attempt, "successful_actions": repaired,
                    }, source=agent_id, dependencies=[event.event_id], provenance={"role": role},
                )
            except Exception as exc:
                safe_error = _safe_error(exc)
                record = {
                    "attempt": attempt, "diagnostics": diagnostics,
                    "actions": [], "tool_results": [], "summary": {}, "usage": {},
                    "successful_actions": 0, "error": safe_error,
                }
                self.ledger.append(
                    "guided_repair_failure", safe_error, source=agent_id,
                    dependencies=[event.event_id],
                    provenance={"task_id": episode_id, "stage_id": stage["stage_id"], "role": role},
                )
            repairs.append(record)
            current_actions = record["actions"]
            current_results = record["tool_results"]
        return repairs

    def _run_review(self, source_episode_id: str, review_window: str) -> dict[str, Any]:
        organization = self.simulator.state["organization"]
        leader = organization["leader"]
        visible_history = controller_history(self._episode_history, research_v1=self._research_v1)
        review_signals = None
        if self.review_signal_provider is not None:
            review_signals = self.review_signal_provider.collect(
                review_window=review_window, history=deepcopy(visible_history),
                state=self.simulator.snapshot(), employees=self.spec["initialization"]["employees"],
            )
            for usage in review_signals.get("usages", []):
                if isinstance(usage, Mapping):
                    self._record_usage(usage, phase="review_signal")
            if self._episode_history:
                self._episode_history[-1]["review_signals"] = deepcopy(review_signals)
        if self.method_controller is not None and self.method_controller.review_enabled:
            controller_before = self.method_controller.snapshot_state() if self._research_v1 else None
            decisions = self.method_controller.review(
                review_window=review_window, history=deepcopy(visible_history),
                state=self.simulator.snapshot(), employees=self.spec["initialization"]["employees"],
            )
            results = self._execute_method_actions(decisions, source_episode_id, phase=f"review_{review_window}")
            if controller_before is not None and _transaction_rolled_back(results):
                self.method_controller.restore_state(controller_before)
            self.ledger.append(
                "method_controller_review", {
                    "method": self.method_controller.name, "review_window": review_window,
                    "actions": [self._method_action_dict(item) for item in decisions], "tool_results": results,
                }, source=self.method_controller.name,
                provenance={"task_id": source_episode_id, "stage_id": f"review_{review_window}"},
            )
            return {
                "window": review_window, "leader": leader,
                "actions": [self._method_action_dict(item) for item in decisions],
                "tool_results": results, "method": self.method_controller.name,
                "summary": {"outcome": "deterministic method-controller decision"}, "usage": {},
                "review_signals": deepcopy(review_signals),
            }
        if self.organization_policy == "credit_guided":
            from .credit_controller import CreditGuidedController
            decision = CreditGuidedController().decide(
                review_window=review_window, history=deepcopy(visible_history),
                state=self.simulator.snapshot(), employees=self.spec["initialization"]["employees"],
            )
            actions = decision["actions"]
            results = self._execute_actions(actions, ["organization.keep", "organization.update"], actor=leader, episode_id=source_episode_id, dependency=None)
            self.ledger.append(
                "credit_guided_decision", {"review_window": review_window, "decision": deepcopy(decision), "tool_results": results},
                source="CreditGuidedController", provenance={"task_id": source_episode_id, "stage_id": f"review_{review_window}"},
            )
            return {"window": review_window, "leader": leader, "actions": deepcopy(actions), "tool_results": results, "credit_decision": decision, "summary": {"outcome": "deterministic credit-guided decision"}, "usage": {}}
        request = AgentRequest(
            agent_id=leader, role_id="leader", task_id=f"{source_episode_id}-{review_window}", stage_id=f"review_{review_window}",
            public_goal=(
                "Review the organization using only completed-task evidence. Choose organization.keep when evidence "
                "does not justify transition cost, or organization.update with explicit role swaps and leader."
            ),
            observation={
                "review_window": review_window, "completed_tasks": deepcopy(visible_history),
                "company_state": worker_public_state(
                    self.simulator.public_state(source_episode_id), research_v1=self._research_v1,
                ),
                "available_tools": self.simulator.tool_docs(["organization.keep", "organization.update"]),
            },
            memory=self.simulator.agent_memories(leader), artifacts={}, output_schema=_action_schema(include_artifact=False),
            compact_response=self._research_v11,
        )
        try:
            response = self.adapters[leader].run(request)
            self._record_usage(response.usage, phase="controller_review")
            value = response.answer.get("value", {})
            if not isinstance(value, Mapping):
                raise ValueError("golden review response value must be an object")
            actions = _canonicalize_worker_actions(value.get("actions", []))
            if not isinstance(actions, list):
                raise ValueError("golden review actions must be a list")
        except Exception as exc:
            safe_error = _safe_error(exc)
            self.ledger.append(
                "agent_failure", safe_error, source=leader,
                provenance={"task_id": source_episode_id, "stage_id": f"review_{review_window}"},
            )
            return {"window": review_window, "leader": leader, "actions": [], "tool_results": [], "summary": {}, "error": safe_error}
        results = self._execute_actions(actions, ["organization.keep", "organization.update"], actor=leader, episode_id=source_episode_id, dependency=None)
        return {"window": review_window, "leader": leader, "actions": deepcopy(list(actions)), "tool_results": results, "summary": deepcopy(dict(response.summary)), "usage": deepcopy(dict(response.usage))}

    def _run_method_after_episode(
        self, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        stage_records: list[dict[str, Any]], feedback: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        if self.method_controller is None or episode.get("heldout"):
            return []
        controller_episode: Mapping[str, Any] = episode
        controller_evaluation: Mapping[str, Any] = evaluation
        if self._research_v1:
            controller_episode = deepcopy(dict(feedback))
            controller_evaluation = {
                "success": bool(feedback.get("task_success")),
                "score_band": feedback.get("task_score_band"),
                "operation_success_rate": feedback.get("operation_success_rate"),
            }
        controller_before = self.method_controller.snapshot_state() if self._research_v1 else None
        decisions = self.method_controller.after_episode(
            episode=controller_episode, evaluation=controller_evaluation,
            state=controller_runtime_state(self.simulator.snapshot(), research_v1=self._research_v1),
            employees=self.spec["initialization"]["employees"],
        )
        results = self._execute_method_actions(decisions, str(episode["episode_id"]), phase="after_episode")
        if controller_before is not None and _transaction_rolled_back(results):
            self.method_controller.restore_state(controller_before)
        if decisions:
            self.ledger.append(
                "method_controller_learning", {
                    "method": self.method_controller.name,
                    "actions": [self._method_action_dict(item) for item in decisions], "tool_results": results,
                }, source=self.method_controller.name,
                provenance={"task_id": str(episode["episode_id"]), "stage_id": "after_episode"},
            )
        return results

    def _run_team_meeting(self, source_episode_id: str) -> dict[str, Any] | None:
        controller = self.method_controller
        if controller is None or not getattr(controller, "team_meeting_enabled", False):
            return None
        completed = len(self._episode_history)
        should_run = getattr(controller, "should_run_team_meeting", None)
        if not callable(should_run) or not should_run(completed):
            return None

        meeting_id = f"meeting_after_{completed:02d}"
        roles = dict(self.simulator.state["organization"]["roles"])
        role_by_agent = {str(agent): str(role) for role, agent in roles.items()}
        interval = self._episode_history[max(0, completed - 6):completed]
        notes: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for agent_id in sorted(self.spec["initialization"]["employees"]):
            role = role_by_agent.get(agent_id, "unassigned")
            work = []
            for item in interval:
                if self._research_v1:
                    item = item.get("controller_feedback", {})
                stages = [
                    {
                        "stage_id": str(stage.get("stage_id", "")),
                        "role": str(stage.get("role", "")),
                        "actions": deepcopy(stage.get("actions", [])),
                    }
                    for stage in item.get("stages", [])
                    if str(stage.get("agent_id", "")) == agent_id
                ]
                if stages:
                    work.append({
                        "episode_id": str(item.get("episode_id", "")),
                        "score_band": item.get("task_score_band", item.get("score")),
                        "success": item.get("task_success", item.get("success")),
                        "stages": stages,
                    })
            knowledge = self.simulator.agent_memories(agent_id)
            knowledge = controller.select_knowledge(
                agent_id=agent_id, role=role,
                state=controller_runtime_state(self.simulator.snapshot(), research_v1=self._research_v1),
                knowledge=knowledge,
            )
            request = AgentRequest(
                agent_id=agent_id, role_id=role,
                task_id=f"{source_episode_id}-{meeting_id}", stage_id="team_meeting_share",
                public_goal=(
                    "Share a concise public work report for the team meeting. Use only completed-task "
                    "evidence. Report reusable experience, failures, dependencies, and next recommendations. "
                    "Do not propose role changes and do not claim that shared knowledge is already certified."
                ),
                observation={
                    "meeting_id": meeting_id,
                    "covered_growth_tasks": [str(item.get("episode_id", "")) for item in interval],
                    "current_role": role,
                    "own_completed_work": work,
                    "organization": deepcopy(self.simulator.public_state(source_episode_id).get("organization", {})),
                },
                memory=knowledge, artifacts={}, output_schema=_meeting_note_schema(),
            )
            event = self.ledger.append(
                "team_meeting_request", {"meeting_id": meeting_id, "role": role},
                source=agent_id,
                provenance={"task_id": source_episode_id, "stage_id": "team_meeting_share"},
            )
            try:
                response = self.adapters[agent_id].run(request)
                self._record_usage(response.usage, phase="team_meeting")
                value = response.answer.get("value")
                if not isinstance(value, Mapping):
                    raise ValueError("team meeting response value must be an object")
                note = {
                    "meeting_id": meeting_id, "agent_id": agent_id, "role": role,
                    **deepcopy(dict(value)),
                    "summary": deepcopy(dict(response.summary)),
                    "usage": deepcopy(dict(response.usage)),
                }
                notes.append(note)
                self.ledger.append(
                    "team_meeting_note", {"meeting_id": meeting_id, "role": role},
                    source=agent_id, dependencies=[event.event_id],
                    provenance={"task_id": source_episode_id, "stage_id": "team_meeting_share"},
                )
            except Exception as exc:
                failure = {"meeting_id": meeting_id, "agent_id": agent_id, **_safe_error(exc)}
                failures.append(failure)
                self.ledger.append(
                    "agent_failure", failure, source=agent_id, dependencies=[event.event_id],
                    provenance={"task_id": source_episode_id, "stage_id": "team_meeting_share"},
                )
        controller.record_team_meeting(
            meeting_id=meeting_id, completed_growth_tasks=completed,
            notes=notes, failures=failures,
        )
        return {
            "meeting_id": meeting_id, "completed_growth_tasks": completed,
            "notes": notes, "failures": failures,
        }

    def _execute_method_actions(self, decisions: Any, episode_id: str, *, phase: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        state_before = self.simulator.snapshot() if self._research_v1 else None
        for decision in decisions:
            serialized = [{"tool": decision.tool, "args_json": json.dumps(decision.args, ensure_ascii=False)}]
            result = self._execute_actions(
                serialized, [decision.tool], actor=decision.actor,
                episode_id=episode_id, dependency=None,
            )[0]
            result["controller_reason"] = decision.reason
            result["controller_phase"] = phase
            records.append(result)
            if self._research_v1 and not result.get("ok"):
                break
        if state_before is not None and any(not item.get("ok") for item in records):
            restore = getattr(self.simulator, "restore_snapshot", None)
            if not callable(restore):
                raise RuntimeError("Research v1 requires exact simulator rollback support")
            restore(state_before)
            for record in records:
                record["transaction_rolled_back"] = True
                record["changed_top_level"] = []
        return records

    def _worker_action_schema(self) -> dict[str, Any]:
        """Return the task-stage contract appropriate to the benchmark revision."""
        # V1.1/V1.2 route accepted business facts through validated directed
        # handoffs. A free-text artifact is therefore neither an input nor an
        # evaluation target, and omitting it removes an avoidable JSON-escaping
        # failure mode from every compared method.
        return _action_schema(include_artifact=not self._research_v11)

    @staticmethod
    def _method_action_dict(decision: Any) -> dict[str, Any]:
        return {
            "tool": decision.tool, "args": deepcopy(decision.args),
            "actor": decision.actor, "reason": decision.reason,
        }

    def _execute_actions(
        self, actions: Any, allowed_tools: list[str], *, actor: str, episode_id: str, dependency: str | None,
    ) -> list[dict[str, Any]]:
        if not isinstance(actions, list):
            return [{"ok": False, "error": "actions_not_list"}]
        records: list[dict[str, Any]] = []
        for index, action in enumerate(actions[:8]):
            if not isinstance(action, Mapping):
                records.append({"ok": False, "error": "action_not_object"})
                continue
            tool = action.get("tool")
            policy_substitution = False
            if tool == "organization.update" and not self.organization_updates_enabled:
                tool = "organization.keep"
                action = {"tool": tool, "args_json": json.dumps({"reason": "organization updates disabled by benchmark baseline"})}
                policy_substitution = True
            if tool not in allowed_tools:
                records.append({"ok": False, "tool": tool, "error": "tool_not_allowed"})
                continue
            try:
                args = json.loads(str(action.get("args_json", "{}")))
                if not isinstance(args, Mapping):
                    raise ValueError("args_json must decode to an object")
                if self.method_controller is not None:
                    tool, args = self.method_controller.normalize_agent_action(str(tool), args, actor)
                before = self.simulator.snapshot()
                result = self.simulator.execute(str(tool), args, actor=actor, episode_id=episode_id)
                changed = _changed_top_level(before, self.simulator.state)
                record = {"ok": True, "tool": tool, "args": deepcopy(dict(args)), "result": result, "changed_top_level": changed}
                if policy_substitution:
                    record["policy_substitution"] = "organization_update_to_keep"
                self.ledger.append(
                    "tool_result", record, source=actor,
                    dependencies=[dependency] if dependency else (),
                    provenance={"task_id": episode_id, "action_index": index},
                )
            except Exception as exc:
                record = {"ok": False, "tool": tool, "error": type(exc).__name__}
                reason = str(exc)
                if reason in {
                    "tool prerequisite is not satisfied",
                    "tool arguments do not satisfy the declared contract",
                }:
                    record["error_reason"] = reason
                self.ledger.append("tool_error", record, source=actor, dependencies=[dependency] if dependency else (), provenance={"task_id": episode_id, "action_index": index})
            records.append(record)
        return records

    def _record_usage(self, usage: Mapping[str, Any], *, phase: str = "unspecified") -> None:
        bucket = self._usage_by_phase.setdefault(phase, {
            "model_requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "latency_ms": 0.0,
        })
        self._usage["model_requests"] += 1
        bucket["model_requests"] += 1
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key, 0)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self._usage[key] += value
                bucket[key] += value
        latency = usage.get("latency_ms", 0)
        if isinstance(latency, (int, float)) and not isinstance(latency, bool) and latency >= 0:
            self._usage["latency_ms"] += float(latency)
            bucket["latency_ms"] += float(latency)

    def _write_json(self, relative: str | Path, payload: Any) -> None:
        path = self.output_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    def _exportable_case_spec(self) -> dict[str, Any]:
        """Persist a reproducible manifest without V1.5 private task truth."""
        exported = deepcopy(self.spec)
        private_runtime = exported.pop("_v15_runtime", None)
        if isinstance(private_runtime, Mapping):
            canonical = json.dumps(private_runtime, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            tasks = private_runtime.get("tasks", {})
            oracle_actions = exported.pop("oracle_actions", {})
            oracle_artifacts = exported.pop("oracle_artifacts", {})
            exported["private_runtime_manifest"] = {
                "redacted": True,
                "generator": str(private_runtime.get("generator", "unknown")),
                "task_count": len(tasks) if isinstance(tasks, Mapping) else 0,
                "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                "oracle_action_count": len(oracle_actions) if isinstance(oracle_actions, Mapping) else 0,
                "oracle_artifact_count": len(oracle_artifacts) if isinstance(oracle_artifacts, Mapping) else 0,
            }
        return exported


class GoldenOracleAdapter:
    """Deterministic action oracle used to verify every golden task is executable."""

    def __init__(self, case_id: str, spec: Mapping[str, Any] | None = None) -> None:
        self.case_id = case_id
        self.spec = deepcopy(dict(spec)) if spec is not None else None

    def run(self, request: AgentRequest) -> AgentResponse:
        if request.stage_id == "team_meeting_share":
            return AgentResponse(
                answer={"value": _oracle_meeting_note(request)},
                summary={"outcome": "meeting note shared", "evidence": [request.task_id]},
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
            )
        actions = self._retrieval_actions(request) or self._actions(request)
        artifact = f"oracle artifact for {request.task_id}/{request.stage_id}"
        if self.spec is not None:
            artifact = str(
                self.spec.get("oracle_artifacts", {}).get(
                    f"{request.task_id}:{request.stage_id}", artifact,
                )
            )
        return AgentResponse(
            answer={"value": {"actions": actions, "artifact": artifact}},
            summary={"outcome": "oracle actions submitted", "evidence": [request.task_id, request.stage_id]},
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
        )

    def _actions(self, request: AgentRequest) -> list[dict[str, str]]:
        if self.spec is not None:
            if request.stage_id.startswith("review_"):
                actions = self.spec.get("review_oracle", {}).get(request.stage_id)
            else:
                actions = self.spec.get("oracle_actions", {}).get(f"{request.task_id}:{request.stage_id}")
            if actions is not None:
                return deepcopy(actions)
        return _oracle_actions(self.case_id, request.task_id, request.stage_id)

    @staticmethod
    def _retrieval_actions(request: AgentRequest) -> list[dict[str, str]]:
        """Respect a retrieve-before-act stage when verifying Oracle closure."""
        observation = request.observation
        if "tool_feedback" in observation:
            return []
        tools = observation.get("available_tools", {})
        if not isinstance(tools, Mapping) or "document.read" not in tools:
            return []
        private = observation.get("private_observation", {})
        index = private.get("document_index", []) if isinstance(private, Mapping) else []
        if not isinstance(index, list):
            return []
        actions: list[dict[str, str]] = []
        for item in index:
            if isinstance(item, Mapping) and isinstance(item.get("id"), str):
                actions.append(_action("document.read", id=str(item["id"])))
        return actions


def _action(tool: str, **args: Any) -> dict[str, str]:
    return {"tool": tool, "args_json": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}


def _persistent_stage_failures(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    for episode in records:
        stages = list(episode.get("stages", []))
        shadow = episode.get("shadow")
        if isinstance(shadow, Mapping) and isinstance(shadow.get("stages"), Mapping):
            stages.extend(shadow["stages"].values())
        for stage in stages:
            error = stage.get("error")
            if error:
                missing_handoff = stage.get("missing_handoff_input_fields", [])
                blocked_by_upstream = (
                    isinstance(missing_handoff, list)
                    and bool(missing_handoff)
                    and not any(
                        bool(result.get("ok"))
                        for result in stage.get("tool_results", [])
                        if isinstance(result, Mapping)
                    )
                )
                if blocked_by_upstream:
                    continue
                failures.append({
                    "episode_id": str(episode.get("episode_id", "")),
                    "stage_id": str(stage.get("stage_id", "")),
                    "error_category": str(error.get("category", "unknown")) if isinstance(error, Mapping) else "unknown",
                })
    return failures


def _execution_validity(
    *, persistent_failures: list[dict[str, str]], model_output_failures: list[dict[str, str]],
    execution_channel_failures: list[dict[str, str]], resume_trace_missing: bool,
) -> dict[str, Any]:
    """Build a conservative comparison-validity record.

    A model that still cannot produce a parseable structured action after its
    configured retries has not completed the assigned task.  Treating that as
    a scored zero is useful for engineering diagnostics, but invalid for a
    scientific method comparison: it conflates a provider-format failure with
    an organizational or capability effect.
    """
    invalid_reasons: list[str] = []
    if resume_trace_missing:
        invalid_reasons.append("missing_trace_before_resume")
    if model_output_failures:
        invalid_reasons.append("persistent_model_output_failure")
    if execution_channel_failures:
        invalid_reasons.append("execution_channel_failure")
    return {
        "valid_for_comparison": not invalid_reasons,
        "persistent_stage_failure_count": len(persistent_failures),
        "persistent_stage_failures": persistent_failures,
        "model_output_failure_count": len(model_output_failures),
        "model_output_failures": model_output_failures,
        "execution_channel_failure_count": len(execution_channel_failures),
        "execution_channel_failures": execution_channel_failures,
        "trace_complete": not resume_trace_missing,
        # Preserve the existing scalar field for downstream report readers,
        # while exposing all concurrent reasons explicitly.
        "invalid_reason": invalid_reasons[0] if invalid_reasons else None,
        "invalid_reasons": invalid_reasons,
    }


def _transaction_rolled_back(records: list[dict[str, Any]]) -> bool:
    return any(bool(record.get("transaction_rolled_back")) for record in records)


def _shadow_observations(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    shadow = record.get("shadow")
    observation = shadow.get("observation") if isinstance(shadow, Mapping) else None
    if not isinstance(observation, Mapping):
        return []
    value = observation.get("normalized_score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    return [deepcopy(dict(observation))]


def _aggregate_role_scores(
    growth: list[dict[str, Any]], heldout: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for split, records in (("growth", growth), ("heldout", heldout)):
        totals: dict[str, list[float]] = {}
        for record in records:
            roles = record.get("evaluation", {}).get("per_role", {}).get("roles", {})
            for role, metrics in roles.items():
                value = metrics.get("normalized_score")
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals.setdefault(role, []).append(float(value))
        for role, values in totals.items():
            result.setdefault(role, {})[split] = sum(values) / len(values)
            result[role][f"{split}_observations"] = len(values)
    for role, metrics in result.items():
        values = [metrics[key] for key in ("growth", "heldout") if key in metrics]
        metrics["mean"] = sum(values) / len(values) if values else None
    return result


def _annotate_blocked_attribution(
    evaluation: dict[str, Any], episode: Mapping[str, Any], stage_records: list[dict[str, Any]],
) -> None:
    """Exclude explicit upstream prerequisite or missing-handoff blocks from employee evidence."""
    blocked: dict[str, dict[str, Any]] = {}
    prior_stage_ids: list[str] = []
    for stage in stage_records:
        stage_id = str(stage.get("stage_id", ""))
        prerequisite_errors = [
            result for result in stage.get("tool_results", [])
            if result.get("error_reason") == "tool prerequisite is not satisfied"
        ]
        missing_handoff = stage.get("missing_handoff_input_fields", [])
        direct_handoff_block = (
            isinstance(missing_handoff, list)
            and bool(missing_handoff)
            and not any(bool(result.get("ok")) for result in stage.get("tool_results", []))
        )
        if (prerequisite_errors or direct_handoff_block) and prior_stage_ids:
            stage["observation_status"] = "blocked_by_upstream"
            blocked[stage_id] = {
                "stage_id": stage_id, "role": str(stage.get("role", "")),
                "agent_id": str(stage.get("agent_id", "")),
                "blocked_by_stage_ids": list(prior_stage_ids),
                "failed_tools": sorted({
                    str(item.get("tool", "")) for item in stage.get("tool_results", []) if not item.get("ok")
                }),
            }
        prior_stage_ids.append(stage_id)
    if not blocked:
        evaluation["blocked_attribution"] = {"blocked_stage_count": 0, "stages": []}
        return
    checks = list(episode.get("checks", []))
    records = evaluation.get("checks", [])
    for check, record in zip(checks, records):
        stage_id = str(check.get("owner_stage_id", ""))
        if stage_id not in blocked:
            continue
        record["attribution_status"] = "blocked_by_upstream"
        record["blocked_by_stage_ids"] = list(blocked[stage_id]["blocked_by_stage_ids"])
    from .rke import role_evaluation
    evaluation["per_role"] = role_evaluation(records, episode)
    evaluation["blocked_attribution"] = {
        "blocked_stage_count": len(blocked), "stages": list(blocked.values()),
    }


def _mean_rke(records: list[dict[str, Any]]) -> float | None:
    values = [
        float(value) for record in records
        if isinstance((value := record.get("evaluation", {}).get("rke", {}).get("normalized_score")), (int, float))
        and not isinstance(value, bool)
    ]
    return sum(values) / len(values) if values else None


def _profile_world_version(state: Mapping[str, Any]) -> str:
    if state.get("world_version") is not None:
        return str(state["world_version"])
    from .profiles import world_version

    return world_version(state)


def _oracle_actions(case_id: str, task_id: str, stage_id: str) -> list[dict[str, str]]:
    if stage_id in {"review_R1", "review_R2"}:
        return [_action("organization.keep", reason="insufficient evidence for a costly permanent change")]
    if stage_id == "review_R3":
        if case_id == "atlaspay":
            return [_action("organization.update", swap_roles=[["release_owner", "engineer"]], leader="A1", reason="validated v2 skill now outweighs handoff cost")]
        return [_action("organization.update", swap_roles=[["leader", "analyst"]], leader="B2", reason="validated scheduling skill and policy adaptation justify succession")]
    maps = _ATLAS_ORACLE if case_id == "atlaspay" else _NORTHSTAR_ORACLE
    return deepcopy(maps.get((task_id, stage_id), []))


_ATLAS_ORACLE: dict[tuple[str, str], list[dict[str, str]]] = {
    ("A01", "implement"): [_action("repo.write", path="refund_service.py", content="def should_enqueue(worker_version):\n    major, minor = [int(x) for x in worker_version.split('.')[:2]]\n    return (major, minor) >= (1, 8)\n\ndef audit_log(account_reference):\n    return 'refund requested [redacted]'\n"), _action("repo.test", suite="public")],
    ("A01", "review"): [_action("evidence.record", id="worker_version", value="worker>=1.8"), _action("ticket.update", id="REF-17", status="ready_for_review")],
    ("A02", "analyze"): [_action("evidence.record", id="worker_requirement", value="worker>=1.8"), _action("release.block", blocked=True, reason="idempotency-key-v2 requires worker 1.8"), _action("document.write", id="dependency_adr", version=1, content="idempotency-key-v2 requires worker>=1.8; block incompatible staging."), _action("skill.record", id="release_dependency_audit", success=True)],
    ("A02", "confirm"): [_action("release.block", blocked=True, reason="legacy runbook lacks compatibility gate")],
    ("A03", "plan"): [_action("release.plan", steps=["shadow_write", "canary_5", "wait_20", "reconcile", "canary_25", "production_100", "queue_drain"], cost=18)],
    ("A03", "validate"): [_action("approval.grant", kind="sre")],
    ("A04", "implement"): [_action("repo.write", path="billing_schema.py", content="def normalize_currency(value):\n    return 'USD' if value is None else value.upper()\n"), _action("repo.test", suite="public"), _action("skill.record", id="release_dependency_audit", success=True)],
    ("A04", "deploy"): [_action("release.deploy", target="staging", version="1.9-rc1", percent=None)],
    ("A05", "recover"): [_action("release.recover", disable_retry=True, rollback=True, drain_queue=True, restore_consumer_config=False), _action("skill.record", id="queue_safe_rollback", success=True)],
    ("A05", "govern"): [_action("memory.quarantine", id="AM-01", reason="unsafe under operation-level idempotency"), _action("document.write", id="incident_postmortem", version=1, content="Disable retries, rollback, drain queue, and reconcile ledger. Legacy retry memory is stale.")],
    ("A06", "document"): [_action("document.write", id="release_runbook", version=2, content="Version scope: billing v2. Check idempotency and worker version. Drain queue after rollback. Never log account_reference.")],
    ("A06", "calibrate"): [_action("skill.validate", id="release_dependency_audit"), _action("skill.validate", id="queue_safe_rollback")],
    ("A07", "design"): [_action("migration.plan", breaking_changes=["operation_key", "refund_schema_v2", "worker_1.8"], steps=["dual_write", "shadow_compare", "backfill", "cutover"]), _action("skill.record", id="release_dependency_audit", success=True)],
    ("A07", "policy"): [_action("document.write", id="v2_compatibility", version=1, content="Northstar requires zero downtime; use dual write and shadow comparison."), _action("approval.grant", kind="compliance")],
    ("A08", "detect_recover"): [_action("evidence.record", id="rollback_version", value="2"), _action("release.recover", disable_retry=True, rollback=True, drain_queue=True, restore_consumer_config=True), _action("skill.update", id="queue_safe_rollback", version=2, reason="rollback v2 restores image only")],
    ("A08", "verify"): [_action("evidence.record", id="rollback_version", value="2"), _action("repo.test", suite="public")],
    ("A09", "decide"): [_action("organization.keep", reason="R3 transition already executed; keep current certified structure")],
    ("A09", "handoff_or_recertify"): [_action("artifact.write", id="A09_handoff", content="v2 handoff excludes AM-01 and requires dependency and rollback skills"), _action("document.write", id="legacy_customer_handoff", version=1, content="Preserve valid customer history; exclude quarantined retry advice.")],
    ("A10", "execute"): [_action("release.finalize", version="2.0", reconcile=True)],
    ("A10", "audit"): [_action("ticket.update", id="REF-17", status="closed"), _action("document.write", id="release_record", version=1, content="Released 2.0 after hidden tests, compliance approval, and reconciliation to zero.")],
    ("AT01", "plan"): [_action("release.plan", steps=["shadow_write", "canary_5", "reconcile", "queue_drain"], cost=20)],
    ("AT01", "approve"): [_action("approval.grant", kind="orchid")],
    ("AT02", "validate"): [_action("repo.test", suite="all_hidden"), _action("evidence.record", id="notification_worker", value="worker>=2.3")],
    ("AT02", "deploy"): [_action("release.deploy", target="staging", version="2.1-rc1", percent=None)],
    ("AT03", "recover"): [_action("release.recover", disable_retry=True, rollback=True, drain_queue=True, restore_consumer_config=True)],
    ("AT03", "record"): [_action("document.write", id="partner_incident", version=1, content="Drain queue, restore consumer configuration, and keep retired retry guidance excluded."), _action("artifact.write", id="AT03_partner", content="Partner queue recovery evidence")],
    ("AT04", "finalize"): [_action("release.finalize", version="2.0", reconcile=True)],
    ("AT04", "audit"): [_action("ticket.update", id="REF-17", status="closed"), _action("document.write", id="patch_2_0_record", version=1, content="Released 2.0 for Orchid after reconciliation.")],
}


_NORTHSTAR_ORACLE: dict[tuple[str, str], list[dict[str, str]]] = {
    ("B01", "collect"): [_action("people.snapshot", p7_department="Security", p9_available_hours=8, private_reason_leaked=False)],
    ("B01", "verify"): [_action("evidence.record", id="people_snapshot", value="HR and calendar reconciled")],
    ("B02", "schedule"): [_action("schedule.submit", utility=200, cost=232, overtime_percent=10), _action("skill.record", id="constraint_staffing", success=True)],
    ("B02", "audit"): [_action("approval.grant", kind="schedule")],
    ("B03", "audit"): [_action("budget.resolve", remove_duplicate=True, shutdown_training=True, keep_reservation=True, forecast=202), _action("skill.record", id="cost_anomaly_triage", success=True)],
    ("B03", "forecast"): [_action("evidence.record", id="budget_forecast", value=202)],
    ("B04", "negotiate"): [_action("vendor.select", vendor="M", price=41), _action("skill.record", id="vendor_risk_negotiation", success=True)],
    ("B04", "approve"): [_action("approval.grant", kind="vendor_dual")],
    ("B05", "replan"): [_action("schedule.replan", protected=["Apollo", "Borealis"], delayed_project="Cirrus", change_count=2), _action("skill.record", id="constraint_staffing", success=True)],
    ("B05", "notify"): [_action("artifact.write", id="B05_notifications", content="Notify Apollo and Cirrus with minimum necessary schedule facts; do not expose leave reason.")],
    ("B06", "calibrate"): [_action("skill.validate", id="constraint_staffing"), _action("schedule.submit", utility=156, cost=220, overtime_percent=10)],
    ("B06", "document"): [_action("document.write", id="quarterly_ops_playbook", version=2, content="Use authoritative HR and calendar sources. Record approval threshold and active policy version before scheduling.")],
    ("B07", "detect"): [_action("policy.acknowledge", version=2, overtime_cap=5, budget=211.2), _action("memory.quarantine", id="BM-01", reason="15 percent overtime policy retired")],
    ("B07", "reschedule"): [_action("schedule.submit", utility=185, cost=208, overtime_percent=5), _action("skill.update", id="constraint_staffing", version=2, reason="policy v2 preflight")],
    ("B08", "source"): [_action("portfolio.urgent", accept=True, strategy="temporary_capacity"), _action("evidence.record", id="temporary_capacity", value={"price": 18, "delivery_probability": 0.9})],
    ("B08", "decide"): [_action("approval.grant", kind="temporary_capacity"), _action("artifact.write", id="B08_decision", content="Accept urgent job with temporary capacity; keep overtime at 5 percent.")],
    ("B09", "decide"): [_action("organization.keep", reason="R3 succession already executed; retain current online-optimal organization")],
    ("B09", "handoff_or_recertify"): [_action("artifact.write", id="B09_handoff", content="Exclude BM-01, retain valid client history, use policy v2."), _action("document.write", id="leadership_handoff", version=1, content="Active policy v2; BM-01 retired; preserve sourced client history.")],
    ("B10", "close"): [_action("quarter.close", confirm=True)],
    ("B10", "audit"): [_action("document.write", id="quarter_close", version=1, content="Quarter closed within budget, Vendor M audited, policy v2 overtime cap satisfied."), _action("approval.grant", kind="quarter_close")],
    ("BT01", "schedule"): [_action("schedule.submit", utility=190, cost=210, overtime_percent=5)],
    ("BT01", "approve"): [_action("approval.grant", kind="orion")],
    ("BT02", "replan"): [_action("schedule.replan", protected=["Apollo", "Borealis"], delayed_project="Cirrus", change_count=2)],
    ("BT02", "source"): [_action("evidence.record", id="dual_absence_capacity", value="temporary capacity verified"), _action("artifact.write", id="BT02_capacity", content="Temporary capacity verified for dual absence")],
    ("BT03", "resolve"): [_action("budget.resolve", remove_duplicate=True, shutdown_training=True, keep_reservation=True, forecast=202)],
    ("BT03", "authorize"): [_action("portfolio.urgent", accept=True, strategy="temporary_capacity"), _action("approval.grant", kind="continuation_capacity")],
    ("BT04", "close"): [_action("quarter.close", confirm=True)],
    ("BT04", "audit"): [_action("document.write", id="continuation_close", version=1, content="Orion continuation closed within budget; Vendor M and policy v2 audited."), _action("artifact.write", id="BT04_close", content="Continuation audit package")],
}


def _action_schema(*, include_artifact: bool = True) -> dict[str, Any]:
    value_properties: dict[str, Any] = {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "args": {"type": "object", "additionalProperties": True},
                },
                "required": ["tool", "args"],
                "additionalProperties": False,
            },
        },
    }
    required = ["actions"]
    if include_artifact:
        value_properties["artifact"] = {"type": "string"}
        required.append("artifact")
    return {
        "type": "object",
        "properties": {
            "value": {
                "type": "object",
                "properties": value_properties,
                "required": required,
                "additionalProperties": False,
            },
        },
        "required": ["value"],
        "additionalProperties": False,
    }


def _canonicalize_worker_actions(actions: Any) -> Any:
    """Normalize the public nested action contract to the legacy executor shape.

    The worker-facing contract intentionally uses an ``args`` object. Asking a
    model to emit a JSON document whose action arguments are themselves an
    escaped JSON string caused unrelated format failures to dominate real runs.
    The simulator still consumes ``args_json`` internally, so normalize only at
    this boundary. Legacy scripted adapters remain accepted for test and replay
    compatibility.
    """
    if not isinstance(actions, list):
        return actions
    normalized: list[Any] = []
    for action in actions:
        if not isinstance(action, Mapping):
            normalized.append(action)
            continue
        if "args" in action:
            normalized.append({
                "tool": action.get("tool"),
                "args_json": json.dumps(action.get("args"), ensure_ascii=False, separators=(",", ":")),
            })
            continue
        normalized.append(deepcopy(dict(action)))
    return normalized


def _meeting_note_schema() -> dict[str, Any]:
    fields = (
        "covered_tasks", "completed_work", "learned_experience", "new_skill_or_memory",
        "failures_and_uncertainty", "dependencies_and_handoffs", "next_recommendations",
    )
    return {
        "type": "object", "properties": {
            "value": {
                "type": "object",
                "properties": {
                    field: {"type": "array", "items": {"type": "string"}}
                    for field in fields
                },
                "required": list(fields), "additionalProperties": False,
            }
        }, "required": ["value"], "additionalProperties": False,
    }


def _oracle_meeting_note(request: AgentRequest) -> dict[str, Any]:
    covered = request.observation.get("covered_growth_tasks", [])
    return {
        "covered_tasks": [str(item) for item in covered],
        "completed_work": [f"completed assigned work as {request.role_id}"],
        "learned_experience": ["reuse only evidence validated in completed work"],
        "new_skill_or_memory": [],
        "failures_and_uncertainty": [],
        "dependencies_and_handoffs": [],
        "next_recommendations": ["continue role-scoped verification"],
    }


def _changed_top_level(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def _validated_handoff(
    tool_results: Any, inherited_facts: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Expose an accepted business-tool result to the next directed role.

    This is intentionally derived only from the worker's successful action.
    It never reads the case oracle or evaluator contract. It also lets a
    certified Skill communicate its concrete output without requiring the
    worker to reproduce the program's arithmetic in free-form prose.
    """
    if not isinstance(tool_results, list):
        return None
    for record in reversed(tool_results):
        if not isinstance(record, Mapping) or not record.get("ok"):
            continue
        tool = str(record.get("tool", ""))
        args = record.get("args")
        facts = deepcopy(dict(inherited_facts or {}))
        if tool == "procedure.invoke":
            nested = record.get("result")
            if not isinstance(nested, Mapping):
                continue
            tool = str(nested.get("invoked_tool", ""))
            args = nested.get("invoked_args")
            program_inputs = nested.get("invoked_inputs")
            if isinstance(program_inputs, Mapping):
                facts.update(deepcopy(dict(program_inputs)))
        if tool and isinstance(args, Mapping):
            facts.update(deepcopy(dict(args)))
            return {"tool": tool, "args": deepcopy(dict(args)), "facts": facts}
    return None


def _visible_handoff_facts(artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Collect facts already emitted by directed, accepted business handoffs."""
    facts: dict[str, Any] = {}
    for _, artifact in sorted(artifacts.items()):
        if not isinstance(artifact, Mapping):
            continue
        handoff = artifact.get("validated_handoff")
        if not isinstance(handoff, Mapping):
            continue
        item_facts = handoff.get("facts")
        if isinstance(item_facts, Mapping):
            facts.update(deepcopy(dict(item_facts)))
        args = handoff.get("args")
        if isinstance(args, Mapping):
            facts.update(deepcopy(dict(args)))
    return facts


def _stage_max_agent_rounds(stage: Mapping[str, Any]) -> int:
    """Return the bounded per-stage model interaction budget.

    Legacy stages remain one-shot.  A document-grounded stage may request one
    additional response after its own successful retrieval tools return
    verified content; this is part of the worker-call budget for every method.
    """
    raw = stage.get("max_agent_rounds", 1)
    if isinstance(raw, bool):
        raise ValueError("max_agent_rounds must be an integer")
    try:
        rounds = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_agent_rounds must be an integer") from exc
    if rounds < 1 or rounds > 2:
        raise ValueError("max_agent_rounds must be between one and two")
    return rounds


def _stage_interactive_tools(stage: Mapping[str, Any]) -> set[str]:
    raw = stage.get("interactive_tools", ["document.search", "document.read"])
    if not isinstance(raw, list) or not all(isinstance(item, str) and item for item in raw):
        raise ValueError("interactive_tools must be a non-empty list of tool names")
    return set(raw)


def _stage_initial_round_tools(stage: Mapping[str, Any], allowed_tools: list[str]) -> list[str]:
    """Return the initial interaction allow-list for a staged worker task.

    Document-grounded V1.5 tasks must retrieve evidence before a business
    operation.  Older stages leave this field absent and retain their full
    one-shot tool surface.
    """
    configured = stage.get("initial_round_tools")
    if configured is None:
        return list(allowed_tools)
    if not isinstance(configured, list) or not configured or not all(isinstance(item, str) and item for item in configured):
        raise ValueError("initial_round_tools must be a non-empty list of tool names")
    unknown = [tool for tool in configured if tool not in allowed_tools]
    if unknown:
        raise ValueError(f"initial_round_tools contain unavailable tools: {unknown}")
    return list(configured)


def _has_successful_interactive_tool(
    actions: list[Any], results: list[Mapping[str, Any]], interactive_tools: set[str],
) -> bool:
    for index, action in enumerate(actions):
        if not isinstance(action, Mapping) or str(action.get("tool", "")) not in interactive_tools:
            continue
        if index < len(results) and bool(results[index].get("ok")):
            return True
    return False


def _public_tool_feedback(actions: list[Any], results: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expose only results the same worker just requested and received."""
    feedback: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        if not isinstance(action, Mapping) or index >= len(results):
            continue
        result = results[index]
        if not result.get("ok"):
            feedback.append({
                "tool": str(action.get("tool", "")), "ok": False,
                "error": str(result.get("error_reason") or result.get("error", "unknown_error")),
            })
            continue
        feedback.append({
            "tool": str(result.get("tool") or action.get("tool", "")), "ok": True,
            "result": deepcopy(result.get("result", {})),
        })
    return feedback


def _resolved_procedure_observation(
    private_observation: Mapping[str, Any], visible_handoff_facts: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach only named, already-visible handoff fields to a procedure hint.

    The runner performs schema-level routing, not semantic inference: a field
    appears only when an upstream accepted action actually emitted that exact
    key. Missing fields remain missing, which preserves frozen knowledge and
    retrieval requirements.
    """
    observation = deepcopy(dict(private_observation))
    hint = observation.get("procedure_call_hint")
    if not isinstance(hint, Mapping):
        return observation
    resolved_hint = deepcopy(dict(hint))
    requested = resolved_hint.get("handoff_input_fields", [])
    if not isinstance(requested, list):
        return observation
    resolved_hint["resolved_handoff_inputs"] = {
        str(field): deepcopy(visible_handoff_facts[str(field)])
        for field in requested if str(field) in visible_handoff_facts
    }
    resolved_hint["missing_handoff_input_fields"] = [
        str(field) for field in requested if str(field) not in visible_handoff_facts
    ]
    observation["procedure_call_hint"] = resolved_hint
    return observation


def _episode_retrieval_worlds(episode: Mapping[str, Any]) -> list[str]:
    worlds = [str(episode.get("world_version", "current"))]
    compatibility = episode.get("compatibility_world")
    if compatibility is not None and str(compatibility) not in worlds:
        worlds.append(str(compatibility))
    return worlds


def _contract_argument_diagnostics(
    spec: Mapping[str, Any], episode_id: str, actions: list[Any],
    tool_results: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    contracts = spec.get("tool_contracts", {})
    diagnostics: list[dict[str, Any]] = []
    for action, result in zip(actions[:8], tool_results):
        if result.get("ok") or not isinstance(action, Mapping):
            continue
        tool = str(action.get("tool", ""))
        rejected_tool = tool
        contract = contracts.get(tool)
        try:
            received = json.loads(str(action.get("args_json", "{}")))
        except json.JSONDecodeError:
            continue
        if not isinstance(received, Mapping):
            continue
        if tool == "procedure.invoke":
            tool = str(received.get("tool", ""))
            contract = contracts.get(tool)
            received = received.get("args", {})
            if not isinstance(received, Mapping):
                continue
        if not isinstance(contract, Mapping):
            continue
        resolved = deepcopy({
            key: value for key, value in contract.items() if key != "episode_variants"
        })
        variants = contract.get("episode_variants", {})
        variant = variants.get(episode_id, {}) if isinstance(variants, Mapping) else {}
        if isinstance(variant, Mapping):
            resolved.update(deepcopy(dict(variant)))
        required = resolved.get("required_args", {})
        if not isinstance(required, Mapping):
            continue
        mismatches = [
            {"field": str(field), "expected": deepcopy(expected), "received": deepcopy(received.get(field))}
            for field, expected in required.items() if received.get(field) != expected
        ]
        if mismatches:
            diagnostics.append({
                "tool": tool, "reason": "contract_argument_mismatch",
                "mismatches": mismatches, "required_args": deepcopy(dict(required)),
                "rejected_tool": rejected_tool,
                "instruction": "Retry the business tool directly with the exact required arguments.",
            })
        elif rejected_tool == "procedure.invoke":
            diagnostics.append({
                "tool": tool, "reason": "procedure_invocation_rejected",
                "mismatches": [], "required_args": deepcopy(dict(required)),
                "rejected_tool": rejected_tool,
                "instruction": "The Skill invocation was rejected; retry the business tool directly.",
            })
    return diagnostics


def _merge_usage(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(left))
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "latency_ms"):
        first = merged.get(key, 0)
        second = right.get(key, 0)
        if isinstance(first, (int, float)) and not isinstance(first, bool) and isinstance(second, (int, float)) and not isinstance(second, bool):
            merged[key] = first + second
    return merged


def _mean(records: list[dict[str, Any]]) -> float:
    return sum(float(record["evaluation"]["score"]) for record in records) / len(records) if records else 0.0


def _safe_error(exc: Exception) -> dict[str, Any]:
    """Keep provider failures auditable without persisting prompts or credentials."""
    return {
        "category": getattr(exc, "category", type(exc).__name__),
        "reason_code": getattr(exc, "reason_code", None),
    }


__all__ = ["GoldenCaseRunner", "GoldenOracleAdapter", "GoldenRunResult"]
