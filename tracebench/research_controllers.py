"""Controllers for the validity-first TRACEBench Research v1 comparison.

Every method receives the same worker tasks and the same bounded private
experience log.  Methods differ only in the controller-side intervention they
add: team workflow memory, executable Skill transfer, role alignment, or the
full TRACE-EVO policy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import json
import re
from typing import Any, Mapping

from .method_controllers import MethodAction, MethodController
from .research_protocol import RESEARCH_PROTOCOL_VERSION


RESEARCH_V1_METHODS = (
    "static_local_growth_v1",
    "shared_workflow_memory_v1",
    "skill_library_transfer_v1",
    "capability_only_role_alignment_v1",
    "trace_evo_v1",
)


class StaticLocalGrowthV1Controller(MethodController):
    """Fixed organization plus a bounded personal log grounded in real actions."""

    name = "static_local_growth_v1"
    allowed_rke_tools = frozenset({"memory.write"})
    review_enabled = False
    organization_changes = False

    def __init__(self) -> None:
        self._recent_feedback: list[dict[str, Any]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        spec["experimental_protocol"] = {
            "version": RESEARCH_PROTOCOL_VERSION,
            "environment_learning": False,
            "worker_rke_tools": False,
            "controller_feedback": "public-trajectory-v1",
            "communication_enforced": True,
            "equal_worker_call_budget": True,
        }
        super().configure_spec(spec)
        spec["method_profile"].update({
            "common_local_growth": True,
            "local_memory_limit": 2,
            "environment_authored_knowledge": False,
        })

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        feedback = deepcopy(dict(episode))
        self._recent_feedback.append(feedback)
        self._recent_feedback = self._recent_feedback[-8:]
        return self._local_growth_actions(feedback, state)

    def _local_growth_actions(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        actions: list[MethodAction] = []
        episode_id = str(feedback.get("episode_id", "unknown"))
        world = str(feedback.get("world_version", "current"))
        outcome = str(feedback.get("task_score_band", "unknown"))
        for stage in feedback.get("stages", []):
            if not isinstance(stage, Mapping):
                continue
            public_actions = [
                item for item in stage.get("actions", [])
                if isinstance(item, Mapping) and item.get("tool")
            ]
            if not public_actions:
                continue
            role = str(stage.get("role", ""))
            actor = str(stage.get("agent_id", ""))
            stage_id = str(stage.get("stage_id", "stage"))
            memory_id = f"RV1-local-{_safe(episode_id)}-{_safe(stage_id)}-{_safe(actor)}"
            if memory_id in state.get("memories", {}):
                continue
            content = _trajectory_text(feedback, stage)
            actions.append(MethodAction(
                "memory.write", {
                    "id": memory_id,
                    "type": "episodic" if outcome == "pass" else "negative",
                    "content": content,
                    "scope": "private", "target_roles": [role],
                    "world_version": world, "evidence_ids": [episode_id],
                    "confidence": 0.75 if outcome == "pass" else 0.55,
                }, actor, "record the same bounded, trajectory-grounded personal experience for every method",
            ))
        return actions

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any],
        knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        selected = deepcopy(dict(knowledge))
        memories = {
            identifier: item for identifier, item in selected.get("memories", {}).items()
            if _knowledge_matches_world(item, state)
        }
        local_candidates = sorted(
            ((identifier, item) for identifier, item in memories.items() if identifier.startswith("RV1-local-")),
            reverse=True,
        )
        local = _world_balanced_limit(local_candidates, state, limit=2)
        initial = [
            (identifier, item) for identifier, item in memories.items()
            if not identifier.startswith("RV1-")
        ][:2]
        selected["memories"] = {identifier: item for identifier, item in initial + local}
        selected["skills"] = {}
        return selected


class SharedWorkflowMemoryV1Controller(StaticLocalGrowthV1Controller):
    """Static team with organization-level workflows distilled from public traces."""

    name = "shared_workflow_memory_v1"

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = super().after_episode(**kwargs)
        feedback = kwargs["episode"]
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal <= 0 or ordinal % 4:
            return actions
        state = kwargs["state"]
        workflow_id = f"RV1-workflow-{_safe(str(feedback['episode_id']))}"
        if workflow_id in state.get("memories", {}):
            return actions
        leader = str(state["organization"]["leader"])
        content = _workflow_text(self._recent_feedback[-4:])
        actions.append(MethodAction(
            "memory.write", {
                "id": workflow_id, "type": "procedural", "content": content,
                "scope": "team", "target_roles": list(state["organization"]["roles"]),
                "world_version": str(feedback.get("world_version", "current")),
                "evidence_ids": [str(item.get("episode_id", "")) for item in self._recent_feedback[-4:]],
                "confidence": 0.7,
            }, leader, "distill four completed public trajectories into one bounded team workflow",
        ))
        return actions

    def select_knowledge(self, **kwargs: Any) -> dict[str, Any]:
        selected = super().select_knowledge(**kwargs)
        memories = kwargs["knowledge"].get("memories", {})
        workflows = sorted(
            (
                (identifier, deepcopy(item)) for identifier, item in memories.items()
                if identifier.startswith("RV1-workflow-")
                and _knowledge_matches_world(item, kwargs["state"])
            ),
            reverse=True,
        )[:6]
        selected["memories"].update(dict(workflows))
        return selected


class SkillLibraryTransferV1Controller(StaticLocalGrowthV1Controller):
    """Static organization with executable, verified, cross-employee Skills."""

    name = "skill_library_transfer_v1"
    allowed_rke_tools = frozenset({
        "memory.write", "skill.create", "skill.copy", "skill.recertify",
    })

    def __init__(self) -> None:
        super().__init__()
        self._pending_copies: dict[str, dict[str, str]] = {}

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = super().after_episode(**kwargs)
        feedback = kwargs["episode"]
        state = kwargs["state"]
        actions.extend(self._recertify_observed_copies(feedback, state))
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal <= 0 or ordinal % 4:
            return actions
        actions.extend(self._distill_skills(feedback, state, kwargs["employees"]))
        return actions

    def _distill_skills(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        occurrences: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in self._recent_feedback[-4:]:
            for stage in item.get("stages", []):
                if not isinstance(stage, Mapping):
                    continue
                for action in stage.get("actions", []):
                    if isinstance(action, Mapping) and action.get("ok") and action.get("tool") != "procedure.invoke":
                        occurrences[str(action["tool"])].append({
                            "role": str(stage.get("role", "")),
                            "agent_id": str(stage.get("agent_id", "")),
                            "args": deepcopy(dict(action.get("args", {}))),
                        })
        repeated = sorted(
            ((tool, records) for tool, records in occurrences.items() if len(records) >= 2),
            key=lambda item: (-len(item[1]), item[0]),
        )[:5]
        actions: list[MethodAction] = []
        for tool, records in repeated:
            skill_id = f"RV1-skill-{_safe(tool)}-{_safe(str(feedback['episode_id']))}"
            if skill_id in state.get("skills", {}):
                continue
            source = records[-1]["agent_id"]
            roles = sorted({record["role"] for record in records if record["role"]})
            invariant = _common_arguments([record["args"] for record in records])
            template = {"tool": tool, "required_args": invariant}
            actions.extend([
                MethodAction("skill.create", {
                    "id": skill_id,
                    "procedure": f"When the declared preconditions hold, invoke {tool} with the observed invariant arguments, then verify the business-state postcondition.",
                    "target_roles": roles, "preconditions": [f"world={feedback.get('world_version', 'current')}"],
                    "postconditions": ["business tool accepts the action", "independent state check remains satisfiable"],
                    "world_version": str(feedback.get("world_version", "current")),
                    "action_templates": [template],
                    "post_validator": {"kind": "business_state"},
                }, source, "create an executable Skill only after two successful public operations"),
                MethodAction("skill.recertify", {
                    "id": skill_id, "success": True, "evidence_id": str(feedback["episode_id"]),
                }, source, "certify the author from observed successful work"),
            ])
            receiver = _receiver_for_skill(source, roles, state, employees)
            if receiver is not None:
                copy_id = f"{skill_id}-copy-{_safe(receiver)}"
                actions.append(MethodAction(
                    "skill.copy", {"id": skill_id, "new_id": copy_id, "owner": receiver},
                    source, "copy the Skill without transferring certification",
                ))
                self._pending_copies[copy_id] = {"owner": receiver, "tool": tool}
        return actions

    def _recertify_observed_copies(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        observed = {
            (str(stage.get("agent_id", "")), str(action.get("tool", "")))
            for stage in feedback.get("stages", []) if isinstance(stage, Mapping)
            for action in stage.get("actions", []) if isinstance(action, Mapping) and action.get("ok")
        }
        actions: list[MethodAction] = []
        for skill_id, pending in list(self._pending_copies.items()):
            if (pending["owner"], pending["tool"]) not in observed or skill_id not in state.get("skills", {}):
                continue
            actions.append(MethodAction(
                "skill.recertify", {
                    "id": skill_id, "success": True, "evidence_id": str(feedback["episode_id"]),
                }, pending["owner"], "recertify the receiver only after matching real work succeeds",
            ))
            del self._pending_copies[skill_id]
        return actions

    def select_knowledge(self, **kwargs: Any) -> dict[str, Any]:
        selected = super().select_knowledge(**kwargs)
        skills = kwargs["knowledge"].get("skills", {})
        operational = sorted(
            (
                (identifier, deepcopy(item)) for identifier, item in skills.items()
                if identifier.startswith("RV1-skill-") and item.get("status") == "operational"
                and _knowledge_matches_world(item, kwargs["state"])
            ), reverse=True,
        )[:6]
        selected["skills"] = dict(operational)
        return selected


class CapabilityOnlyRoleAlignmentV1Controller(StaticLocalGrowthV1Controller):
    """Strong dynamic baseline: capability-based swaps without knowledge transfer."""

    name = "capability_only_role_alignment_v1"
    allowed_rke_tools = frozenset({"memory.write", "organization.assign"})
    review_enabled = True
    organization_changes = True

    def __init__(self) -> None:
        super().__init__()
        self._decisions: list[dict[str, Any]] = []

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        candidate = _best_single_swap(
            state, employees,
            score_fn=lambda role, employee: _capability_match(role, employee, history, state, employees),
        )
        leader = str(state["organization"]["leader"])
        if candidate is None or candidate["gain"] < 0.05:
            reason = f"Capability-only KEEP at {review_window}: no single swap clears the predefined 0.05 gain gate"
            self._decisions.append({"window": review_window, "action": "keep", "reason": reason})
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        role = str(candidate["role"])
        employee = str(candidate["employee"])
        reason = (
            f"Capability-only SWAP at {review_window}: public capability objective gain="
            f"{candidate['gain']:.3f}; no memory, Skill, or communication intervention"
        )
        self._decisions.append({"window": review_window, "action": "assign", **candidate})
        return [MethodAction(
            "organization.assign", {"role": role, "employee": employee, "reason": reason},
            leader, reason,
        )]

    def diagnostics(self) -> dict[str, Any]:
        return {"method": self.name, "decisions": deepcopy(self._decisions)}


class TraceEvoV1Controller(SkillLibraryTransferV1Controller):
    """Credit-guided joint evolution of roles, Skills, memory, and communication."""

    name = "trace_evo_v1"
    allowed_rke_tools = frozenset({
        "memory.write", "memory.copy", "skill.create", "skill.copy", "skill.recertify",
        "organization.handoff", "organization.assign", "communication.add_edge",
    })
    review_enabled = True
    organization_changes = True
    final_review_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self._active_trial: dict[str, Any] | None = None
        self._decisions: list[dict[str, Any]] = []
        self._credit_snapshots: list[dict[str, Any]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "trace_credit": "trace-credit-public-v1",
            "role_policy": "single-swap-probation-v1",
            "knowledge_handoff": "copy-then-recertify",
            "communication_policy": "public-bottleneck-edge-repair",
        })

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = super().after_episode(**kwargs)
        feedback = kwargs["episode"]
        state = kwargs["state"]
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal > 0 and ordinal % 4 == 0:
            workflow_id = f"RV1-evo-workflow-{_safe(str(feedback['episode_id']))}"
            if workflow_id not in state.get("memories", {}):
                actions.append(MethodAction(
                    "memory.write", {
                        "id": workflow_id, "type": "procedural",
                        "content": _workflow_text(self._recent_feedback[-4:]),
                        "scope": "team", "target_roles": list(state["organization"]["roles"]),
                        "world_version": str(feedback.get("world_version", "current")),
                        "evidence_ids": [str(item.get("episode_id", "")) for item in self._recent_feedback[-4:]],
                        "confidence": 0.7,
                    }, str(state["organization"]["leader"]),
                    "TRACE-EVO adds the same public workflow induction used by the strong memory baseline",
                ))
        return actions

    def select_knowledge(self, **kwargs: Any) -> dict[str, Any]:
        selected = super().select_knowledge(**kwargs)
        memories = kwargs["knowledge"].get("memories", {})
        workflows = sorted(
            (
                (identifier, deepcopy(item)) for identifier, item in memories.items()
                if identifier.startswith("RV1-evo-workflow-")
                and _knowledge_matches_world(item, kwargs["state"])
            ), reverse=True,
        )[:6]
        selected["memories"].update(dict(workflows))
        return selected

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .trace_credit import estimate_trace_credit

        credit = estimate_trace_credit(history)
        self._credit_snapshots.append(credit)
        leader = str(state["organization"]["leader"])
        communication_actions = self._communication_repairs(history, state, leader)
        actions = list(communication_actions)
        if self._active_trial is not None:
            trial_actions, decision = self._resolve_trial(review_window, history, state, leader)
            actions.extend(trial_actions)
            self._decisions.append(decision)
            if decision["action"] != "commit":
                return actions

        explicit_failures = _explicit_capability_failure_roles(history)
        if communication_actions and not explicit_failures:
            reason = f"TRACE-EVO DEFER at {review_window}: repair upstream observability before judging employee-role fit"
            actions.append(MethodAction("organization.keep", {"reason": reason}, leader, reason))
            self._decisions.append({"window": review_window, "action": "defer_for_communication", "reason": reason})
            return actions

        score_fn = lambda role, employee: _evo_match(role, employee, credit, state, employees)
        candidate = (
            _best_swap_for_role(explicit_failures[0], state, employees, score_fn=score_fn)
            if explicit_failures else
            _best_single_swap(state, employees, score_fn=score_fn)
        )
        if candidate is None or candidate["gain"] < 0.04:
            reason = f"TRACE-EVO KEEP at {review_window}: no joint role-credit gain clears 0.04"
            actions.append(MethodAction("organization.keep", {"reason": reason}, leader, reason))
            self._decisions.append({"window": review_window, "action": "keep", "reason": reason})
            return actions

        role = str(candidate["role"])
        incoming = str(candidate["employee"])
        incumbent = str(state["organization"]["roles"][role])
        handoff_actions, resources = self._handoff_actions(
            review_window, role, incumbent, incoming, state, leader,
        )
        actions.extend(handoff_actions)
        reason = (
            f"TRACE-EVO TRIAL at {review_window}: joint capability-credit-knowledge gain="
            f"{candidate['gain']:.3f}; use bounded handoff and validate on subsequent real work"
        )
        actions.append(MethodAction(
            "organization.assign", {"role": role, "employee": incoming, "reason": reason},
            leader, reason,
        ))
        self._active_trial = {
            "role": role, "incumbent": incumbent, "candidate": incoming,
            "started_after": len(history), "baseline": _public_role_employee_score(history, role, incumbent),
            "resources": resources,
        }
        self._decisions.append({
            "window": review_window, "action": "trial_assign", **candidate,
            "incumbent": incumbent, "resources": resources,
        })
        return actions

    def _handoff_actions(
        self, review_window: str, role: str, incumbent: str, incoming: str,
        state: Mapping[str, Any], leader: str,
    ) -> tuple[list[MethodAction], dict[str, list[str]]]:
        actions: list[MethodAction] = []
        memory_ids: list[str] = []
        skill_ids: list[str] = []
        relevant_memories = [
            (identifier, item) for identifier, item in sorted(state.get("memories", {}).items(), reverse=True)
            if item.get("owner") == incumbent and item.get("status") == "active"
            and (role in item.get("target_roles", []) or item.get("scope") == "private")
            and _knowledge_matches_world(item, state)
        ][:2]
        for identifier, _ in relevant_memories:
            new_id = f"RV1-handoff-{_safe(review_window)}-{_safe(identifier)}-{_safe(incoming)}"
            if new_id in state.get("memories", {}):
                continue
            actions.append(MethodAction(
                "memory.copy", {"id": identifier, "new_id": new_id, "owner": incoming, "scope": "private"},
                leader, "copy, rather than erase, the incumbent's grounded role experience",
            ))
            memory_ids.append(new_id)
        relevant_skills = [
            (identifier, item) for identifier, item in sorted(state.get("skills", {}).items(), reverse=True)
            if item.get("owner") == incumbent and item.get("status") == "operational"
            and role in item.get("target_roles", [])
            and _knowledge_matches_world(item, state)
        ][:1]
        for identifier, item in relevant_skills:
            new_id = f"RV1-handoff-{_safe(review_window)}-{_safe(identifier)}-{_safe(incoming)}"
            if new_id in state.get("skills", {}):
                continue
            actions.append(MethodAction(
                "skill.copy", {"id": identifier, "new_id": new_id, "owner": incoming},
                leader, "copy the executable Skill but withhold certification from the receiver",
            ))
            tool = str(item.get("action_templates", [{}])[0].get("tool", "")) if item.get("action_templates") else ""
            if tool:
                self._pending_copies[new_id] = {"owner": incoming, "tool": tool}
            skill_ids.append(new_id)
        actions.append(MethodAction(
            "organization.handoff", {
                "role": role, "from_employee": incumbent, "to_employee": incoming,
                "skill_ids": skill_ids, "memory_ids": memory_ids,
                "risks": ["copied Skill is unverified", "rollback if real-work validation fails"],
            }, leader, "create an auditable bounded role capsule before trial assignment",
        ))
        return actions, {"memories": memory_ids, "skills": skill_ids}

    def _resolve_trial(
        self, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], leader: str,
    ) -> tuple[list[MethodAction], dict[str, Any]]:
        trial = deepcopy(self._active_trial or {})
        recent = history[int(trial.get("started_after", 0)):]
        observations = _role_employee_observations(recent, str(trial["role"]), str(trial["candidate"]))
        baseline = float(trial.get("baseline", 0.0))
        self._active_trial = None
        if len(observations) >= 2 and sum(observations) / len(observations) >= max(0.60, baseline - 0.05):
            reason = f"TRACE-EVO COMMIT at {review_window}: {len(observations)} public real-work observations passed the trial gate"
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)], {
                "window": review_window, "action": "commit", "trial": trial,
                "observations": observations, "reason": reason,
            }
        reason = f"TRACE-EVO ROLLBACK at {review_window}: insufficient or weak public real-work validation"
        return [MethodAction(
            "organization.assign", {
                "role": str(trial["role"]), "employee": str(trial["incumbent"]), "reason": reason,
            }, leader, reason,
        )], {
            "window": review_window, "action": "rollback", "trial": trial,
            "observations": observations, "reason": reason,
        }

    def _communication_repairs(
        self, history: list[dict[str, Any]], state: Mapping[str, Any], leader: str,
    ) -> list[MethodAction]:
        missing: Counter[tuple[str, str]] = Counter()
        existing = {
            (str(edge.get("source_role")), str(edge.get("target_role")))
            for edge in state.get("communication", {}).get("edges", []) if isinstance(edge, Mapping)
        }
        for episode in history[-6:]:
            if episode.get("task_score_band") == "pass":
                continue
            stages = [item for item in episode.get("stages", []) if isinstance(item, Mapping)]
            for source, target in zip(stages, stages[1:]):
                pair = (str(source.get("role", "")), str(target.get("role", "")))
                if pair in existing or str(source.get("stage_id", "")) in target.get("visible_artifact_ids", []):
                    continue
                if source.get("stage_execution_valid"):
                    missing[pair] += 1
        if not missing:
            return []
        (source, target), count = missing.most_common(1)[0]
        if count < 2 or not source or not target:
            return []
        return [MethodAction(
            "communication.add_edge", {
                "source_role": source, "target_role": target, "channel": "evidence_packet",
                "reason": f"{count} public partial/failing tasks lacked this adjacent handoff",
            }, leader, "repair one repeatedly observed communication bottleneck",
        )]

    def diagnostics(self) -> dict[str, Any]:
        return {
            "method": self.name, "decisions": deepcopy(self._decisions),
            "credit_snapshot_count": len(self._credit_snapshots),
            "latest_credit": deepcopy(self._credit_snapshots[-1]) if self._credit_snapshots else None,
            "active_trial": deepcopy(self._active_trial),
        }


def _best_single_swap(
    state: Mapping[str, Any], employees: Mapping[str, Any], *, score_fn: Any,
) -> dict[str, Any] | None:
    roles = dict(state.get("organization", {}).get("roles", {}))
    if len(roles) < 2:
        return None
    current_score = sum(score_fn(role, str(employee)) for role, employee in roles.items())
    best: dict[str, Any] | None = None
    for left, right in combinations(sorted(roles), 2):
        candidate = dict(roles)
        candidate[left], candidate[right] = candidate[right], candidate[left]
        score = sum(score_fn(role, str(employee)) for role, employee in candidate.items())
        gain = score - current_score
        if best is None or gain > float(best["gain"]):
            best = {
                "role": left, "employee": str(candidate[left]),
                "swap_with_role": right, "gain": gain,
                "current_objective": current_score, "candidate_objective": score,
            }
    return best


def _best_swap_for_role(
    target_role: str, state: Mapping[str, Any], employees: Mapping[str, Any], *, score_fn: Any,
) -> dict[str, Any] | None:
    roles = dict(state.get("organization", {}).get("roles", {}))
    if target_role not in roles:
        return None
    current_score = sum(score_fn(role, str(employee)) for role, employee in roles.items())
    best: dict[str, Any] | None = None
    for source_role, employee in roles.items():
        if source_role == target_role:
            continue
        candidate = dict(roles)
        candidate[target_role], candidate[source_role] = candidate[source_role], candidate[target_role]
        score = sum(score_fn(role, str(actor)) for role, actor in candidate.items())
        gain = score - current_score
        if best is None or gain > float(best["gain"]):
            best = {
                "role": target_role, "employee": str(employee),
                "swap_with_role": source_role, "gain": gain,
                "current_objective": current_score, "candidate_objective": score,
            }
    return best


def _explicit_capability_failure_roles(history: list[dict[str, Any]]) -> list[str]:
    roles: list[str] = []
    for episode in history[-6:]:
        for stage in episode.get("stages", []):
            if not isinstance(stage, Mapping) or stage.get("observation_status") != "observed_no_action":
                continue
            summary = stage.get("public_summary", {})
            limitations = summary.get("limitations", []) if isinstance(summary, Mapping) else []
            if not any("fixed_model_capacity_below_role_demand" in str(item) for item in limitations):
                continue
            role = str(stage.get("role", ""))
            if role and role not in roles:
                roles.append(role)
    return roles


def _knowledge_matches_world(item: Mapping[str, Any], state: Mapping[str, Any]) -> bool:
    configured = state.get("_retrieval_world_versions")
    if isinstance(configured, list) and configured:
        allowed = {str(value) for value in configured}
    else:
        allowed = {str(state.get("world_version", "current"))}
    knowledge_world = str(item.get("world_version", "current"))
    return knowledge_world == "current" or knowledge_world in allowed


def _world_balanced_limit(
    candidates: list[tuple[str, Any]], state: Mapping[str, Any], *, limit: int,
) -> list[tuple[str, Any]]:
    """Retain recent evidence for each world required by a compatibility task."""
    selected: list[tuple[str, Any]] = []
    seen_worlds: set[str] = set()
    for candidate in candidates:
        world = str(candidate[1].get("world_version", "current"))
        if world in seen_worlds or not _knowledge_matches_world(candidate[1], state):
            continue
        selected.append(candidate)
        seen_worlds.add(world)
        if len(selected) >= limit:
            return selected
    for candidate in candidates:
        if candidate in selected or not _knowledge_matches_world(candidate[1], state):
            continue
        selected.append(candidate)
        if len(selected) >= limit:
            break
    return selected


def _capability_match(
    role: str, employee: str, history: list[dict[str, Any]],
    state: Mapping[str, Any], employees: Mapping[str, Any],
) -> float:
    demand = _role_demand(role, state)
    capacity = 1.0 if employees.get(employee, {}).get("model_tier") == "strong" else 0.58
    observations = _role_employee_observations(history, role, employee)
    observed = sum(observations) / len(observations) if observations else 0.5
    confidence = min(1.0, len(observations) / 4.0)
    return demand * (0.75 * capacity + 0.25 * (confidence * observed + (1.0 - confidence) * 0.5))


def _evo_match(
    role: str, employee: str, credit: Mapping[str, Any],
    state: Mapping[str, Any], employees: Mapping[str, Any],
) -> float:
    demand = _role_demand(role, state)
    capacity = 1.0 if employees.get(employee, {}).get("model_tier") == "strong" else 0.58
    profile = credit.get("agent_role", {}).get(employee, {}).get(role, {})
    evidence = float(profile.get("score", 0.5))
    confidence = float(profile.get("confidence", 0.0))
    # Existing role knowledge is transferable through the handoff transaction;
    # it must not lock a weak incumbent into a high-demand role. Public work
    # evidence only calibrates the fixed-capacity prior within a narrow band.
    evidence_adjustment = 0.04 * confidence * (evidence - 0.5)
    return demand * (0.96 * capacity + evidence_adjustment)


def _role_demand(role: str, state: Mapping[str, Any]) -> float:
    requirements = state.get("role_requirements", {}).get(role, {})
    value = requirements.get("capability_demand") if isinstance(requirements, Mapping) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.1, min(1.5, float(value)))
    archetype = state.get("role_cards", {}).get(role, {}).get("archetype")
    return {"reviewer": 1.15, "executor": 1.05, "specialist": 1.0, "planner": 0.9, "leader": 0.85}.get(str(archetype), 1.0)


def _role_employee_observations(
    history: list[dict[str, Any]], role: str, employee: str,
) -> list[float]:
    values: list[float] = []
    for episode in history:
        task = {"pass": 1.0, "partial": 0.45, "fail": 0.0}.get(str(episode.get("task_score_band", "fail")), 0.0)
        for stage in episode.get("stages", []):
            if not isinstance(stage, Mapping) or str(stage.get("role")) != role or str(stage.get("agent_id")) != employee:
                continue
            if stage.get("observation_status") == "blocked_by_upstream":
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            local = sum(bool(item.get("ok")) for item in actions) / len(actions) if actions else 0.0
            values.append(0.65 * local + 0.35 * task)
    return values


def _public_role_employee_score(history: list[dict[str, Any]], role: str, employee: str) -> float:
    values = _role_employee_observations(history, role, employee)
    return sum(values) / len(values) if values else 0.5


def _knowledge_readiness(role: str, employee: str, state: Mapping[str, Any]) -> float:
    memory_count = sum(
        item.get("status") == "active" and item.get("owner") == employee
        and (role in item.get("target_roles", []) or item.get("scope") == "team")
        for item in state.get("memories", {}).values()
    )
    skill_count = sum(
        item.get("status") == "operational" and item.get("owner") == employee
        and role in item.get("target_roles", [])
        for item in state.get("skills", {}).values()
    )
    return min(1.0, 0.25 * memory_count + 0.5 * skill_count)


def _trajectory_text(feedback: Mapping[str, Any], stage: Mapping[str, Any]) -> str:
    actions = [
        {"tool": item.get("tool"), "args": item.get("args"), "ok": item.get("ok")}
        for item in stage.get("actions", []) if isinstance(item, Mapping)
    ]
    return (
        f"Task {feedback.get('episode_id')} in world {feedback.get('world_version')}; "
        f"role={stage.get('role')}; public goal={feedback.get('public_goal')}; "
        f"task outcome={feedback.get('task_score_band')}; observed actions="
        f"{json.dumps(actions, ensure_ascii=False, sort_keys=True)}"
    )[-2400:]


def _workflow_text(records: list[dict[str, Any]]) -> str:
    latest_by_role: dict[str, dict[str, Any]] = {}
    task_outcomes = []
    for record in records:
        task_outcomes.append({
            "task": record.get("episode_id"), "outcome": record.get("task_score_band"),
        })
        for stage in record.get("stages", []):
            actions = [
                {"tool": str(action.get("tool")), "args": deepcopy(action.get("args", {}))}
                for action in stage.get("actions", [])
                if isinstance(action, Mapping) and action.get("ok")
            ]
            if actions:
                latest_by_role[str(stage.get("role", ""))] = {
                    "task": record.get("episode_id"), "role": stage.get("role"),
                    "actions": actions,
                }
    return (
        "Trigger: a related business task in the current world. "
        "Execute the following observed role/tool sequence; preserve failed paths as warnings; "
        "verify downstream business state before completion. Evidence="
        + json.dumps({
            "latest_successful_action_by_role": list(latest_by_role.values()),
            "task_outcomes": task_outcomes,
        }, ensure_ascii=False, sort_keys=True)
    )[-2400:]


def _common_arguments(arguments: list[dict[str, Any]]) -> dict[str, Any]:
    if not arguments:
        return {}
    common = deepcopy(arguments[0])
    for key in list(common):
        if any(key not in item or item[key] != common[key] for item in arguments[1:]):
            del common[key]
    return common


def _receiver_for_skill(
    source: str, target_roles: list[str], state: Mapping[str, Any], employees: Mapping[str, Any],
) -> str | None:
    roles = state.get("organization", {}).get("roles", {})
    candidates = [
        str(employee) for role, employee in roles.items()
        if str(employee) != source and (not target_roles or str(role) in target_roles)
    ]
    if not candidates:
        candidates = [str(employee) for employee in employees if str(employee) != source]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda employee: (
            employees.get(employee, {}).get("model_tier") == "strong", employee,
        ),
    )


def _ordinal(episode_id: str) -> int:
    match = re.search(r"(\d+)$", episode_id)
    return int(match.group(1)) if match else -1


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "unknown"


__all__ = [
    "CapabilityOnlyRoleAlignmentV1Controller", "RESEARCH_V1_METHODS",
    "SharedWorkflowMemoryV1Controller", "SkillLibraryTransferV1Controller",
    "StaticLocalGrowthV1Controller", "TraceEvoV1Controller",
]
