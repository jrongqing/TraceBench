"""Research v1.1 controllers with fixed identities and global role alignment.

The v1.1 family is intentionally separate from the historical v1 controllers:
it uses a no-confound protocol, a global permutation objective, and a two-task
trial window.  It never changes an employee's bound model tier.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import permutations
import json
import re
from typing import Any, Callable, Mapping

from .method_controllers import MethodAction, MethodController
from .research_protocol import RESEARCH_PROTOCOL_V11_VERSION
from .research_v11_programs import skill_program_for_tool
from .research_v11_profiles import role_profile_fit
from .trace_credit import estimate_trace_credit


RESEARCH_V11_METHODS = (
    "static_growth_v11",
    "shared_workflow_memory_v11",
    "skill_library_transfer_v11",
    "trace_evo_v11",
)


class StaticGrowthV11Controller(MethodController):
    """Static organization with exactly the same bounded personal experience."""

    name = "static_growth_v11"
    protocol_version = RESEARCH_PROTOCOL_V11_VERSION
    knowledge_prefix = "RV11"
    method_label = "v1.1"
    executable_skill_programs = True
    allowed_rke_tools = frozenset({"memory.write"})
    review_enabled = False
    organization_changes = False

    def __init__(self) -> None:
        self._recent_feedback: list[dict[str, Any]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        spec["experimental_protocol"] = {
            "version": self.protocol_version,
            "environment_learning": False,
            "worker_rke_tools": False,
            "controller_feedback": "public-trajectory-v1",
            "communication_enforced": True,
            "equal_worker_call_budget": True,
        }
        MethodController.configure_spec(self, spec)
        spec["method_profile"].update({
            "common_local_growth": True,
            "local_memory_limit": 2,
            "environment_authored_knowledge": False,
            "research_protocol": self.protocol_version,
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
            memory_id = f"{self.knowledge_prefix}-local-{_safe(episode_id)}-{_safe(stage_id)}-{_safe(actor)}"
            if memory_id in state.get("memories", {}):
                continue
            actions.append(MethodAction(
                "memory.write", {
                    "id": memory_id,
                    "type": "episodic" if outcome == "pass" else "negative",
                    "content": _trajectory_text(feedback, stage),
                    "scope": "private", "target_roles": [role], "world_version": world,
                    "evidence_ids": [episode_id], "confidence": 0.75 if outcome == "pass" else 0.55,
                }, actor, f"record bounded trajectory-grounded personal experience for every {self.method_label} method",
            ))
        return actions

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any], knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        memories = {
            identifier: deepcopy(item) for identifier, item in knowledge.get("memories", {}).items()
            if _knowledge_matches_world(item, state)
        }
        local = _world_balanced_limit(
            sorted(
                (
                    (identifier, item)
                    for identifier, item in memories.items()
                    if identifier.startswith(f"{self.knowledge_prefix}-local-")
                    and (not item.get("target_roles") or role in item.get("target_roles", []))
                ),
                reverse=True,
            ), state, limit=2,
        )
        initial = [
            (identifier, item) for identifier, item in sorted(memories.items())
            if not identifier.startswith(f"{self.knowledge_prefix}-")
        ][:2]
        foundation_skills = {
            identifier: deepcopy(item)
            for identifier, item in knowledge.get("skills", {}).items()
            if item.get("skill_kind") == "foundation_operator"
            and item.get("status") == "operational"
            and _knowledge_matches_world(item, state)
        }
        return {"memories": dict(initial + local), "skills": foundation_skills}


class SharedWorkflowMemoryV11Controller(StaticGrowthV11Controller):
    """Static team that shares only bounded workflow memory."""

    name = "shared_workflow_memory_v11"

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = super().after_episode(**kwargs)
        feedback = kwargs["episode"]
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal <= 0 or ordinal % 4:
            return actions
        state = kwargs["state"]
        workflow_id = f"{self.knowledge_prefix}-workflow-{_safe(str(feedback['episode_id']))}"
        if workflow_id in state.get("memories", {}):
            return actions
        leader = str(state["organization"]["leader"])
        actions.append(MethodAction(
            "memory.write", {
                "id": workflow_id, "type": "procedural", "content": _workflow_text(self._recent_feedback[-4:]),
                "scope": "team", "target_roles": list(state["organization"]["roles"]),
                "world_version": str(feedback.get("world_version", "current")),
                "evidence_ids": [str(item.get("episode_id", "")) for item in self._recent_feedback[-4:]],
                "confidence": 0.70,
            }, leader, "distill four public trajectories into one bounded team workflow",
        ))
        return actions

    def select_knowledge(self, **kwargs: Any) -> dict[str, Any]:
        selected = super().select_knowledge(**kwargs)
        workflows = sorted(
            (
                (identifier, deepcopy(item))
                for identifier, item in kwargs["knowledge"].get("memories", {}).items()
                if identifier.startswith(f"{self.knowledge_prefix}-workflow-")
                and _knowledge_matches_world(item, kwargs["state"])
            ), reverse=True,
        )[:6]
        selected["memories"].update(dict(workflows))
        return selected


class SkillLibraryTransferV11Controller(StaticGrowthV11Controller):
    """Static organization with verified, transferable procedure records."""

    name = "skill_library_transfer_v11"
    allowed_rke_tools = frozenset({"memory.write", "skill.create", "skill.copy", "skill.recertify"})

    def __init__(self) -> None:
        super().__init__()
        self._pending_copies: dict[str, dict[str, str]] = {}

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = super().after_episode(**kwargs)
        feedback = kwargs["episode"]
        state = kwargs["state"]
        actions.extend(self._recertify_observed_copies(feedback, state))
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal > 0 and ordinal % 4 == 0:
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
                            "role": str(stage.get("role", "")), "agent_id": str(stage.get("agent_id", "")),
                            "args": deepcopy(dict(action.get("args", {}))),
                        })
        repeated = sorted(
            ((tool, records) for tool, records in occurrences.items() if len(records) >= 2),
            key=lambda item: (-len(item[1]), item[0]),
        )[:5]
        actions: list[MethodAction] = []
        for tool, records in repeated:
            skill_id = f"{self.knowledge_prefix}-skill-{_safe(tool)}-{_safe(str(feedback['episode_id']))}"
            if skill_id in state.get("skills", {}):
                continue
            source = records[-1]["agent_id"]
            roles = sorted({record["role"] for record in records if record["role"]})
            invariant = _common_arguments([record["args"] for record in records])
            program = skill_program_for_tool(tool) if self.executable_skill_programs else None
            program_payload = (
                {
                    "program_id": program["program_id"],
                    "program_input_fields": program["input_fields"],
                    "action_templates": [{"tool": tool, "required_args": {}}],
                    "procedure": (
                        f"{program['procedure']} Invoke procedure.invoke with this Skill id and an inputs object "
                        f"containing exactly the named fields: {', '.join(program['input_fields'])}."
                    ),
                }
                if program is not None
                else {
                    "action_templates": [{"tool": tool, "required_args": invariant}],
                    "procedure": (
                        (
                            f"For {tool}, compare the visible candidate proposals against current evidence and the "
                            "validated handoff. Submit exactly one supported direct business-tool selection; never "
                            "invoke procedure.invoke."
                            if not self.executable_skill_programs
                            else f"For {tool}, read the current observation and visible handoff, recompute all variable fields, "
                            "invoke the declared business tool, then verify the business-state postcondition."
                        )
                    ),
                }
            )
            actions.extend([
                MethodAction("skill.create", {
                    "id": skill_id,
                    "target_roles": roles,
                    "preconditions": [f"world={feedback.get('world_version', 'current')}"],
                    "postconditions": ["business tool accepts the action", "downstream state remains satisfiable"],
                    "world_version": str(feedback.get("world_version", "current")),
                    "post_validator": {"kind": "business_state"},
                    **program_payload,
                }, source, "distill a Skill only after repeated successful public operations"),
                MethodAction("skill.recertify", {
                    "id": skill_id, "success": True, "evidence_id": str(feedback["episode_id"]),
                }, source, "certify the source from observed real work"),
            ])
            receiver = _receiver_for_skill(source, roles, state, employees)
            if receiver is not None:
                copy_id = f"{skill_id}-copy-{_safe(receiver)}"
                actions.append(MethodAction(
                    "skill.copy", {"id": skill_id, "new_id": copy_id, "owner": receiver}, source,
                    "copy the Skill while withholding receiver certification",
                ))
                self._pending_copies[copy_id] = {"owner": receiver, "tool": tool}
        return actions

    def _recertify_observed_copies(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        observed = _observed_business_tools(feedback, state)
        actions: list[MethodAction] = []
        for skill_id, pending in list(self._pending_copies.items()):
            if skill_id not in state.get("skills", {}) or (pending["owner"], pending["tool"]) not in observed:
                continue
            actions.append(MethodAction(
                "skill.recertify", {"id": skill_id, "success": True, "evidence_id": str(feedback["episode_id"])},
                pending["owner"], "recertify a receiver only after matching real work succeeds",
            ))
            del self._pending_copies[skill_id]
        return actions

    def select_knowledge(self, **kwargs: Any) -> dict[str, Any]:
        selected = super().select_knowledge(**kwargs)
        skills = sorted(
            (
                (identifier, deepcopy(item))
                for identifier, item in kwargs["knowledge"].get("skills", {}).items()
                if identifier.startswith(f"{self.knowledge_prefix}-skill-") and item.get("status") == "operational"
                and _knowledge_matches_world(item, kwargs["state"])
            ), reverse=True,
        )[:6]
        selected["skills"] = dict(skills)
        return selected


class TraceEvoV11Controller(SkillLibraryTransferV11Controller):
    """Capability-first global alignment plus verified role-knowledge handoff."""

    name = "trace_evo_v11"
    allowed_rke_tools = frozenset({
        "memory.write", "memory.copy", "skill.create", "skill.copy", "skill.recertify",
        "memory.supersede", "skill.retire", "organization.handoff", "organization.assign",
    })
    review_enabled = True
    organization_changes = True
    # R4 follows the final growth task. It cannot supply the two untouched
    # growth observations required to validate a new reallocation, so it must
    # never start one immediately before frozen work.
    final_review_enabled = False
    # The default protocol requires repeated direct failure before a weak role
    # can force a capacity-first trial. Later protocol revisions may expose a
    # narrowly scoped exception for a directly observed, high-propagation
    # breakdown; the V1.1 defaults intentionally preserve the original rule.
    priority_failure_rate_floor = 0.25
    priority_catastrophic_failure_rate_floor: float | None = None
    priority_catastrophic_propagation_floor: float | None = None
    # V1.1/V1.2 preserve a capacity-only priority gate. V1.3 may additionally
    # flag a strong but repeatedly failing employee when another strong
    # employee has a materially better fixed role profile.
    priority_profile_failure_rate_floor: float | None = None
    priority_profile_min_fit_gain = 0.0
    priority_protected_loss_budget = 0.0
    # A nonzero value requires a failure among the latest direct observations
    # before an old failure window may trigger a new trial.
    priority_recent_failure_window = 0
    require_priority_bottleneck_for_trial = False
    allowed_trial_cycle_sizes = frozenset({2, 3})
    # Later protocol revisions can make directly validated high-demand roles
    # immutable during a trial.  Keep the original soft-loss behavior as the
    # base-class default for backward-compatible research variants.
    hard_protect_stable_roles = False
    # A later protocol may treat a direct failure that blocks several
    # downstream stages as sufficient evidence to stop a trial immediately,
    # even when the moved roles have not yet collected two observations.
    catastrophic_trial_rollback = False
    catastrophic_trial_remedial_grace = False
    catastrophic_trial_min_blocked_downstream = 2
    rollback_root_remedial_skills = False
    post_rollback_global_reconfiguration = False
    post_rollback_global_min_changed = 4
    self_remedial_executable_skill_programs = False
    self_remedial_excluded_tools: frozenset[str] = frozenset()
    self_remedial_failure_rate_floor = 0.15
    self_remedial_downstream_floor = 0.50
    self_remedial_recent_failure_window = 2
    self_remedial_cascade_skill_limit = 1
    allow_registered_global_reconfiguration = False
    registered_global_min_distance = 4

    def __init__(self) -> None:
        super().__init__()
        self._active_trial: dict[str, Any] | None = None
        self._decisions: list[dict[str, Any]] = []
        self._credit_snapshots: list[dict[str, Any]] = []
        self._failed_trial_signatures: set[tuple[tuple[str, str], ...]] = set()
        self._catastrophic_rollback_roles: set[str] = set()

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "trace_credit": "trace-credit-public-v1",
            "role_policy": "capability-first-observed-impact-alignment-v1_1",
            "knowledge_handoff": "copy-then-recertify",
            "trial_window": "two-subsequent-real-tasks",
            "communication_policy": "fixed-common-graph-no-profile-confound",
        })

    def snapshot_state(self) -> dict[str, Any]:
        state = super().snapshot_state()
        state["_failed_trial_signatures"] = [
            [[role, employee] for role, employee in signature]
            for signature in sorted(self._failed_trial_signatures)
        ]
        state["_catastrophic_rollback_roles"] = sorted(self._catastrophic_rollback_roles)
        return state

    def restore_state(self, state: Mapping[str, Any]) -> None:
        restored = deepcopy(dict(state))
        raw_signatures = restored.get("_failed_trial_signatures", [])
        restored["_failed_trial_signatures"] = {
            tuple((str(role), str(employee)) for role, employee in signature)
            for signature in raw_signatures
            if isinstance(signature, list)
        }
        raw_roles = restored.get("_catastrophic_rollback_roles", [])
        restored["_catastrophic_rollback_roles"] = {
            str(role) for role in raw_roles if isinstance(role, str)
        }
        super().restore_state(restored)

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = super().after_episode(**kwargs)
        feedback = kwargs["episode"]
        state = kwargs["state"]
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal > 0 and ordinal % 4 == 0:
            workflow_id = f"{self.knowledge_prefix}-evo-workflow-{_safe(str(feedback['episode_id']))}"
            if workflow_id not in state.get("memories", {}):
                actions.append(MethodAction(
                    "memory.write", {
                        "id": workflow_id, "type": "procedural", "content": _workflow_text(self._recent_feedback[-4:]),
                        "scope": "team", "target_roles": list(state["organization"]["roles"]),
                        "world_version": str(feedback.get("world_version", "current")),
                        "evidence_ids": [str(item.get("episode_id", "")) for item in self._recent_feedback[-4:]],
                        "confidence": 0.70,
                    }, str(state["organization"]["leader"]), "add the same workflow induction to TRACE-EVO"),
                )
        actions.extend(self._maybe_finish_trial(feedback, state))
        return actions

    def select_knowledge(self, **kwargs: Any) -> dict[str, Any]:
        selected = super().select_knowledge(**kwargs)
        workflows = sorted(
            (
                (identifier, deepcopy(item))
                for identifier, item in kwargs["knowledge"].get("memories", {}).items()
                if identifier.startswith(f"{self.knowledge_prefix}-evo-workflow-")
                and _knowledge_matches_world(item, kwargs["state"])
            ), reverse=True,
        )[:6]
        selected["memories"].update(dict(workflows))
        return selected

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        leader = str(state["organization"]["leader"])
        if self._active_trial is not None:
            reason = f"TRACE-EVO {self.method_label} KEEP at {review_window}: trial still awaits two direct real-work observations"
            self._decisions.append({"window": review_window, "action": "keep_trial_open", "reason": reason})
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        if review_window == "R4":
            reason = (
                f"TRACE-EVO {self.method_label} KEEP at R4: do not start a new trial without two "
                "remaining growth tasks for validation"
            )
            self._decisions.append({"window": review_window, "action": "keep_no_validation_budget", "reason": reason})
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        credit = estimate_trace_credit(history)
        self._credit_snapshots.append(credit)
        plan = self._alignment_plan(history, state, employees, credit)
        if plan is None or float(plan["gain"]) < 0.025:
            reason = f"TRACE-EVO {self.method_label} KEEP at {review_window}: no capability-first global alignment gain clears 0.025"
            remedial_actions, remedial_detail = self._self_remedial_skill_actions(
                review_window, history, state,
            )
            action = "keep_self_remediation" if remedial_actions else "keep"
            self._decisions.append({
                "window": review_window, "action": action, "reason": reason,
                **({"self_remediation": remedial_detail} if remedial_detail else {}),
            })
            return [
                MethodAction("organization.keep", {"reason": reason}, leader, reason),
                *remedial_actions,
            ]

        current_roles = dict(state["organization"]["roles"])
        proposed_roles = dict(plan["proposed_assignment"])
        changed_roles = list(plan["changed_roles"])
        handoff, resources = self._handoff_actions(
            review_window, current_roles, proposed_roles, changed_roles, state, leader,
        )
        trial_kind = (
            "REGISTERED GLOBAL REALIGNMENT"
            if plan.get("registered_global_reconfiguration")
            else "SAFE CYCLE TRIAL"
        )
        reason = (
            f"TRACE-EVO {self.method_label} {trial_kind} at {review_window}: capability-profile objective gain="
            f"{float(plan['gain']):.3f}, target distance {plan['distance_before']}→{plan['distance_after']}; "
            f"roles={','.join(changed_roles)}"
        )
        actions = handoff + [
            MethodAction(
                "organization.assign", {"role": step["role"], "employee": step["employee"], "reason": reason},
                leader, reason,
            )
            for step in _assignment_steps(current_roles, proposed_roles)
        ]
        self._active_trial = {
            "started_after": len(history),
            "original_assignment": deepcopy(current_roles),
            "proposed_assignment": deepcopy(proposed_roles),
            "changed_roles": changed_roles,
            "baseline_by_role": {
                role: _public_role_employee_score(history, role, current_roles[role])
                for role in changed_roles
            },
            "validation_weights": {
                role: _role_validation_weight(role, history, state) for role in changed_roles
            },
            "observations_by_role": {role: [] for role in changed_roles},
            "resources": resources,
            "plan_detail": deepcopy(plan),
        }
        self._decisions.append({
            "window": review_window, "action": "trial_assign",
            "original_assignment": deepcopy(current_roles),
            "proposed_assignment": deepcopy(proposed_roles),
            "resources": resources, **deepcopy(plan),
        })
        return actions

    def _alignment_plan(
        self, history: list[dict[str, Any]], state: Mapping[str, Any],
        employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Build the registered alignment plan for this protocol revision."""
        return _global_alignment_plan(
            history, state, employees, credit,
            priority_failure_rate_floor=self.priority_failure_rate_floor,
            priority_catastrophic_failure_rate_floor=self.priority_catastrophic_failure_rate_floor,
            priority_catastrophic_propagation_floor=self.priority_catastrophic_propagation_floor,
            priority_profile_failure_rate_floor=self.priority_profile_failure_rate_floor,
            priority_profile_min_fit_gain=self.priority_profile_min_fit_gain,
            priority_protected_loss_budget=self.priority_protected_loss_budget,
            priority_recent_failure_window=self.priority_recent_failure_window,
            require_priority_bottleneck_for_trial=self.require_priority_bottleneck_for_trial,
            allowed_trial_cycle_sizes=self.allowed_trial_cycle_sizes,
            hard_protect_stable_roles=self.hard_protect_stable_roles,
            allow_registered_global_reconfiguration=self.allow_registered_global_reconfiguration,
            registered_global_min_distance=self.registered_global_min_distance,
            rejected_trial_signatures=self._failed_trial_signatures,
            post_rollback_global_reconfiguration=self.post_rollback_global_reconfiguration,
            post_rollback_global_roles=self._catastrophic_rollback_roles,
            post_rollback_global_min_changed=self.post_rollback_global_min_changed,
        )

    def _handoff_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str],
        state: Mapping[str, Any], leader: str,
    ) -> tuple[list[MethodAction], dict[str, dict[str, list[str]]]]:
        actions: list[MethodAction] = []
        resources: dict[str, dict[str, list[str]]] = {}
        for role in changed_roles:
            incumbent = str(current_roles[role])
            incoming = str(proposed_roles[role])
            memory_ids: list[str] = []
            skill_ids: list[str] = []
            memories = [
                (identifier, item) for identifier, item in sorted(state.get("memories", {}).items(), reverse=True)
                if not str(identifier).startswith(f"{self.knowledge_prefix}-continuity-")
                and item.get("owner") == incumbent and item.get("status") == "active"
                and (not item.get("target_roles", []) or role in item.get("target_roles", []))
                and _knowledge_matches_world(item, state)
            ][:2]
            for identifier, _ in memories:
                new_id = (
                    f"{self.knowledge_prefix}-handoff-{_safe(review_window)}-{_safe(role)}-"
                    f"{_safe(identifier)}-{_safe(incoming)}"
                )
                if new_id in state.get("memories", {}):
                    continue
                actions.append(MethodAction(
                    "memory.copy", {"id": identifier, "new_id": new_id, "owner": incoming, "scope": "private"},
                    leader, "copy grounded incumbent experience before a bounded global trial",
                ))
                memory_ids.append(new_id)
            skills = [
                (identifier, item) for identifier, item in sorted(state.get("skills", {}).items(), reverse=True)
                if item.get("owner") == incumbent and item.get("status") == "operational"
                and role in item.get("target_roles", []) and _knowledge_matches_world(item, state)
            ][:1]
            for identifier, item in skills:
                new_id = (
                    f"{self.knowledge_prefix}-handoff-{_safe(review_window)}-{_safe(role)}-"
                    f"{_safe(identifier)}-{_safe(incoming)}"
                )
                if new_id in state.get("skills", {}):
                    continue
                actions.append(MethodAction(
                    "skill.copy", {"id": identifier, "new_id": new_id, "owner": incoming}, leader,
                    (
                        "copy executable Skill but require receiver recertification"
                        if self.executable_skill_programs
                        else "copy verified operating guidance but require receiver recertification"
                    ),
                ))
                tool = str(item.get("action_templates", [{}])[0].get("tool", "")) if item.get("action_templates") else ""
                if tool:
                    self._pending_copies[new_id] = {"owner": incoming, "tool": tool}
                skill_ids.append(new_id)
            actions.append(MethodAction(
                "organization.handoff", {
                    "role": role, "from_employee": incumbent, "to_employee": incoming,
                    "skill_ids": skill_ids, "memory_ids": memory_ids,
                    "risks": ["receiver Skill remains unverified", "rollback after two weak direct observations"],
                }, leader, "create a role capsule before the global-alignment trial",
            ))
            resources[role] = {"memories": memory_ids, "skills": skill_ids}
        return actions, resources

    def _self_remedial_skill_actions(
        self, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any],
    ) -> tuple[list[MethodAction], dict[str, Any]]:
        """Create a role-local executable Skill when staffing should remain stable."""
        if not self.self_remedial_executable_skill_programs:
            return [], {}
        roles = state.get("organization", {}).get("roles", {})
        if not isinstance(roles, Mapping):
            return [], {}
        existing = state.get("skills", {})
        candidates: list[
            tuple[tuple[float, float, float, float, float], str, str, str, Mapping[str, Any], bool]
        ] = []
        for role in sorted(_observed_problem_roles(history)):
            employee = str(roles.get(role, ""))
            if not employee:
                continue
            tool = _latest_failed_tool_for_role(history, role, employee)
            program = skill_program_for_tool(tool) if tool else None
            if program is None:
                continue
            if _has_operational_program_skill(existing, owner=employee, role=role, tool=tool):
                continue
            if not _has_recent_direct_failure(role, history, self.self_remedial_recent_failure_window):
                continue
            failure_rate = _direct_failure_rate(role, history)
            reach = _direct_failure_downstream_reach(role, history)
            cascade_exception = (
                tool in self.self_remedial_excluded_tools
                and reach >= self.self_remedial_downstream_floor
            )
            if tool in self.self_remedial_excluded_tools and not cascade_exception:
                continue
            if (
                failure_rate < self.self_remedial_failure_rate_floor
                and reach < self.self_remedial_downstream_floor
            ):
                continue
            upstream_score = -_latest_direct_failure_stage_index(role, history)
            cascade_score = 1.0 if reach >= self.self_remedial_downstream_floor else 0.0
            candidates.append((
                (cascade_score, upstream_score, reach, _role_demand(role, state), failure_rate),
                role, employee, tool, program, cascade_exception,
            ))
        if not candidates:
            return [], {}
        primary = max(candidates)
        selected = [primary]
        if primary[0][0] > 0.0 and self.self_remedial_cascade_skill_limit > 1:
            ranked_cascade = sorted(
                (candidate for candidate in candidates if candidate[0][0] > 0.0),
                key=lambda candidate: candidate[0],
                reverse=True,
            )
            selected = ranked_cascade[: self.self_remedial_cascade_skill_limit]
        actions: list[MethodAction] = []
        created: list[dict[str, Any]] = []
        for _, role, employee, tool, program, cascade_exception in selected:
            skill_id = (
                f"{self.knowledge_prefix}-self-remedial-skill-{_safe(review_window)}-"
                f"{_safe(role)}-{_safe(tool)}-{_safe(employee)}"
            )
            if isinstance(existing, Mapping) and skill_id in existing:
                continue
            actions.extend([
                MethodAction("skill.create", {
                    "id": skill_id,
                    "target_roles": [role],
                    "preconditions": [f"world={state.get('world_version', 'current')}"],
                    "postconditions": [
                        "business tool accepts a current-evidence action",
                        "current role owner supplies every variable input from visible evidence",
                    ],
                    "world_version": str(state.get("world_version", "current")),
                    "post_validator": {"kind": "business_state"},
                    **_executable_program_skill_payload(tool, program),
                }, employee, "create an input-only self-remedial executable Skill for a stable role"),
                MethodAction("skill.recertify", {
                    "id": skill_id, "success": True, "evidence_id": f"{review_window}-self-remedial-skill",
                }, employee, "certify the current role owner to trial the public remedial Skill"),
            ])
            created.append({
                "role": role,
                "employee": employee,
                "tool": tool,
                "skill_id": skill_id,
                "failure_rate": _direct_failure_rate(role, history),
                "downstream_reach": _direct_failure_downstream_reach(role, history),
                "cascade_exception": cascade_exception,
            })
        if not actions:
            return [], {}
        primary_detail = created[0]
        return actions, {
            **primary_detail,
            "created_skills": created,
        }

    def _maybe_finish_trial(self, feedback: Mapping[str, Any], state: Mapping[str, Any]) -> list[MethodAction]:
        trial = self._active_trial
        if trial is None:
            return []
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal <= int(trial["started_after"]):
            return []
        catastrophic_breaks = self._trial_cascading_failures(feedback)
        if catastrophic_breaks:
            if self._should_continue_remedial_trial(trial, catastrophic_breaks):
                used = set(trial.get("remedial_grace_used", []))
                used.update(str(item.get("role", "")) for item in catastrophic_breaks)
                trial["remedial_grace_used"] = sorted(role for role in used if role)
                self._decisions.append({
                    "action": "continue_remedial_trial",
                    "trial": deepcopy(trial),
                    "catastrophic_breaks": catastrophic_breaks,
                    "reason": (
                        f"TRACE-EVO {self.method_label} CONTINUE remedial trial: first transferred-role "
                        "failure has a public-failure-derived handoff and still needs a second direct observation"
                    ),
                })
            else:
                leader = str(state["organization"]["leader"])
                reason = (
                    f"TRACE-EVO {self.method_label} CATASTROPHIC ROLLBACK: "
                    + "; ".join(
                        f"{item['role']} blocked {','.join(item['blocked_roles'])}"
                        for item in catastrophic_breaks
                    )
                )
                return self._rollback_trial(
                    trial=trial,
                    state=state,
                    leader=leader,
                    reason=reason,
                    decision_action="rollback_catastrophic",
                    extra={"catastrophic_breaks": catastrophic_breaks},
                    feedback=feedback,
                )
        for stage in feedback.get("stages", []):
            if not isinstance(stage, Mapping):
                continue
            role = str(stage.get("role"))
            proposed = trial["proposed_assignment"]
            if role not in trial["changed_roles"] or str(stage.get("agent_id")) != str(proposed[role]):
                continue
            if stage.get("observation_status") == "blocked_by_upstream":
                continue
            stage_actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            local = sum(bool(item.get("ok")) for item in stage_actions) / len(stage_actions) if stage_actions else 0.0
            task = {"pass": 1.0, "partial": 0.45, "fail": 0.0}.get(str(feedback.get("task_score_band", "fail")), 0.0)
            trial["observations_by_role"][role].append(0.65 * local + 0.35 * task)
        observations_by_role = trial["observations_by_role"]
        if any(len(observations_by_role[role]) < 2 for role in trial["changed_roles"]):
            return []
        self._active_trial = None
        leader = str(state["organization"]["leader"])
        per_role = {
            role: {
                "observations": list(observations_by_role[role][:2]),
                "mean": sum(observations_by_role[role][:2]) / 2.0,
                "baseline": float(trial["baseline_by_role"][role]),
            }
            for role in trial["changed_roles"]
        }
        weights = {
            role: max(0.01, float(trial["validation_weights"].get(role, 1.0)))
            for role in trial["changed_roles"]
        }
        total_weight = sum(weights.values())
        weighted_before = sum(weights[role] * per_role[role]["baseline"] for role in weights) / total_weight
        weighted_after = sum(weights[role] * per_role[role]["mean"] for role in weights) / total_weight
        high_threshold = max(weights.values()) * 0.80
        high_impact_roles = [role for role in weights if weights[role] >= high_threshold]
        high_impact_regressions = [
            role for role in high_impact_roles
            if per_role[role]["mean"] < max(0.25, per_role[role]["baseline"] - 0.15)
        ]
        high_impact_improvement = any(
            per_role[role]["mean"] >= per_role[role]["baseline"] + 0.10
            for role in high_impact_roles
        )
        monitored_roles = [
            role for role in weights
            if role not in high_impact_roles
            and per_role[role]["mean"] < per_role[role]["baseline"] - 0.10
        ]
        validation = {
            "weighted_before": weighted_before,
            "weighted_after": weighted_after,
            "high_impact_roles": high_impact_roles,
            "high_impact_regressions": high_impact_regressions,
            "high_impact_improvement": high_impact_improvement,
            "monitored_roles": monitored_roles,
        }
        # A bounded swap may deliberately trade a lower-impact support role
        # for a large recovery at a bottleneck role. Every role remains logged
        # and monitored, but only a high-impact regression or a materially
        # worse weighted outcome invalidates the whole trial.
        commit = (
            not high_impact_regressions
            and (weighted_after >= weighted_before - 0.08 or high_impact_improvement)
        )
        if commit:
            self._failed_trial_signatures.discard(_trial_signature(
                trial["proposed_assignment"], trial["changed_roles"],
            ))
            self._catastrophic_rollback_roles.difference_update(str(role) for role in trial["changed_roles"])
            monitoring = (
                "" if not monitored_roles
                else "; monitor lower-impact roles=" + ", ".join(monitored_roles)
            )
            reason = (
                f"TRACE-EVO {self.method_label} COMMIT after weighted two-task validation: "
                f"utility {weighted_before:.3f}->{weighted_after:.3f}; "
                + ", ".join(f"{role}={details['mean']:.3f}" for role, details in per_role.items())
                + monitoring
            )
            self._decisions.append({"action": "commit", "trial": deepcopy(trial), "per_role": per_role, "validation": validation, "reason": reason})
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        reason = (
            f"TRACE-EVO {self.method_label} ROLLBACK after weighted two-task validation: high-impact regressions="
            + ", ".join(high_impact_regressions or ["none"])
            + f"; utility {weighted_before:.3f}->{weighted_after:.3f}"
        )
        return self._rollback_trial(
            trial=trial,
            state=state,
            leader=leader,
            reason=reason,
            decision_action="rollback",
            extra={"per_role": per_role, "validation": validation},
        )

    def _trial_cascading_failures(self, feedback: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Return direct trial-stage failures that visibly break the workflow.

        A trial should not wait for every moved worker to collect two local
        observations after an observed production-chain break.  This uses only
        public action outcomes and downstream blocking statuses, never hidden
        evaluator checks or private task state.
        """
        if not self.catastrophic_trial_rollback:
            return []
        stages = [stage for stage in feedback.get("stages", []) if isinstance(stage, Mapping)]
        breaks: list[dict[str, Any]] = []
        for index, stage in enumerate(stages):
            if stage.get("observation_status") == "blocked_by_upstream":
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            direct_failure = (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            )
            if not direct_failure:
                continue
            blocked_roles = [
                str(later.get("role", ""))
                for later in stages[index + 1:]
                if later.get("observation_status") == "blocked_by_upstream"
            ]
            if len(blocked_roles) >= self.catastrophic_trial_min_blocked_downstream:
                breaks.append({
                    "role": str(stage.get("role", "")),
                    "blocked_roles": blocked_roles,
                    "episode_id": str(feedback.get("episode_id", "")),
                })
        return breaks

    def _should_continue_remedial_trial(
        self, trial: Mapping[str, Any], catastrophic_breaks: list[dict[str, Any]],
    ) -> bool:
        if not self.catastrophic_trial_remedial_grace:
            return False
        resources = trial.get("resources", {})
        if not isinstance(resources, Mapping):
            return False
        used = set(str(role) for role in trial.get("remedial_grace_used", []))
        for item in catastrophic_breaks:
            role = str(item.get("role", ""))
            if role not in trial.get("changed_roles", []) or role in used:
                return False
            resource = resources.get(role, {})
            if not isinstance(resource, Mapping):
                return False
            memory_ids = [str(identifier) for identifier in resource.get("memories", [])]
            if not any(f"{self.knowledge_prefix}-handoff-remedial-" in identifier for identifier in memory_ids):
                return False
        return True

    def _rollback_trial(
        self, *, trial: Mapping[str, Any], state: Mapping[str, Any], leader: str,
        reason: str, decision_action: str, extra: Mapping[str, Any] | None = None,
        feedback: Mapping[str, Any] | None = None,
    ) -> list[MethodAction]:
        """Restore roles and retire unvalidated handoff copies after a trial."""
        self._active_trial = None
        detail = {
            "action": decision_action,
            "trial": deepcopy(dict(trial)),
            "reason": reason,
            **deepcopy(dict(extra or {})),
        }
        self._decisions.append(detail)
        self._failed_trial_signatures.add(_trial_signature(
            trial["proposed_assignment"], trial["changed_roles"],
        ))
        for item in (extra or {}).get("catastrophic_breaks", []):
            if isinstance(item, Mapping) and item.get("role"):
                self._catastrophic_rollback_roles.add(str(item["role"]))
        cleanup = self._rollback_handoff_actions(trial, state, leader, reason)
        current_roles = dict(state["organization"]["roles"])
        role_restore = [
            MethodAction(
                "organization.assign", {"role": step["role"], "employee": step["employee"], "reason": reason},
                leader, reason,
            )
            for step in _assignment_steps(current_roles, trial["original_assignment"])
        ]
        remedial, remedial_detail = self._rollback_root_remedial_actions(
            trial=trial,
            state=state,
            feedback=feedback,
            catastrophic_breaks=(extra or {}).get("catastrophic_breaks", []),
        )
        if remedial_detail:
            detail["rollback_root_remedial"] = remedial_detail
        return cleanup + role_restore + remedial

    def _rollback_root_remedial_actions(
        self, *, trial: Mapping[str, Any], state: Mapping[str, Any],
        feedback: Mapping[str, Any] | None, catastrophic_breaks: Any,
    ) -> tuple[list[MethodAction], dict[str, Any]]:
        """Create public-evidence Skill fixes for external roots that caused a rollback."""
        if not self.rollback_root_remedial_skills or feedback is None:
            return [], {}
        if not isinstance(catastrophic_breaks, list):
            return [], {}
        changed_roles = {str(role) for role in trial.get("changed_roles", [])}
        root_roles = {
            str(item.get("role", ""))
            for item in catastrophic_breaks
            if isinstance(item, Mapping)
            and item.get("role")
            and str(item.get("role", "")) not in changed_roles
        }
        if not root_roles:
            return [], {}
        organization = state.get("organization", {})
        roles = organization.get("roles", {}) if isinstance(organization, Mapping) else {}
        if not isinstance(roles, Mapping):
            return [], {}
        filtered_roles = {
            role: str(roles[role])
            for role in sorted(root_roles)
            if role in roles
        }
        if not filtered_roles:
            return [], {}
        root_state = dict(state)
        root_state["organization"] = {**dict(organization), "roles": filtered_roles}
        review_window = f"{feedback.get('episode_id', 'rollback')}-rollback"
        return self._self_remedial_skill_actions(review_window, [dict(feedback)], root_state)

    def _rollback_handoff_actions(
        self, trial: Mapping[str, Any], state: Mapping[str, Any], leader: str,
        reason: str,
    ) -> list[MethodAction]:
        """Retire copied Skills and supersede copied memories on a rollback."""
        resources = trial.get("resources", {})
        if not isinstance(resources, Mapping):
            return []
        memories = state.get("memories", {})
        skills = state.get("skills", {})
        actions: list[MethodAction] = []
        for role in sorted(resources):
            resource = resources.get(role, {})
            if not isinstance(resource, Mapping):
                continue
            for identifier in resource.get("memories", []):
                memory_id = str(identifier)
                memory = memories.get(memory_id, {}) if isinstance(memories, Mapping) else {}
                parents = memory.get("parents", []) if isinstance(memory, Mapping) else []
                source_id = str(parents[0]) if isinstance(parents, list) and parents else ""
                if source_id and isinstance(memories, Mapping) and source_id in memories:
                    actions.append(MethodAction(
                        "memory.supersede", {
                            "id": memory_id, "replacement_id": source_id,
                            "reason": f"trial rollback: {reason}",
                        }, leader, "retire an unvalidated copied memory after trial rollback",
                    ))
            for identifier in resource.get("skills", []):
                skill_id = str(identifier)
                if isinstance(skills, Mapping) and skill_id in skills:
                    actions.append(MethodAction(
                        "skill.retire", {"id": skill_id, "reason": f"trial rollback: {reason}"},
                        leader, "retire an unvalidated copied Skill after trial rollback",
                    ))
        return actions

    def diagnostics(self) -> dict[str, Any]:
        return {
            "method": self.name, "decisions": deepcopy(self._decisions),
            "credit_snapshot_count": len(self._credit_snapshots),
            "latest_credit": deepcopy(self._credit_snapshots[-1]) if self._credit_snapshots else None,
            "active_trial": deepcopy(self._active_trial),
            "failed_trial_signatures": [
                [{"role": role, "employee": employee} for role, employee in signature]
                for signature in sorted(self._failed_trial_signatures)
            ],
            "catastrophic_rollback_roles": sorted(self._catastrophic_rollback_roles),
        }


def _global_alignment_plan(
    history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any], credit: Mapping[str, Any],
    *, priority_failure_rate_floor: float = 0.25,
    priority_catastrophic_failure_rate_floor: float | None = None,
    priority_catastrophic_propagation_floor: float | None = None,
    priority_profile_failure_rate_floor: float | None = None,
    priority_profile_min_fit_gain: float = 0.0,
    priority_protected_loss_budget: float = 0.0,
    priority_recent_failure_window: int = 0,
    require_priority_bottleneck_for_trial: bool = False,
    allowed_trial_cycle_sizes: frozenset[int] = frozenset({2, 3}),
    hard_protect_stable_roles: bool = False,
    allow_registered_global_reconfiguration: bool = False,
    registered_global_min_distance: int = 4,
    rejected_trial_signatures: set[tuple[tuple[str, str], ...]] | frozenset[tuple[tuple[str, str], ...]] = frozenset(),
    post_rollback_global_reconfiguration: bool = False,
    post_rollback_global_roles: set[str] | frozenset[str] = frozenset(),
    post_rollback_global_min_changed: int = 4,
    match_score_fn: Callable[[str, str, list[dict[str, Any]], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], float] | None = None,
    fixed_match_score_fn: Callable[[str, str, Mapping[str, Any], Mapping[str, Any]], float] | None = None,
) -> dict[str, Any] | None:
    """Return one evidence-gated, safe two- or three-role cycle.

    The global permutation remains a diagnostic optimum, but an entire
    five-role cycle creates too much incidental churn. A two-role swap can be
    equally harmful when it fixes a bottleneck by removing a strong, stable
    employee from another high-demand role. A bounded three-role cycle permits
    one lower-impact terminal role to serve as a buffer while protecting that
    stable role. Every candidate remains reversible and later reviews proceed
    only after direct evidence validates the prior cycle.
    """
    roles = dict(state.get("organization", {}).get("roles", {}))
    role_ids = sorted(roles)
    if len(role_ids) < 2:
        return None
    observed_problem_roles = _observed_problem_roles(history)
    # Fixed model and profile priors only rank alternatives once public work
    # has established that a role is a live problem. This prevents a perfect
    # global-fit team from being rearranged solely because a static objective
    # likes a different allocation.
    if not observed_problem_roles:
        return None
    priority_bottleneck = _priority_capability_bottleneck(
        roles, observed_problem_roles, history, state, employees,
        failure_rate_floor=priority_failure_rate_floor,
        catastrophic_failure_rate_floor=priority_catastrophic_failure_rate_floor,
        catastrophic_propagation_floor=priority_catastrophic_propagation_floor,
        profile_failure_rate_floor=priority_profile_failure_rate_floor,
        profile_min_fit_gain=priority_profile_min_fit_gain,
        recent_failure_window=priority_recent_failure_window,
    )
    if require_priority_bottleneck_for_trial and priority_bottleneck is None:
        return None
    agents = sorted(roles.values())
    match_score_fn = match_score_fn or _role_agent_match
    fixed_match_score_fn = fixed_match_score_fn or _fixed_role_agent_match
    score = lambda role, employee: match_score_fn(role, employee, history, state, employees, credit)
    current = sum(score(role, employee) for role, employee in roles.items())
    candidates = []
    for arrangement in permutations(agents):
        mapping = dict(zip(role_ids, arrangement))
        objective = sum(score(role, mapping[role]) for role in role_ids)
        candidates.append((objective, tuple(mapping[role] for role in role_ids), mapping))
    trajectory_target_objective, _, trajectory_target = max(
        candidates, key=lambda item: (item[0], item[1]),
    )
    reference = state.get("organization_alignment_reference", {})
    reference_assignment = reference.get("assignment", {}) if isinstance(reference, Mapping) else {}
    reference_is_valid = (
        isinstance(reference_assignment, Mapping)
        and set(reference_assignment) == set(role_ids)
        and {str(reference_assignment[role]) for role in role_ids} == set(agents)
    )
    reference_target = (
        {role: str(reference_assignment[role]) for role in role_ids}
        if reference_is_valid else {}
    )
    reference_initial_distance = (
        int(reference.get("initial_distance", 0))
        if isinstance(reference, Mapping) and isinstance(reference.get("initial_distance", 0), (int, float))
        else 0
    )
    registered_global_reconfiguration = (
        bool(allow_registered_global_reconfiguration)
        and reference_is_valid
        and str(reference.get("initialization_profile", "")) == "global_mismatch"
        and reference_initial_distance >= registered_global_min_distance
        and sum(roles[role] != reference_target[role] for role in role_ids) >= registered_global_min_distance
    )
    # The registered reference is a fixed personnel/role prior computed before
    # any work starts from declared role demand, fixed model tier, and fixed
    # employee profile.  A public failure authorizes this one global repair;
    # it must not be silently replaced by a trajectory score that is biased by
    # the very misplaced incumbents it is meant to correct.  Ordinary cases
    # retain the learned, local target and bounded two/three-role trials.
    if registered_global_reconfiguration:
        target = reference_target
        target_source = "registered_pre_stream_capability_reference"
        target_objective = sum(
            fixed_match_score_fn(role, target[role], state, employees)
            for role in role_ids
        )
    else:
        target = trajectory_target
        target_source = "trajectory_adjusted_alignment"
        target_objective = trajectory_target_objective
    distance_before = sum(roles[role] != target[role] for role in role_ids)
    if distance_before == 0:
        return None
    protected_roles = _protected_stable_roles(roles, observed_problem_roles, history, state)
    plans: list[dict[str, Any]] = []
    for _, _, proposed in candidates:
        changed_roles = [role for role in role_ids if proposed[role] != roles[role]]
        is_registered_global_plan = (
            registered_global_reconfiguration
            and len(changed_roles) >= registered_global_min_distance
            and proposed == target
        )
        is_post_rollback_global_plan = (
            bool(post_rollback_global_reconfiguration)
            and bool(set(post_rollback_global_roles) & set(changed_roles))
            and len(changed_roles) >= post_rollback_global_min_changed
            and proposed == target
        )
        # A role with direct, failure-free evidence at or above the median
        # public demand is not a disposable buffer.  V1.5 uses this hard gate
        # so a capability repair cannot silently trade away a working
        # high-impact role merely to complete a short permutation cycle.  A
        # post-rollback global trial is different: a prior real trial already
        # proved that the local cycle stranded another cascading bottleneck,
        # and the resulting organization remains reversible under validation.
        if (
            hard_protect_stable_roles
            and not is_registered_global_plan
            and not is_post_rollback_global_plan
            and any(role in protected_roles for role in changed_roles)
        ):
            continue
        if (
            len(changed_roles) not in allowed_trial_cycle_sizes
            and not is_registered_global_plan
            and not is_post_rollback_global_plan
        ):
            continue
        if _trial_signature(proposed, changed_roles) in rejected_trial_signatures:
            continue
        candidate_distance_after = sum(proposed[role] != target[role] for role in role_ids)
        # A capability-first alignment trial must be an actual move toward the
        # independently computed global target. Without this condition a
        # locally attractive side-cycle can consume handoff budget while
        # leaving every role equally far from the target assignment.
        if candidate_distance_after >= distance_before:
            continue
        # If a weak employee has repeatedly failed at the highest-impact
        # observed bottleneck, a trial that merely moves another weak employee
        # into that role is not capability-first. It consumes transition cost
        # without supplying the missing model capacity. This condition is role
        # agnostic: it can select a leader, reviewer, operator, or specialist.
        priority_bottleneck_qualification = "not_applicable"
        if priority_bottleneck is not None:
            # A plan that leaves the identified bottleneck untouched can pass
            # the old strong-incumbent check trivially, then spend transition
            # budget on an unrelated role. Capability-first trials must make
            # a concrete repair at the priority role itself.
            if priority_bottleneck not in changed_roles:
                continue
            priority_target = str(proposed[priority_bottleneck])
            priority_is_strong = str(employees.get(priority_target, {}).get("model_tier")) == "strong"
            priority_profile_gain = (
                _role_profile_fit(priority_bottleneck, priority_target, state, employees)
                - _role_profile_fit(priority_bottleneck, str(roles[priority_bottleneck]), state, employees)
            )
            # A normal local repair supplies missing model capacity.  A single
            # predefined full realignment may instead put a Lite employee
            # into the observed role when that employee has a material,
            # declared role-profile advantage and the global fixed prior chose
            # the same destination.  This is necessary for operational roles
            # where profile fit, not raw tier, is the primary differentiator.
            priority_profile_override = (
                is_registered_global_plan
                and priority_profile_gain >= priority_profile_min_fit_gain
            )
            if not priority_is_strong and not priority_profile_override:
                continue
            priority_bottleneck_qualification = (
                "strong_capacity" if priority_is_strong else "registered_material_profile_gain"
            )
        objective = sum(score(role, proposed[role]) for role in role_ids)
        trajectory_gain = objective - current
        registered_prior_current = sum(
            fixed_match_score_fn(role, roles[role], state, employees)
            for role in role_ids
        )
        registered_prior_candidate = sum(
            fixed_match_score_fn(role, proposed[role], state, employees)
            for role in role_ids
        )
        registered_prior_gain = registered_prior_candidate - registered_prior_current
        decision_gain = registered_prior_gain if is_registered_global_plan else trajectory_gain
        if decision_gain <= 0:
            continue
        trajectory_per_role_gain = {
            role: score(role, proposed[role]) - score(role, roles[role])
            for role in changed_roles
        }
        fixed_per_role_gain = {
            role: (
                fixed_match_score_fn(role, proposed[role], state, employees)
                - fixed_match_score_fn(role, roles[role], state, employees)
            )
            for role in changed_roles
        }
        per_role_gain = fixed_per_role_gain if is_registered_global_plan else trajectory_per_role_gain
        affected_problem_roles = set(changed_roles) & observed_problem_roles
        if not affected_problem_roles or not any(per_role_gain[role] > 0.02 for role in affected_problem_roles):
            continue
        protected_losses = {
            role: -per_role_gain[role]
            for role in changed_roles
            if role in protected_roles and per_role_gain[role] < -0.10
        }
        # A directly validated, high-demand role is not a fungible buffer for
        # an upstream repair.  A cascading bottleneck may justify changing an
        # *unobserved* role as part of a reversible trial, but it must not
        # silently cannibalize a role for which the public trace already shows
        # reliable execution.
        protected_weighted_loss = sum(
            protected_losses[role] * _role_validation_weight(role, history, state)
            for role in protected_losses
        )
        priority_weighted_gain = (
            max(0.0, per_role_gain.get(priority_bottleneck, 0.0))
            * _role_validation_weight(priority_bottleneck, history, state)
            if priority_bottleneck is not None else 0.0
        )
        # A V1.3 catastrophic upstream repair may temporarily move capacity
        # away from a directly stable role, but only when the *weighted* gain
        # at the verified bottleneck pays for that loss and the incoming worker
        # is strong (enforced above). The default budget is zero, preserving
        # V1.1/V1.2's strict protection rule.
        priority_override_protected_loss = (
            bool(protected_losses)
            and priority_bottleneck is not None
            and priority_protected_loss_budget > 0.0
            and priority_weighted_gain >= protected_weighted_loss * priority_protected_loss_budget
        )
        if (
            protected_losses
            and not priority_override_protected_loss
            and not is_registered_global_plan
            and not is_post_rollback_global_plan
        ):
            continue
        bottleneck_gain = sum(
            max(0.0, per_role_gain[role]) * _role_validation_weight(role, history, state)
            for role in affected_problem_roles
        )
        handoff_risk = sum(
            max(0.0, -per_role_gain[role]) * _role_validation_weight(role, history, state)
            for role in changed_roles
        )
        plans.append({
            "changed_roles": changed_roles,
            "cycle_size": len(changed_roles),
            "gain": decision_gain,
            "trajectory_gain": trajectory_gain,
            "registered_prior_gain": registered_prior_gain,
            "bottleneck_gain": bottleneck_gain,
            "handoff_risk": handoff_risk,
            "protected_roles": sorted(protected_roles),
            "protected_losses": protected_losses,
            "priority_override_protected_loss": priority_override_protected_loss,
            "priority_weighted_gain": priority_weighted_gain,
            "protected_weighted_loss": protected_weighted_loss,
            "per_role_objective_delta": per_role_gain,
            "trajectory_per_role_objective_delta": trajectory_per_role_gain,
            "registered_prior_per_role_delta": fixed_per_role_gain,
            "current_objective": current,
            "candidate_objective": objective,
            "global_target_objective": target_objective,
            "target_source": target_source,
            "trajectory_target_assignment": deepcopy(trajectory_target),
            "target_assignment": deepcopy(target),
            "proposed_assignment": proposed,
            "distance_before": distance_before,
            "distance_after": candidate_distance_after,
            "alignment_progress": distance_before - candidate_distance_after,
            "observed_problem_roles": sorted(observed_problem_roles),
            "priority_capability_bottleneck": priority_bottleneck,
            "priority_bottleneck_qualification": priority_bottleneck_qualification,
            "registered_global_reconfiguration": is_registered_global_plan,
            "post_rollback_global_reconfiguration": is_post_rollback_global_plan,
        })
    return max(
        plans,
        key=lambda item: (
            int(item["alignment_progress"]),
            float(item["bottleneck_gain"]),
            float(item["gain"]),
            -int(item["cycle_size"]),
            -float(item["handoff_risk"]),
            tuple(item["changed_roles"]),
        ),
        default=None,
    )


def _observed_problem_roles(history: list[dict[str, Any]]) -> set[str]:
    """Return roles with direct public evidence of a failed work attempt."""
    problems: set[str] = set()
    for episode in history[-8:]:
        for stage in episode.get("stages", []):
            if not isinstance(stage, Mapping) or stage.get("observation_status") == "blocked_by_upstream":
                continue
            role = str(stage.get("role", ""))
            if not role:
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            direct_failure = (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            )
            if direct_failure:
                problems.add(role)
    return problems


def _latest_failed_tool_for_role(history: list[dict[str, Any]], role: str, employee: str) -> str | None:
    for episode in reversed(history[-8:]):
        for stage in reversed(list(episode.get("stages", []))):
            if not isinstance(stage, Mapping):
                continue
            if str(stage.get("role", "")) != role or str(stage.get("agent_id", "")) != employee:
                continue
            if stage.get("observation_status") == "blocked_by_upstream":
                continue
            for action in reversed(list(stage.get("actions", []))):
                if (
                    isinstance(action, Mapping)
                    and action.get("tool")
                    and action.get("tool") != "procedure.invoke"
                    and not bool(action.get("ok"))
                ):
                    return str(action["tool"])
    return None


def _has_operational_program_skill(
    skills: Any, *, owner: str, role: str, tool: str,
) -> bool:
    if not isinstance(skills, Mapping):
        return False
    for skill in skills.values():
        if not isinstance(skill, Mapping):
            continue
        if str(skill.get("owner", "")) != owner or skill.get("status") != "operational":
            continue
        if not skill.get("program_id"):
            continue
        target_roles = [str(item) for item in skill.get("target_roles", [])]
        if target_roles and role not in target_roles:
            continue
        templates = skill.get("action_templates", [])
        if any(isinstance(template, Mapping) and str(template.get("tool", "")) == tool for template in templates):
            return True
    return False


def _executable_program_skill_payload(tool: str, program: Mapping[str, Any]) -> dict[str, Any]:
    fields = [str(field) for field in program.get("input_fields", [])]
    return {
        "program_id": str(program["program_id"]),
        "program_input_fields": fields,
        "action_templates": [{"tool": tool, "required_args": {}}],
        "procedure": (
            f"{program['procedure']} Invoke procedure.invoke with this Skill id and an inputs object "
            f"containing the current visible fields: {', '.join(fields)}. "
            "For optional predecessor_checkpoint, include it only when a verified visible continuity memory "
            "for the required predecessor is available. The program cannot read hidden evaluator state."
        ),
    }


def _priority_capability_bottleneck(
    roles: Mapping[str, str], observed_problem_roles: set[str], history: list[dict[str, Any]],
    state: Mapping[str, Any], employees: Mapping[str, Any], *,
    failure_rate_floor: float = 0.25,
    catastrophic_failure_rate_floor: float | None = None,
    catastrophic_propagation_floor: float | None = None,
    profile_failure_rate_floor: float | None = None,
    profile_min_fit_gain: float = 0.0,
    recent_failure_window: int = 0,
) -> str | None:
    """Return a repeatedly failing role that needs better capacity or profile fit.

    This is deliberately based on direct public failures and learned causal
    impact, not on a fixed leader preference or a hidden task score. In V1.3
    a strong incumbent is considered only when public failures coincide with a
    predefined, material profile advantage for another strong employee.
    """
    candidates: list[tuple[tuple[float, float, float, float], str]] = []
    for role in sorted(observed_problem_roles):
        incumbent = str(roles.get(role, ""))
        failure_rate = _direct_failure_rate(role, history)
        propagation_impact = _direct_failure_propagation(role, history)
        downstream_reach = _direct_failure_downstream_reach(role, history)
        repeatedly_failed = failure_rate >= failure_rate_floor
        catastrophic_failure = (
            catastrophic_failure_rate_floor is not None
            and catastrophic_propagation_floor is not None
            and failure_rate >= catastrophic_failure_rate_floor
            and downstream_reach >= catastrophic_propagation_floor
        )
        current_is_weak = str(employees.get(incumbent, {}).get("model_tier")) != "strong"
        current_profile = _role_profile_fit(role, incumbent, state, employees)
        best_strong_profile = max(
            (
                _role_profile_fit(role, str(employee), state, employees)
                for employee, attributes in employees.items()
                if str(attributes.get("model_tier")) == "strong"
            ),
            default=current_profile,
        )
        strong_profile_mismatch = (
            not current_is_weak
            and profile_failure_rate_floor is not None
            and failure_rate >= profile_failure_rate_floor
            and best_strong_profile >= current_profile + profile_min_fit_gain
        )
        if not current_is_weak and not strong_profile_mismatch:
            continue
        if not repeatedly_failed and not catastrophic_failure and not strong_profile_mismatch:
            continue
        if recent_failure_window > 0 and not _has_recent_direct_failure(
            role, history, recent_failure_window,
        ):
            continue
        # Rank a genuine upstream cascade above a repeated terminal-role miss.
        # ``_direct_failure_propagation`` also contains failure frequency, so
        # it cannot by itself distinguish a chain-ending reviewer error from
        # an upstream break that blocked the organization. The priority class
        # uses the separate observed downstream reach; the remaining terms
        # resolve ties without relying on a leader label or hidden score.
        demand_adjustment = 0.5 + 0.5 * _role_demand(role, state)
        priority_class = (
            2.0 if current_is_weak and catastrophic_failure
            else 1.0 if current_is_weak and repeatedly_failed
            else 0.0
        )
        candidates.append((
            (
                priority_class,
                downstream_reach * demand_adjustment,
                propagation_impact * demand_adjustment,
                failure_rate * demand_adjustment,
            ),
            role,
        ))
    return max(candidates, default=((0.0, 0.0, 0.0, 0.0), ""))[1] or None


def _has_recent_direct_failure(role: str, history: list[dict[str, Any]], window: int) -> bool:
    """Return whether a role failed within its latest direct observations."""
    if window <= 0:
        return True
    outcomes: list[bool] = []
    for episode in history[-8:]:
        for stage in episode.get("stages", []):
            if not isinstance(stage, Mapping):
                continue
            if str(stage.get("role", "")) != role or stage.get("observation_status") == "blocked_by_upstream":
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            failed = (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            )
            outcomes.append(failed)
    return any(outcomes[-window:])


def _latest_direct_failure_stage_index(role: str, history: list[dict[str, Any]]) -> int:
    """Return the latest direct-failure stage index, with upstream stages smaller."""
    for episode in reversed(history[-8:]):
        stages = [stage for stage in episode.get("stages", []) if isinstance(stage, Mapping)]
        for index, stage in reversed(list(enumerate(stages))):
            if str(stage.get("role", "")) != role or stage.get("observation_status") == "blocked_by_upstream":
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            failed = (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            )
            if failed:
                return index
    return 999


def _direct_failure_rate(role: str, history: list[dict[str, Any]]) -> float:
    observed = 0
    failed = 0
    for episode in history[-8:]:
        for stage in episode.get("stages", []):
            if not isinstance(stage, Mapping) or str(stage.get("role")) != role:
                continue
            if stage.get("observation_status") == "blocked_by_upstream":
                continue
            observed += 1
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            if (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            ):
                failed += 1
    return failed / observed if observed else 0.0


def _direct_failure_propagation(role: str, history: list[dict[str, Any]]) -> float:
    """Measure public failure frequency multiplied by downstream blocking reach."""
    observed = 0
    failures: list[float] = []
    for episode in history[-8:]:
        stages = [stage for stage in episode.get("stages", []) if isinstance(stage, Mapping)]
        for index, stage in enumerate(stages):
            if str(stage.get("role")) != role or stage.get("observation_status") == "blocked_by_upstream":
                continue
            observed += 1
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            failed = (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            )
            if not failed:
                continue
            later = stages[index + 1:]
            reach = (
                sum(item.get("observation_status") == "blocked_by_upstream" for item in later) / len(later)
                if later else 0.0
            )
            failures.append(reach)
    if not observed or not failures:
        return 0.0
    return (len(failures) / observed) * (1.0 + 2.0 * (sum(failures) / len(failures)))


def _direct_failure_downstream_reach(role: str, history: list[dict[str, Any]]) -> float:
    """Return the mean downstream blocking fraction for direct failures only.

    Unlike ``_direct_failure_propagation``, this deliberately excludes a
    role's own failure rate. A terminal reviewer can fail repeatedly without
    claiming the causal priority of an upstream role whose failure prevented
    several colleagues from doing observable work.
    """
    reaches: list[float] = []
    for episode in history[-8:]:
        stages = [stage for stage in episode.get("stages", []) if isinstance(stage, Mapping)]
        for index, stage in enumerate(stages):
            if str(stage.get("role")) != role or stage.get("observation_status") == "blocked_by_upstream":
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            failed = (
                stage.get("observation_status") in {"invalid_execution", "observed_no_action"}
                or not actions
                or not any(bool(item.get("ok")) for item in actions)
            )
            if not failed:
                continue
            later = stages[index + 1:]
            if later:
                reaches.append(
                    sum(item.get("observation_status") == "blocked_by_upstream" for item in later) / len(later)
                )
            else:
                reaches.append(0.0)
    return sum(reaches) / len(reaches) if reaches else 0.0


def _protected_stable_roles(
    roles: Mapping[str, str], observed_problem_roles: set[str], history: list[dict[str, Any]],
    state: Mapping[str, Any],
) -> set[str]:
    """Return high-demand roles with direct public evidence of reliable work.

    A downstream stage marked ``blocked_by_upstream`` tells us nothing about
    its incumbent's performance.  Treating that unobserved stage as stable
    makes the controller preserve arbitrary initial placements, then tempts it
    to bypass the safety rule when repairing the real bottleneck.  Protection
    is therefore earned only by at least one direct successful action and is
    revoked by any direct failure in the current evidence window.
    """
    demands = sorted(_role_demand(role, state) for role in roles)
    median_demand = demands[len(demands) // 2] if demands else 1.0
    directly_successful: set[str] = set()
    directly_failed: set[str] = set()
    for episode in history[-8:]:
        for stage in episode.get("stages", []):
            if not isinstance(stage, Mapping) or stage.get("observation_status") == "blocked_by_upstream":
                continue
            role = str(stage.get("role", ""))
            if not role:
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            succeeded = bool(actions) and any(bool(item.get("ok")) for item in actions)
            if succeeded:
                directly_successful.add(role)
            else:
                directly_failed.add(role)
    return {
        role for role in roles
        if (
            role not in observed_problem_roles
            and role in directly_successful
            and role not in directly_failed
            and _role_demand(role, state) >= median_demand
        )
    }


def _assignment_cycles(
    current: Mapping[str, str], target: Mapping[str, str],
) -> list[list[str]]:
    """Decompose a current-to-target employee permutation into role cycles."""
    remaining = {role for role in current if current[role] != target[role]}
    role_for_employee = {employee: role for role, employee in current.items()}
    cycles: list[list[str]] = []
    while remaining:
        start = min(remaining)
        cycle: list[str] = []
        role = start
        while role not in cycle:
            cycle.append(role)
            role = role_for_employee[target[role]]
        if role != start:
            raise ValueError("target assignment must be a permutation of current employees")
        remaining.difference_update(cycle)
        cycles.append(cycle)
    return cycles


def _assignment_steps(
    current: Mapping[str, str], target: Mapping[str, str],
) -> list[dict[str, str]]:
    """Compile a permutation to deterministic simulator-supported swaps."""
    if set(current) != set(target) or sorted(current.values()) != sorted(target.values()):
        raise ValueError("organization assignments must cover the same roles and employees")
    working = dict(current)
    steps: list[dict[str, str]] = []
    for role in sorted(working):
        desired = str(target[role])
        if working[role] == desired:
            continue
        donor = next(candidate for candidate, employee in working.items() if employee == desired)
        steps.append({"role": role, "employee": desired})
        working[role], working[donor] = working[donor], working[role]
    if working != dict(target):
        raise AssertionError("compiled organization swaps did not reach target")
    return steps


def _trial_signature(
    proposed_assignment: Mapping[str, str], changed_roles: list[str],
) -> tuple[tuple[str, str], ...]:
    """Return a stable identifier for a proposed changed-role destination."""
    return tuple(
        (role, str(proposed_assignment[role]))
        for role in sorted(str(item) for item in changed_roles)
    )


def _role_agent_match(
    role: str, employee: str, history: list[dict[str, Any]], state: Mapping[str, Any],
    employees: Mapping[str, Any], credit: Mapping[str, Any],
) -> float:
    demand = _role_demand(role, state)
    capacity = 1.0 if employees.get(employee, {}).get("model_tier") == "strong" else 0.58
    credit_profile = credit.get("agent_role", {}).get(employee, {}).get(role, {})
    evidence = float(credit_profile.get("score", 0.5))
    confidence = float(credit_profile.get("confidence", 0.0))
    reliability = _public_role_employee_score(history, role, employee)
    role_importance = _causal_role_importance(role, history, state)
    profile_fit = _role_profile_fit(role, employee, state, employees)
    # Fixed capacity is the primary signal. Public performance can only break
    # close choices: a perfectly observed weak incumbent must not become
    # permanently preferable to an unobserved strong employee in a high-demand
    # role simply because the Oracle or an easy early task happened to pass.
    evidence_adjustment = 0.04 * confidence * (evidence - 0.5)
    reliability_adjustment = 0.02 * (reliability - 0.5)
    employee_value = 0.65 * capacity + 0.35 * profile_fit + evidence_adjustment + reliability_adjustment
    return demand * role_importance * employee_value


def _fixed_role_agent_match(
    role: str, employee: str, state: Mapping[str, Any], employees: Mapping[str, Any],
) -> float:
    """Return the pre-stream capability prior used to register V1.3 staffing.

    This intentionally excludes trajectory credit, observed reliability, and
    causal propagation.  It therefore cannot encode a task answer or reward a
    worker merely for having occupied a role during an easy early episode.
    """
    demand = _role_demand(role, state)
    capacity = 1.0 if employees.get(employee, {}).get("model_tier") == "strong" else 0.58
    profile_fit = _role_profile_fit(role, employee, state, employees)
    return demand * (0.65 * capacity + 0.35 * profile_fit)


def _causal_role_importance(role: str, history: list[dict[str, Any]], state: Mapping[str, Any]) -> float:
    """Estimate impact from publicly observed failure propagation only.

    This deliberately does not use fixed stage position, a leader bonus, gold
    checks, or frozen-task outcomes. A role becomes more important only when
    its own observed failure has actually blocked later work in the completed
    public trajectory.
    """
    direct_failures: list[float] = []
    downstream_blocked: list[float] = []
    for episode in history[-8:]:
        stages = [stage for stage in episode.get("stages", []) if isinstance(stage, Mapping)]
        for index, stage in enumerate(stages):
            if str(stage.get("role")) != role or stage.get("observation_status") == "blocked_by_upstream":
                continue
            actions = [item for item in stage.get("actions", []) if isinstance(item, Mapping)]
            local = sum(bool(item.get("ok")) for item in actions) / len(actions) if actions else 0.0
            direct_failures.append(1.0 - local)
            later = stages[index + 1:]
            if local <= 0.0 and later:
                downstream_blocked.append(
                    sum(item.get("observation_status") == "blocked_by_upstream" for item in later) / len(later)
                )
    direct = sum(direct_failures) / len(direct_failures) if direct_failures else 0.0
    propagated = sum(downstream_blocked) / len(downstream_blocked) if downstream_blocked else 0.0
    return 1.0 + 0.35 * direct + 0.65 * propagated


def _role_demand(role: str, state: Mapping[str, Any]) -> float:
    requirements = state.get("role_requirements", {}).get(role, {})
    value = requirements.get("capability_demand") if isinstance(requirements, Mapping) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.10, min(1.50, float(value)))
    return 1.0


def _role_profile_fit(
    role: str, employee: str, state: Mapping[str, Any], employees: Mapping[str, Any],
) -> float:
    requirements = state.get("role_requirements", {}).get(role, {})
    profile_id = requirements.get("profile_id") if isinstance(requirements, Mapping) else None
    if not isinstance(profile_id, str):
        return 0.5
    del employees
    return role_profile_fit(employee, profile_id)


def _role_validation_weight(role: str, history: list[dict[str, Any]], state: Mapping[str, Any]) -> float:
    # Demand is declared before the stream; causal importance is learned only
    # from public growth traces. This is separate from initialization, where
    # all five roles retain equal coefficients.
    return _role_demand(role, state) * _causal_role_importance(role, history, state)


def _public_role_employee_score(history: list[dict[str, Any]], role: str, employee: str) -> float:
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
    return sum(values) / len(values) if values else 0.5


def _knowledge_matches_world(item: Mapping[str, Any], state: Mapping[str, Any]) -> bool:
    if item.get("program_id") and item.get("program_input_fields"):
        return True
    configured = state.get("_retrieval_world_versions")
    allowed = {str(value) for value in configured} if isinstance(configured, list) and configured else {str(state.get("world_version", "current"))}
    knowledge_world = str(item.get("world_version", "current"))
    return knowledge_world == "current" or knowledge_world in allowed


def _world_balanced_limit(candidates: list[tuple[str, Any]], state: Mapping[str, Any], *, limit: int) -> list[tuple[str, Any]]:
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


def _trajectory_text(feedback: Mapping[str, Any], stage: Mapping[str, Any]) -> str:
    actions = [
        {"tool": item.get("tool"), "args": item.get("args"), "ok": item.get("ok")}
        for item in stage.get("actions", []) if isinstance(item, Mapping)
    ]
    return (
        f"Task {feedback.get('episode_id')} in world {feedback.get('world_version')}; role={stage.get('role')}; "
        f"public goal={feedback.get('public_goal')}; outcome={feedback.get('task_score_band')}; "
        f"observed actions={json.dumps(actions, ensure_ascii=False, sort_keys=True)}"
    )[-2400:]


def _workflow_text(records: list[dict[str, Any]]) -> str:
    latest_by_role: dict[str, dict[str, Any]] = {}
    outcomes = []
    for record in records:
        outcomes.append({"task": record.get("episode_id"), "outcome": record.get("task_score_band")})
        for stage in record.get("stages", []):
            actions = [
                {"tool": str(action.get("tool")), "args": deepcopy(action.get("args", {}))}
                for action in stage.get("actions", []) if isinstance(action, Mapping) and action.get("ok")
            ]
            if actions:
                latest_by_role[str(stage.get("role", ""))] = {
                    "task": record.get("episode_id"), "role": stage.get("role"), "actions": actions,
                }
    return (
        "Trigger: a related business task in the current world. Preserve evidence provenance, recompute variable "
        "fields, and verify downstream state. Evidence="
        + json.dumps({"latest_successful_action_by_role": list(latest_by_role.values()), "task_outcomes": outcomes}, ensure_ascii=False, sort_keys=True)
    )[-2400:]


def _common_arguments(arguments: list[dict[str, Any]]) -> dict[str, Any]:
    if not arguments:
        return {}
    common = deepcopy(arguments[0])
    for key in list(common):
        if any(key not in item or item[key] != common[key] for item in arguments[1:]):
            del common[key]
    return common


def _observed_business_tools(
    feedback: Mapping[str, Any], state: Mapping[str, Any],
) -> set[tuple[str, str]]:
    """Recover the business tool behind a successful template or program invocation."""
    observed: set[tuple[str, str]] = set()
    skills = state.get("skills", {})
    for stage in feedback.get("stages", []):
        if not isinstance(stage, Mapping):
            continue
        employee = str(stage.get("agent_id", ""))
        for action in stage.get("actions", []):
            if not isinstance(action, Mapping) or not action.get("ok"):
                continue
            tool = str(action.get("tool", ""))
            if tool != "procedure.invoke":
                observed.add((employee, tool))
                continue
            args = action.get("args", {})
            skill_id = str(args.get("skill_id", "")) if isinstance(args, Mapping) else ""
            skill = skills.get(skill_id, {}) if isinstance(skills, Mapping) else {}
            templates = skill.get("action_templates", []) if isinstance(skill, Mapping) else []
            for template in templates:
                if isinstance(template, Mapping) and template.get("tool"):
                    observed.add((employee, str(template["tool"])))
    return observed


def _receiver_for_skill(source: str, target_roles: list[str], state: Mapping[str, Any], employees: Mapping[str, Any]) -> str | None:
    roles = state.get("organization", {}).get("roles", {})
    candidates = [str(employee) for role, employee in roles.items() if str(employee) != source and (not target_roles or str(role) in target_roles)]
    if not candidates:
        candidates = [str(employee) for employee in employees if str(employee) != source]
    return max(candidates, key=lambda employee: (employees.get(employee, {}).get("model_tier") == "strong", employee)) if candidates else None


def _ordinal(episode_id: str) -> int:
    match = re.search(r"(\d+)$", episode_id)
    return int(match.group(1)) if match else -1


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "unknown"


__all__ = [
    "RESEARCH_V11_METHODS", "SharedWorkflowMemoryV11Controller", "SkillLibraryTransferV11Controller",
    "StaticGrowthV11Controller", "TraceEvoV11Controller",
]
