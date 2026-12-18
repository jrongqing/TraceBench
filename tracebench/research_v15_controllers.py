"""Research v1.5 controllers for independent stateful business kernels."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from .method_controllers import MethodAction
from .research_protocol import RESEARCH_PROTOCOL_V15_VERSION
from .research_v11_controllers import (
    _assignment_steps,
    _causal_role_importance,
    _global_alignment_plan,
    _public_role_employee_score,
    _role_demand,
    _role_profile_fit,
    _role_validation_weight,
)
from .research_v13_controllers import (
    SharedWorkflowMemoryV13Controller,
    SkillLibraryTransferV13Controller,
    StaticGrowthV13Controller,
    TraceEvoV13Controller,
)
from .trace_credit import estimate_trace_credit


RESEARCH_V15_METHODS = (
    "static_growth_v15",
    "shared_workflow_memory_v15",
    "skill_library_transfer_v15",
    "trace_evo_v15",
    "trace_evo_experience_first_v15",
    "trace_evo_capability_only_v15",
    "trace_evo_static_demand_v15",
    "trace_evo_no_capacity_align_v15",
    "trace_evo_no_handoff_v15",
    "trace_evo_immediate_commit_v15",
    "trace_evo_two_role_no_handoff_v15",
    "trace_evo_no_rollback_v15",
    "trace_evo_no_skill_recert_v15",
)


class StaticGrowthV15Controller(StaticGrowthV13Controller):
    """Fixed roles with the same bounded local knowledge growth as TRACE-EVO."""

    name = "static_growth_v15"
    protocol_version = RESEARCH_PROTOCOL_V15_VERSION
    knowledge_prefix = "RV15"
    method_label = "v1.5"


class SharedWorkflowMemoryV15Controller(SharedWorkflowMemoryV13Controller):
    """Static roles plus team-visible, value-safe workflow records."""

    name = "shared_workflow_memory_v15"
    protocol_version = RESEARCH_PROTOCOL_V15_VERSION
    knowledge_prefix = "RV15"
    method_label = "v1.5"


class SkillLibraryTransferV15Controller(SkillLibraryTransferV13Controller):
    """Static roles plus verified cross-worker operating guides."""

    name = "skill_library_transfer_v15"
    protocol_version = RESEARCH_PROTOCOL_V15_VERSION
    knowledge_prefix = "RV15"
    method_label = "v1.5"
    executable_skill_programs = True


class TraceEvoV15Controller(TraceEvoV13Controller):
    """Observed-impact, capacity-first alignment for V1.5.

    No task contains or exposes a reference assignment.  A change starts only
    after public business-operation failures identify a live bottleneck; the
    inherited controller then scores all five roles from fixed profiles plus
    public trajectory, performs a reversible two/three-role cycle, and moves
    only verified knowledge capsules with it.
    """

    name = "trace_evo_v15"
    protocol_version = RESEARCH_PROTOCOL_V15_VERSION
    knowledge_prefix = "RV15"
    method_label = "v1.5"
    allow_registered_global_reconfiguration = False
    registered_global_min_distance = 99
    priority_failure_rate_floor = 0.25
    # One directly observed weak-role failure can justify a trial only when it
    # blocks at least half of the downstream chain.  The 0.15 floor admits a
    # single catastrophic event in an R1-sized evidence window without
    # treating an isolated local miss as a staffing signal.
    priority_catastrophic_failure_rate_floor = 0.15
    priority_catastrophic_propagation_floor = 0.50
    priority_profile_failure_rate_floor = 0.25
    priority_profile_min_fit_gain = 0.05
    priority_protected_loss_budget = 0.0
    priority_recent_failure_window = 2
    require_priority_bottleneck_for_trial = True
    hard_protect_stable_roles = True
    catastrophic_trial_rollback = True
    catastrophic_trial_remedial_grace = True
    rollback_root_remedial_skills = True
    post_rollback_global_reconfiguration = True
    post_rollback_global_min_changed = 4
    executable_skill_programs = True
    remedial_executable_skill_programs = True
    self_remedial_executable_skill_programs = True
    self_remedial_cascade_skill_limit = 2
    self_remedial_excluded_tools = frozenset({
        "artifact.diagnose",
        "incident.fuse",
        "data.profile",
        "config.detect",
        "evidence.extract",
        "resource.forecast",
    })

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "role_policy": "five-role-equal-init-observed-impact-capability-alignment-v1_5",
            "matching_weights": "initialization_all_roles_equal; post-work_importance_from_public_propagation",
            "staffing_target": "not-precomputed; infer from fixed profiles and public business trajectory",
            "global_reconfiguration_gate": "disabled",
            "knowledge_handoff": "verified-world-runbook-and-recertified-role-capsule",
            "document_interaction": "retrieve-before-business-operation",
            "knowledge_namespace": self.knowledge_prefix,
            "priority_trial_gate": "high-propagation bottleneck must itself receive a capacity/profile repair",
            "priority_recency_gate": "at least one direct failure in the two latest observations",
            "stable_role_protection": "directly validated high-demand roles cannot be trial-cycle buffers",
            "trial_safety_fuse": "one remedial-handoff grace observation, then rollback after repeated cascading failure",
            "post_rollback_global_trial": "after a real cascading rollback, permit one larger trajectory-alignment trial instead of repeating failed local cycles",
            "stable_role_remediation": "if no staffing trial is justified, public repeated bottlenecks may receive input-only executable role Skills without changing employees",
        })


def _model_capacity(employees: Mapping[str, Any], employee: str) -> float:
    return 1.0 if employees.get(employee, {}).get("model_tier") == "strong" else 0.58


def _credit_evidence(credit: Mapping[str, Any], employee: str, role: str) -> tuple[float, float]:
    profile = credit.get("agent_role", {}).get(employee, {}).get(role, {})
    if not isinstance(profile, Mapping):
        return 0.5, 0.0
    return float(profile.get("score", 0.5)), float(profile.get("confidence", 0.0))


class _TraceEvoMatchingAblationV15Controller(TraceEvoV15Controller):
    """TRACE-EVO v1.5 with only the role/agent matching objective changed."""

    matching_strategy = "unspecified"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "matching_ablation": self.matching_strategy,
            "ablation_scope": "replace matching matrix only; keep trial, handoff, rollback, and remediation logic",
        })

    def _alignment_plan(
        self, history: list[dict[str, Any]], state: Mapping[str, Any],
        employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> dict[str, Any] | None:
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
            match_score_fn=self._match_score,
            fixed_match_score_fn=self._fixed_match_score,
        )

    def _match_score(
        self, role: str, employee: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> float:
        raise NotImplementedError

    def _fixed_match_score(
        self, role: str, employee: str, state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> float:
        return self._match_score(role, employee, [], state, employees, {})


class TraceEvoExperienceFirstV15Controller(_TraceEvoMatchingAblationV15Controller):
    """Ablation that overweights incumbent same-role experience."""

    name = "trace_evo_experience_first_v15"
    method_label = "v1.5-experience-first"
    matching_strategy = "experience_first_high_role_history_and_incumbency_weight"

    def _match_score(
        self, role: str, employee: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> float:
        evidence, confidence = _credit_evidence(credit, employee, role)
        reliability = _public_role_employee_score(history, role, employee)
        incumbent_bonus = 0.18 if str(state.get("organization", {}).get("roles", {}).get(role)) == employee else 0.0
        employee_value = (
            0.12 * _model_capacity(employees, employee)
            + 0.38 * reliability
            + 0.28 * _role_profile_fit(role, employee, state, employees)
            + 0.12 * (evidence + confidence * (evidence - 0.5))
            + incumbent_bonus
        )
        return _role_demand(role, state) * _causal_role_importance(role, history, state) * employee_value


class TraceEvoCapabilityOnlyV15Controller(_TraceEvoMatchingAblationV15Controller):
    """Ablation that keeps only fixed model tier and a small public reliability tie-breaker."""

    name = "trace_evo_capability_only_v15"
    method_label = "v1.5-capability-only"
    matching_strategy = "capability_only_fixed_model_tier_plus_small_reliability"

    def _match_score(
        self, role: str, employee: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> float:
        del credit
        reliability = _public_role_employee_score(history, role, employee)
        employee_value = 0.90 * _model_capacity(employees, employee) + 0.10 * reliability
        return _role_demand(role, state) * _causal_role_importance(role, history, state) * employee_value


class TraceEvoStaticDemandV15Controller(_TraceEvoMatchingAblationV15Controller):
    """Ablation that uses fixed role demand instead of failure-updated causal demand."""

    name = "trace_evo_static_demand_v15"
    method_label = "v1.5-static-demand"
    matching_strategy = "static_role_demand_no_public_failure_importance_update"

    def _match_score(
        self, role: str, employee: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> float:
        evidence, confidence = _credit_evidence(credit, employee, role)
        reliability = _public_role_employee_score(history, role, employee)
        employee_value = (
            0.65 * _model_capacity(employees, employee)
            + 0.25 * _role_profile_fit(role, employee, state, employees)
            + 0.06 * reliability
            + 0.04 * confidence * evidence
        )
        return _role_demand(role, state) * employee_value


class TraceEvoNoCapacityAlignV15Controller(_TraceEvoMatchingAblationV15Controller):
    """Ablation that removes the direct reward for placing strong models on high-demand roles."""

    name = "trace_evo_no_capacity_align_v15"
    method_label = "v1.5-no-capacity-align"
    matching_strategy = "no_direct_capacity_alignment_reward"

    def _match_score(
        self, role: str, employee: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any], credit: Mapping[str, Any],
    ) -> float:
        del employees
        evidence, confidence = _credit_evidence(credit, employee, role)
        reliability = _public_role_employee_score(history, role, employee)
        employee_value = (
            0.42 * _role_profile_fit(role, employee, state, {})
            + 0.36 * reliability
            + 0.22 * (evidence + confidence * (evidence - 0.5))
        )
        return _role_demand(role, state) * _causal_role_importance(role, history, state) * employee_value


class TraceEvoNoHandoffV15Controller(TraceEvoV15Controller):
    """TRACE-EVO ablation with the same staffing plan but no direct handoff.

    This preserves the controller's public-evidence decision, trial safety
    gates, and employee movement. It removes only the copied role memory and
    recertified Skill artifacts created at the moment of reassignment.
    """

    name = "trace_evo_no_handoff_v15"
    method_label = "v1.5-no-handoff"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"]["knowledge_handoff"] = "disabled direct role-memory and Skill transfer ablation"

    def _handoff_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str],
        state: Mapping[str, Any], leader: str,
    ) -> tuple[list[Any], dict[str, dict[str, list[str]]]]:
        del review_window, current_roles, proposed_roles, state, leader
        return [], {
            role: {"memories": [], "skills": []}
            for role in changed_roles
        }


class TraceEvoImmediateCommitV15Controller(TraceEvoV15Controller):
    """TRACE-EVO ablation that removes trial validation before adoption.

    The controller uses the same evidence, matching objective, candidate
    search, and handoff path as TRACE-EVO.  When a safe-cycle plan clears the
    normal gate, it commits the reassignment immediately instead of requiring
    two subsequent real-work observations and rollback validation.
    """

    name = "trace_evo_immediate_commit_v15"
    method_label = "v1.5-immediate-commit"
    catastrophic_trial_rollback = False
    post_rollback_global_reconfiguration = False

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "trial_safety_fuse": "disabled immediate-commit ablation",
            "commit_policy": "commit_role_reassignment_at_review_without_real-work_probation",
            "rollback_policy": "disabled_for_immediate_commit_ablation",
        })

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        leader = str(state["organization"]["leader"])
        if self._active_trial is not None:
            reason = (
                f"TRACE-EVO {self.method_label} KEEP at {review_window}: "
                "unexpected inherited trial remains open"
            )
            self._decisions.append({
                "window": review_window, "action": "keep_trial_open_unexpected",
                "reason": reason,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        if review_window == "R4":
            reason = (
                f"TRACE-EVO {self.method_label} KEEP at R4: preserve the same late-review "
                "decision gate as the validated method"
            )
            self._decisions.append({
                "window": review_window, "action": "keep_no_validation_budget",
                "reason": reason,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        credit = estimate_trace_credit(history)
        self._credit_snapshots.append(credit)
        plan = self._alignment_plan(history, state, employees, credit)
        if plan is None or float(plan["gain"]) < 0.025:
            reason = (
                f"TRACE-EVO {self.method_label} KEEP at {review_window}: "
                "no capability-first global alignment gain clears 0.025"
            )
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
            else "SAFE CYCLE PLAN"
        )
        reason = (
            f"TRACE-EVO {self.method_label} IMMEDIATE COMMIT {trial_kind} at {review_window}: "
            f"capability-profile objective gain={float(plan['gain']):.3f}, target distance "
            f"{plan['distance_before']}→{plan['distance_after']}; roles={','.join(changed_roles)}"
        )
        actions = handoff + [
            MethodAction(
                "organization.assign", {"role": step["role"], "employee": step["employee"], "reason": reason},
                leader, reason,
            )
            for step in _assignment_steps(current_roles, proposed_roles)
        ]
        self._decisions.append({
            "window": review_window,
            "action": "immediate_commit",
            "original_assignment": deepcopy(current_roles),
            "proposed_assignment": deepcopy(proposed_roles),
            "baseline_by_role": {
                role: _public_role_employee_score(history, role, current_roles[role])
                for role in changed_roles
            },
            "validation_weights": {
                role: _role_validation_weight(role, history, state) for role in changed_roles
            },
            "resources": resources,
            "probation_removed": True,
            **deepcopy(plan),
        })
        return actions


class TraceEvoTwoRoleNoHandoffV15Controller(TraceEvoNoHandoffV15Controller):
    """Ablation that limits TRACE-EVO to a direct two-role exchange."""

    name = "trace_evo_two_role_no_handoff_v15"
    method_label = "v1.5-two-role-no-handoff"
    allowed_trial_cycle_sizes = frozenset({2})

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"]["trial_cycle_limit"] = "two-role exchange only"


class TraceEvoNoRollbackV15Controller(TraceEvoV15Controller):
    """TRACE-EVO ablation that keeps failed trial assignments active.

    This isolates rollback and failed-assignment exclusion from the rest of the
    v1.5 governance stack.  Failed probation still revokes temporary handoff
    artifacts, but it does not restore the previous role topology or blacklist
    the failed candidate assignment.
    """

    name = "trace_evo_no_rollback_v15"
    method_label = "v1.5-no-rollback"
    post_rollback_global_reconfiguration = False

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "rollback_policy": "disabled_keep_failed_candidate_assignment",
            "failed_assignment_exclusion": False,
            "temporary_access_on_failed_probation": "revoke_role_capsule_access_but_keep_assignment",
            "ablation_scope": "remove rollback and failed-assignment exclusion only",
        })

    def _rollback_trial(
        self, *, trial: Mapping[str, Any], state: Mapping[str, Any], leader: str,
        reason: str, decision_action: str, extra: Mapping[str, Any] | None = None,
        feedback: Mapping[str, Any] | None = None,
    ) -> list[MethodAction]:
        del feedback
        self._active_trial = None
        detail = {
            "action": f"{decision_action}_kept_failed_assignment",
            "trial": deepcopy(dict(trial)),
            "reason": reason,
            "rollback_disabled": True,
            "failed_assignment_exclusion_disabled": True,
            "kept_assignment": deepcopy(dict(trial.get("proposed_assignment", {}))),
            "previous_assignment_not_restored": deepcopy(dict(trial.get("original_assignment", {}))),
            **deepcopy(dict(extra or {})),
        }
        self._decisions.append(detail)
        cleanup = self._rollback_handoff_actions(trial, state, leader, reason)
        return cleanup or [
            MethodAction(
                "organization.keep",
                {"reason": f"{reason}; rollback disabled and failed assignment remains active"},
                leader,
                "record failed probation without restoring the previous assignment",
            )
        ]


class TraceEvoNoSkillRecertV15Controller(TraceEvoV15Controller):
    """TRACE-EVO ablation that immediately certifies copied role Skills."""

    name = "trace_evo_no_skill_recert_v15"
    method_label = "v1.5-no-skill-recert"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "skill_recertification_policy": "disabled_direct_copy_is_operational",
            "knowledge_handoff": "copy-memory-and-directly-operationalize-copied-skills",
            "ablation_scope": "remove receiver-side Skill re-certification only",
        })

    def _handoff_skill_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str], state: Mapping[str, Any],
    ) -> tuple[list[MethodAction], dict[str, list[str]]]:
        actions, resources = super()._handoff_skill_actions(
            review_window, current_roles, proposed_roles, changed_roles, state,
        )
        immediate: list[MethodAction] = []
        for action in actions:
            if action.tool != "skill.copy":
                continue
            copy_id = str(action.args.get("new_id", ""))
            receiver = str(action.args.get("owner", ""))
            if not copy_id or not receiver:
                continue
            self._pending_copies.pop(copy_id, None)
            immediate.append(MethodAction(
                "skill.recertify",
                {"id": copy_id, "success": True, "evidence_id": f"{review_window}-direct-skill-copy"},
                receiver,
                "directly mark copied role Skill operational for the new holder",
            ))
        return actions + immediate, resources


__all__ = [
    "RESEARCH_V15_METHODS", "SharedWorkflowMemoryV15Controller",
    "SkillLibraryTransferV15Controller", "StaticGrowthV15Controller",
    "TraceEvoCapabilityOnlyV15Controller", "TraceEvoExperienceFirstV15Controller",
    "TraceEvoNoCapacityAlignV15Controller", "TraceEvoNoHandoffV15Controller",
    "TraceEvoImmediateCommitV15Controller", "TraceEvoNoRollbackV15Controller",
    "TraceEvoNoSkillRecertV15Controller", "TraceEvoTwoRoleNoHandoffV15Controller", "TraceEvoV15Controller",
    "TraceEvoStaticDemandV15Controller",
]
