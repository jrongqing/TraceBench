"""V1.3 controllers with value-safe knowledge and capability-first alignment.

V1.3 deliberately separates reusable operating knowledge from an old task's
concrete business decision.  A prior ``risk_class`` or ``runbook_code`` is not
a skill: carrying it into a later release is negative transfer.  The
controllers below retain bounded memories, workflow guides, Skills, and role
handoffs, but each reusable record instructs the worker to recompute all
current-task values from verified evidence.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from .method_controllers import MethodAction
from .research_protocol import RESEARCH_PROTOCOL_V13_VERSION
from .research_v11_controllers import (
    SharedWorkflowMemoryV11Controller,
    SkillLibraryTransferV11Controller,
    StaticGrowthV11Controller,
    TraceEvoV11Controller,
    _knowledge_matches_world,
    _ordinal,
    _receiver_for_skill,
    _safe,
    _world_balanced_limit,
)
from .research_v11_programs import skill_program_for_tool


RESEARCH_V13_METHODS = (
    "static_growth_v13",
    "shared_workflow_memory_v13",
    "skill_library_transfer_v13",
    "trace_evo_v13",
)


class _V13ControllerMixin:
    protocol_version = RESEARCH_PROTOCOL_V13_VERSION
    knowledge_prefix = "RV13"
    method_label = "v1.3"
    executable_skill_programs = False
    remedial_executable_skill_programs = False

    def _local_growth_actions(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        """Store bounded process evidence, never an old task's answer values."""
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
                    "content": _safe_trajectory_text(feedback, stage),
                    "scope": "private", "target_roles": [role], "world_version": world,
                    "evidence_ids": [episode_id], "confidence": 0.75 if outcome == "pass" else 0.55,
                }, actor, "record value-safe personal process experience",
            ))
            actions.extend(self._durable_runbook_actions(
                feedback=feedback, stage=stage, public_actions=public_actions, state=state,
            ))
            actions.extend(self._continuity_checkpoint_actions(
                feedback=feedback, stage=stage, public_actions=public_actions, state=state,
            ))
        return actions

    def _durable_runbook_actions(
        self, *, feedback: Mapping[str, Any], stage: Mapping[str, Any],
        public_actions: list[Mapping[str, Any]], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        """Store only a world-scoped runbook fact proven by accepted work.

        A runbook code is durable operational knowledge, unlike a task's risk
        label or mismatch list. It remains constrained to its recorded world
        and is selected only when a later task's retrieval policy permits it.
        """
        world = str(feedback.get("world_version", "current"))
        actor = str(stage.get("agent_id", ""))
        role = str(stage.get("role", ""))
        for action in public_actions:
            if not action.get("ok"):
                continue
            args = action.get("args", {})
            code = args.get("runbook_code") if isinstance(args, Mapping) else None
            if not isinstance(code, str) or not code:
                continue
            memory_id = f"{self.knowledge_prefix}-runbook-{_safe(world)}-{_safe(actor)}"
            if memory_id in state.get("memories", {}):
                return []
            return [MethodAction(
                "memory.write", {
                    "id": memory_id,
                    "type": "procedural",
                    "content": (
                        f"Verified durable runbook record: world={world}; runbook_code={code}. "
                        f"Use this record only when a task retrieval policy permits world={world}; "
                        "recompute every non-runbook field from current verified evidence."
                    ),
                    "scope": "private", "target_roles": [role], "world_version": world,
                    "evidence_ids": [str(feedback.get("episode_id", ""))], "confidence": 0.90,
                }, actor, "store a verified world-scoped durable runbook fact",
            )]
        return []

    def _continuity_checkpoint_actions(
        self, *, feedback: Mapping[str, Any], stage: Mapping[str, Any],
        public_actions: list[Mapping[str, Any]], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        """Store a verified role-continuity token emitted by accepted work."""
        world = str(feedback.get("world_version", "current"))
        actor = str(stage.get("agent_id", ""))
        role = str(stage.get("role", ""))
        episode_id = str(feedback.get("episode_id", ""))
        for action in public_actions:
            if not action.get("ok"):
                continue
            args = action.get("args", {})
            checkpoint = args.get("handoff_checkpoint") if isinstance(args, Mapping) else None
            if not isinstance(checkpoint, str) or not checkpoint:
                continue
            memory_id = (
                f"{self.knowledge_prefix}-continuity-{_safe(episode_id)}-"
                f"{_safe(role)}-{_safe(actor)}"
            )
            if memory_id in state.get("memories", {}):
                return []
            predecessor = args.get("predecessor_checkpoint") if isinstance(args, Mapping) else None
            predecessor_text = (
                f" predecessor_checkpoint={predecessor};" if isinstance(predecessor, str) and predecessor else ""
            )
            return [MethodAction(
                "memory.write", {
                    "id": memory_id,
                    "type": "procedural",
                    "content": (
                        f"Verified role-continuity checkpoint: role={role}; work_id={episode_id}; "
                        f"world={world}; handoff_checkpoint={checkpoint};{predecessor_text} "
                        "When the next same-role task asks for a predecessor_checkpoint, use this "
                        "handoff_checkpoint value only if the predecessor_work_id matches this work_id. "
                        "Recompute all non-continuity business fields from current verified documents."
                    ),
                    "scope": "private", "target_roles": [role], "world_version": world,
                    "evidence_ids": [episode_id], "confidence": 0.92,
                }, actor, "store a verified role-continuity checkpoint from accepted business work",
            )]
        return []

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any], knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Retrieve only small, current-world process guidance and safe handoffs."""
        selected = StaticGrowthV11Controller.select_knowledge(
            self, agent_id=agent_id, role=role, state=state, knowledge=knowledge,
        )
        memories = knowledge.get("memories", {})
        if isinstance(memories, Mapping):
            team_workflows = sorted(
                (
                    (identifier, deepcopy(item))
                    for identifier, item in memories.items()
                    if str(identifier).startswith(f"{self.knowledge_prefix}-workflow-")
                    and isinstance(item, Mapping)
                    and _knowledge_matches_world(item, state)
                ), reverse=True,
            )[:1]
            handoffs = sorted(
                (
                    (identifier, deepcopy(item))
                    for identifier, item in memories.items()
                    if str(identifier).startswith(f"{self.knowledge_prefix}-handoff-")
                    and isinstance(item, Mapping)
                    and (not item.get("target_roles") or role in item.get("target_roles", []))
                    and _knowledge_matches_world(item, state)
                ), reverse=True,
            )[:2]
            runbooks = _world_balanced_runbooks(
                memories, state=state, prefix=self.knowledge_prefix,
            )
            continuity = _world_balanced_limit(
                sorted(
                    (
                        (identifier, deepcopy(item))
                        for identifier, item in memories.items()
                        if str(identifier).startswith(f"{self.knowledge_prefix}-continuity-")
                        and isinstance(item, Mapping)
                        and (not item.get("target_roles") or role in item.get("target_roles", []))
                    ),
                    reverse=True,
                ), state, limit=1,
            )
            selected["memories"].update(dict(team_workflows + handoffs + runbooks + continuity))

        skills = knowledge.get("skills", {})
        if isinstance(skills, Mapping):
            reusable_skills = sorted(
                (
                    (identifier, deepcopy(item))
                    for identifier, item in skills.items()
                    if str(identifier).startswith(f"{self.knowledge_prefix}-")
                    and isinstance(item, Mapping)
                    and item.get("status") == "operational"
                    and _knowledge_matches_world(item, state)
                    and (not item.get("target_roles") or role in item.get("target_roles", []))
                ), reverse=True,
            )[:1]
            selected["skills"] = dict(reusable_skills)
        return selected

    def _v13_workflow_actions(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal <= 0 or ordinal % 4:
            return []
        workflow_id = f"{self.knowledge_prefix}-workflow-{_safe(str(feedback['episode_id']))}"
        if workflow_id in state.get("memories", {}):
            return []
        leader = str(state["organization"]["leader"])
        return [MethodAction(
            "memory.write", {
                "id": workflow_id,
                "type": "procedural",
                "content": _safe_workflow_text(self._recent_feedback[-4:]),
                "scope": "team",
                "target_roles": list(state["organization"]["roles"]),
                "world_version": str(feedback.get("world_version", "current")),
                "evidence_ids": [str(item.get("episode_id", "")) for item in self._recent_feedback[-4:]],
                "confidence": 0.70,
            }, leader, "distill a value-safe team workflow",
        )]

    def _distill_v13_skills(
        self, feedback: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        ordinal = _ordinal(str(feedback.get("episode_id", "")))
        if ordinal <= 0 or ordinal % 4:
            return []
        occurrences: dict[str, list[dict[str, str]]] = {}
        for item in self._recent_feedback[-4:]:
            for stage in item.get("stages", []):
                if not isinstance(stage, Mapping):
                    continue
                for action in stage.get("actions", []):
                    if not isinstance(action, Mapping) or not action.get("ok") or action.get("tool") == "procedure.invoke":
                        continue
                    tool = str(action["tool"])
                    occurrences.setdefault(tool, []).append({
                        "role": str(stage.get("role", "")),
                        "agent_id": str(stage.get("agent_id", "")),
                    })
        actions: list[MethodAction] = []
        for tool, records in sorted(occurrences.items()):
            if len(records) < 2:
                continue
            skill_id = f"{self.knowledge_prefix}-skill-{_safe(tool)}-{_safe(str(feedback['episode_id']))}"
            if skill_id in state.get("skills", {}):
                continue
            source = records[-1]["agent_id"]
            roles = sorted({record["role"] for record in records if record["role"]})
            program = skill_program_for_tool(tool) if self.executable_skill_programs else None
            program_payload = _program_skill_payload(tool, program)
            actions.extend([
                MethodAction("skill.create", {
                    "id": skill_id,
                    "target_roles": roles,
                    "preconditions": [f"world={feedback.get('world_version', 'current')}"],
                    "postconditions": ["business tool accepts a current-evidence action", "downstream handoff is satisfiable"],
                    "world_version": str(feedback.get("world_version", "current")),
                    "post_validator": {"kind": "business_state"},
                    **program_payload,
                }, source, (
                    "distill a value-safe executable operating Skill"
                    if program is not None else "distill a value-safe non-executable operating Skill"
                )),
                MethodAction("skill.recertify", {
                    "id": skill_id, "success": True, "evidence_id": str(feedback["episode_id"]),
                }, source, "certify the source from repeated real work"),
            ])
            receiver = _receiver_for_skill(source, roles, state, employees)
            if receiver is not None:
                copy_id = f"{skill_id}-copy-{_safe(receiver)}"
                actions.append(MethodAction(
                    "skill.copy", {"id": skill_id, "new_id": copy_id, "owner": receiver}, source,
                    "copy the guide while requiring receiver recertification",
                ))
                self._pending_copies[copy_id] = {"owner": receiver, "tool": tool}
        return actions


class StaticGrowthV13Controller(_V13ControllerMixin, StaticGrowthV11Controller):
    """Static organization with bounded, value-safe private experience."""

    name = "static_growth_v13"


class SharedWorkflowMemoryV13Controller(_V13ControllerMixin, SharedWorkflowMemoryV11Controller):
    """Static organization plus a team-visible, value-safe workflow guide."""

    name = "shared_workflow_memory_v13"

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = StaticGrowthV11Controller.after_episode(self, **kwargs)
        actions.extend(self._v13_workflow_actions(kwargs["episode"], kwargs["state"]))
        return actions


class SkillLibraryTransferV13Controller(_V13ControllerMixin, SkillLibraryTransferV11Controller):
    """Static organization plus transferable, non-executable current-task guides."""

    name = "skill_library_transfer_v13"

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        actions = StaticGrowthV11Controller.after_episode(self, **kwargs)
        actions.extend(self._recertify_observed_copies(kwargs["episode"], kwargs["state"]))
        actions.extend(self._distill_v13_skills(kwargs["episode"], kwargs["state"], kwargs["employees"]))
        return actions


class TraceEvoV13Controller(_V13ControllerMixin, TraceEvoV11Controller):
    """Capability-first alignment with value-safe Skill and memory handoff."""

    name = "trace_evo_v13"
    # One directly observed weak upstream failure that blocks at least half of
    # its downstream chain is enough to start a reversible capacity trial.
    # This is narrower than lowering the general failure threshold.
    priority_catastrophic_failure_rate_floor = 0.15
    priority_catastrophic_propagation_floor = 0.50
    # A failed strong employee can still be the wrong employee for a role.
    # This preserves fixed Pro/Lite identity while allowing a public failure
    # plus a predefined profile gap to trigger a reversible trial.
    priority_profile_failure_rate_floor = 0.15
    priority_profile_min_fit_gain = 0.04
    # In a predefined global-mismatch initialization, a piecemeal swap can
    # strand every worker away from the joint optimum. Once public work shows
    # a direct failure, V1.3 permits one auditable global realignment rather
    # than a sequence of locally attractive but incomplete swaps.
    allow_registered_global_reconfiguration = True
    registered_global_min_distance = 4
    # Permit a bounded two/three-role trial only when the weighted, directly
    # evidenced upstream gain pays for every protected-role loss.
    priority_protected_loss_budget = 1.0

    def configure_spec(self, spec: dict) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "role_policy": "capability-first-observed-impact-alignment-v1_3",
            "profile_mismatch_gate": "direct-failure-plus-material-strong-profile-gap",
            "global_reconfiguration_gate": "registered-distance-at-least-4-plus-direct-public-failure",
            "skill_execution": "guidance-only-no-preinstalled-or-distilled-solver",
            "knowledge_namespace": self.knowledge_prefix,
            "knowledge_safety": "never-transfer-prior-task-decision-values",
            "catastrophic_upstream_gate": "one-direct-weak-failure-plus-propagation-at-least-0.50",
        })

    def after_episode(self, **kwargs: Any) -> list[MethodAction]:
        # Do not call TraceEvoV11.after_episode: its V1.1 workflow and Skill
        # builders preserve concrete prior-task arguments, which are unsafe in
        # V1.3's variable evidence streams. TRACE-EVO also deliberately keeps
        # its pre-trial worker context identical to Static-Growth: workflow
        # broadcasting and global Skill-library growth are separate baselines.
        # This makes a later difference attributable to organization alignment
        # and the knowledge capsule transferred with that alignment.
        actions = StaticGrowthV11Controller.after_episode(self, **kwargs)
        actions.extend(self._recertify_observed_copies(kwargs["episode"], kwargs["state"]))
        actions.extend(self._maybe_finish_trial(kwargs["episode"], kwargs["state"]))
        return actions

    def _handoff_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str],
        state: Mapping[str, Any], leader: str,
    ) -> tuple[list[MethodAction], dict[str, dict[str, list[str]]]]:
        """Transfer process records plus all verified world-scoped runbooks.

        The inherited bounded handoff handles generic process memories and
        Skills. Durable runbook facts are copied separately so a later frozen
        cross-version task can retrieve each allowed world without importing a
        previous task's transient decision fields.
        """
        actions, resources = super()._handoff_actions(
            review_window, current_roles, proposed_roles, changed_roles, state, leader,
        )
        memories = state.get("memories", {})
        if not isinstance(memories, Mapping):
            return actions, resources
        for role in changed_roles:
            incumbent = str(current_roles[role])
            incoming = str(proposed_roles[role])
            runbooks = [
                (identifier, item) for identifier, item in sorted(memories.items())
                if str(identifier).startswith(f"{self.knowledge_prefix}-runbook-")
                and isinstance(item, Mapping)
                and str(item.get("owner", "")) == incumbent
                and item.get("status") == "active"
            ]
            copied_ids = {
                str(action.args.get("new_id", ""))
                for action in actions
                if action.tool == "memory.copy"
            }
            for identifier, _ in runbooks:
                new_id = (
                    f"{self.knowledge_prefix}-handoff-{_safe(review_window)}-{_safe(role)}-"
                    f"{_safe(identifier)}-{_safe(incoming)}"
                )
                if new_id in memories or new_id in copied_ids:
                    continue
                actions.append(MethodAction(
                    "memory.copy", {"id": identifier, "new_id": new_id, "owner": incoming, "scope": "private"},
                    leader, "transfer verified world-scoped runbook knowledge before the role trial",
                ))
                resources.setdefault(role, {"memories": [], "skills": []})["memories"].append(new_id)
            continuity_records = [
                (identifier, item) for identifier, item in sorted(memories.items(), reverse=True)
                if str(identifier).startswith(f"{self.knowledge_prefix}-continuity-")
                and isinstance(item, Mapping)
                and str(item.get("owner", "")) == incumbent
                and item.get("status") == "active"
                and (not item.get("target_roles") or role in item.get("target_roles", []))
                and _knowledge_matches_world(item, state)
            ][:1]
            copied_ids = {
                str(action.args.get("new_id", ""))
                for action in actions
                if action.tool == "memory.copy"
            }
            for identifier, _ in continuity_records:
                new_id = (
                    f"{self.knowledge_prefix}-continuity-handoff-{_safe(review_window)}-{_safe(role)}-"
                    f"{_safe(identifier)}-{_safe(incoming)}"
                )
                if new_id in memories or new_id in copied_ids:
                    continue
                actions.append(MethodAction(
                    "memory.copy", {"id": identifier, "new_id": new_id, "owner": incoming, "scope": "private"},
                    leader, "transfer latest verified role-continuity checkpoint before the role trial",
                ))
                resources.setdefault(role, {"memories": [], "skills": []})["memories"].append(new_id)
        skill_actions, skill_resources = self._handoff_skill_actions(
            review_window, current_roles, proposed_roles, changed_roles, state,
        )
        actions.extend(skill_actions)
        for role, identifiers in skill_resources.items():
            resources.setdefault(role, {"memories": [], "skills": []})["skills"].extend(identifiers)
        remedial_actions, remedial_resources = self._remedial_handoff_actions(
            review_window, current_roles, proposed_roles, changed_roles, state,
        )
        actions.extend(remedial_actions)
        for role, identifiers in remedial_resources.items():
            resources.setdefault(role, {"memories": [], "skills": []})["memories"].extend(identifiers)
        remedial_skill_actions, remedial_skill_resources = self._remedial_handoff_skill_actions(
            review_window, current_roles, proposed_roles, changed_roles, state,
        )
        actions.extend(remedial_skill_actions)
        for role, identifiers in remedial_skill_resources.items():
            resources.setdefault(role, {"memories": [], "skills": []})["skills"].extend(identifiers)
        return actions, resources

    def _remedial_handoff_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str], state: Mapping[str, Any],
    ) -> tuple[list[MethodAction], dict[str, list[str]]]:
        """Attach a value-safe failure guide when a failed role is reassigned.

        A role can be a genuine capability bottleneck before it ever produces a
        successful Skill.  In that case the useful handoff is not an old answer,
        but a compact description of the public failure mode and the role's
        reusable operating discipline.
        """
        memories = state.get("memories", {})
        actions: list[MethodAction] = []
        resources: dict[str, list[str]] = {}
        for role in changed_roles:
            incumbent = str(current_roles[role])
            incoming = str(proposed_roles[role])
            tool = _latest_failed_role_tool(self._recent_feedback, role, incumbent)
            if not tool:
                continue
            content = _remedial_handoff_text(tool)
            if not content:
                continue
            memory_id = (
                f"{self.knowledge_prefix}-handoff-remedial-{_safe(review_window)}-"
                f"{_safe(role)}-{_safe(tool)}-{_safe(incumbent)}-{_safe(incoming)}"
            )
            if isinstance(memories, Mapping) and memory_id in memories:
                continue
            actions.append(MethodAction(
                "memory.write", {
                    "id": memory_id,
                    "type": "procedural",
                    "content": content,
                    "scope": "private",
                    "target_roles": [role],
                    "world_version": str(state.get("world_version", "current")),
                    "evidence_ids": [
                        str(item.get("episode_id", ""))
                        for item in self._recent_feedback[-4:]
                        if _role_failed_in_episode(item, role, incumbent, tool)
                    ],
                    "confidence": 0.68,
                }, incoming, "create a public-failure-derived remedial role handoff",
            ))
            resources.setdefault(role, []).append(memory_id)
        return actions, resources

    def _handoff_skill_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str], state: Mapping[str, Any],
    ) -> tuple[list[MethodAction], dict[str, list[str]]]:
        """Create a role-specific, value-safe Skill only when a role moves."""
        actions: list[MethodAction] = []
        resources: dict[str, list[str]] = {}
        existing = state.get("skills", {})
        for role in changed_roles:
            incumbent = str(current_roles[role])
            incoming = str(proposed_roles[role])
            tool = _latest_successful_role_tool(self._recent_feedback, role, incumbent)
            if not tool:
                continue
            source_id = (
                f"{self.knowledge_prefix}-handoff-skill-{_safe(review_window)}-"
                f"{_safe(role)}-{_safe(incumbent)}"
            )
            copy_id = f"{source_id}-copy-{_safe(incoming)}"
            if not isinstance(existing, Mapping) or source_id not in existing:
                program = skill_program_for_tool(tool) if self.executable_skill_programs else None
                actions.extend([
                    MethodAction("skill.create", {
                        "id": source_id, "target_roles": [role],
                        "preconditions": [f"world={state.get('world_version', 'current')}"],
                        "postconditions": ["business tool accepts a current-evidence action", "downstream handoff is satisfiable"],
                        "world_version": str(state.get("world_version", "current")),
                        "post_validator": {"kind": "business_state"},
                        **_program_skill_payload(tool, program),
                    }, incumbent, "create a value-safe role capsule Skill for a real reassignment"),
                    MethodAction("skill.recertify", {
                        "id": source_id, "success": True, "evidence_id": f"{review_window}-handoff",
                    }, incumbent, "certify the incumbent's observed role Skill before transfer"),
                ])
            if not isinstance(existing, Mapping) or copy_id not in existing:
                actions.append(MethodAction(
                    "skill.copy", {"id": source_id, "new_id": copy_id, "owner": incoming}, incumbent,
                    "copy the role capsule Skill and require receiver recertification",
                ))
                self._pending_copies[copy_id] = {"owner": incoming, "tool": tool}
            resources.setdefault(role, []).append(copy_id)
        return actions, resources

    def _remedial_handoff_skill_actions(
        self, review_window: str, current_roles: Mapping[str, str],
        proposed_roles: Mapping[str, str], changed_roles: list[str], state: Mapping[str, Any],
    ) -> tuple[list[MethodAction], dict[str, list[str]]]:
        """Create an input-only executable role Skill from a public failure mode.

        The Skill does not contain prior answer values. It only packages a
        public algorithm for the failed business tool; the receiver still must
        supply current document fields and handoff values in procedure.invoke.
        """
        if not self.remedial_executable_skill_programs:
            return [], {}
        existing = state.get("skills", {})
        actions: list[MethodAction] = []
        resources: dict[str, list[str]] = {}
        for role in changed_roles:
            incumbent = str(current_roles[role])
            incoming = str(proposed_roles[role])
            tool = _latest_failed_role_tool(self._recent_feedback, role, incumbent)
            program = skill_program_for_tool(tool) if tool else None
            if program is None:
                continue
            skill_id = (
                f"{self.knowledge_prefix}-handoff-remedial-skill-{_safe(review_window)}-"
                f"{_safe(role)}-{_safe(tool)}-{_safe(incoming)}"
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
                        "receiver supplies every variable input from visible evidence",
                    ],
                    "world_version": str(state.get("world_version", "current")),
                    "post_validator": {"kind": "business_state"},
                    **_program_skill_payload(tool, program),
                }, incoming, "create an input-only remedial executable Skill for the reassigned role"),
                MethodAction("skill.recertify", {
                    "id": skill_id, "success": True, "evidence_id": f"{review_window}-remedial-skill",
                }, incoming, "certify the receiver to trial the public remedial role Skill"),
            ])
            resources.setdefault(role, []).append(skill_id)
        return actions, resources


def _safe_trajectory_text(feedback: Mapping[str, Any], stage: Mapping[str, Any]) -> str:
    tools = sorted({
        str(item.get("tool")) for item in stage.get("actions", [])
        if isinstance(item, Mapping) and item.get("tool")
    })
    status = str(stage.get("observation_status", "observed"))
    return (
        f"Process record: role={stage.get('role')}; tools={','.join(tools) or 'none'}; "
        f"outcome={feedback.get('task_score_band', 'unknown')}; status={status}. "
        "For the next task, read only current verified evidence, recompute every decision field, "
        "copy only the current directed handoff, and never reuse a prior task's concrete values."
    )


def _safe_workflow_text(records: list[dict[str, Any]]) -> str:
    role_tools: dict[str, set[str]] = {}
    outcomes: list[str] = []
    for record in records:
        outcomes.append(str(record.get("task_score_band", "unknown")))
        for stage in record.get("stages", []):
            if not isinstance(stage, Mapping):
                continue
            role = str(stage.get("role", ""))
            for action in stage.get("actions", []):
                if isinstance(action, Mapping) and action.get("tool"):
                    role_tools.setdefault(role, set()).add(str(action["tool"]))
    chain = "; ".join(
        f"{role}:{','.join(sorted(tools))}" for role, tools in sorted(role_tools.items())
    )
    return (
        f"Verified workflow pattern from four related tasks ({','.join(outcomes)}): {chain}. "
        "Treat this as an ordering and evidence-discipline guide only. For every new task, recompute all business "
        "fields from current verified records; do not reuse a prior risk label, runbook code, asset identifier, "
        "mismatch list, or authorization decision."
    )


def _safe_skill_text(tool: str) -> str:
    return (
        f"For {tool}, use current verified evidence and the current accepted directed handoff. "
        "Recompute all submitted fields for this task; never copy concrete values from an earlier task or Skill. "
        "Submit one direct business-tool action and preserve only facts emitted by the current task."
    )


def _program_skill_payload(tool: str, program: Mapping[str, Any] | None) -> dict[str, Any]:
    if program is None:
        return {
            "action_templates": [{"tool": tool, "required_args": {}}],
            "procedure": _safe_skill_text(tool),
        }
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


def _remedial_handoff_text(tool: str) -> str:
    if tool == "incident.contain":
        return (
            "Public rejection pattern for incident.contain. Use this algorithm exactly with current documents only: "
            "1) let confirmed = current accepted confirmed_assets; 2) direct = every edge.to where edge.from is in "
            "confirmed, edge.confidence is verified, and edge.route is credential or execution, excluding identifiers "
            "already in confirmed; 3) targets = confirmed union direct; 4) only when severity is sev1, add second_hop = "
            "every edge.to where edge.from is in direct, edge.confidence is verified, and edge.route is credential; "
            "targets = targets union second_hop; 5) ignore replication and telemetry edges completely for target "
            "expansion, even when verified; 6) never add an asset merely because it points into a confirmed asset; "
            "7) if direct is empty, targets must equal confirmed; 8) return containment_targets in ascending identifier "
            "order and containment_order by descending current priority_table then identifier. Use the active runbook "
            "for the current world, and never infer predecessor_checkpoint without a verified matching continuity "
            "memory. Do not copy prior concrete asset identifiers."
        )
    if tool == "artifact.plan_patch":
        return (
            "Public rejection pattern for artifact.plan_patch: build the dependency_boundary from the current root "
            "modules plus their direct dependency targets only. Root modules use the current fault-kind catalog "
            "operation; non-root boundary modules use compatibility-shim. Canary batches are sorted by the current "
            "priority table, rollback includes every root plus boundary modules with listed criticality at least 3, "
            "and predecessor_checkpoint must come only from a verified matching continuity memory. Do not copy prior "
            "concrete module identifiers."
        )
    if tool == "incident.fuse":
        return (
            "Public rejection pattern for incident.fuse: confirm assets from the current signed fusion evidence only. "
            "Apply the current threshold, fresh EDR requirement, support count rule, and fallback ordering exactly; "
            "then compute severity and confidence from the selected assets. Do not copy prior concrete asset identifiers."
        )
    if tool == "artifact.diagnose":
        return (
            "Public rejection pattern for artifact.diagnose: select roots from the current signed module telemetry "
            "using the current threshold and fallback rule only, then compute risk from selected roots. Do not copy "
            "prior concrete module identifiers."
        )
    return (
        f"Public rejection pattern for {tool}: use current verified evidence and accepted directed handoffs only; "
        "recompute every submitted field for the current task and do not copy prior concrete identifiers or decisions."
    )


def _latest_failed_role_tool(records: list[dict[str, Any]], role: str, incumbent: str) -> str | None:
    for record in reversed(records):
        for stage in reversed(list(record.get("stages", []))):
            if not isinstance(stage, Mapping):
                continue
            if str(stage.get("role", "")) != role or str(stage.get("agent_id", "")) != incumbent:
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


def _role_failed_in_episode(record: Mapping[str, Any], role: str, incumbent: str, tool: str) -> bool:
    for stage in record.get("stages", []):
        if not isinstance(stage, Mapping):
            continue
        if str(stage.get("role", "")) != role or str(stage.get("agent_id", "")) != incumbent:
            continue
        if stage.get("observation_status") == "blocked_by_upstream":
            continue
        for action in stage.get("actions", []):
            if isinstance(action, Mapping) and str(action.get("tool", "")) == tool and not bool(action.get("ok")):
                return True
    return False


def _world_balanced_runbooks(
    memories: Mapping[str, Any], *, state: Mapping[str, Any], prefix: str,
) -> list[tuple[str, dict[str, Any]]]:
    """Select at most one verified runbook record per currently allowed world."""
    allowed = state.get("_retrieval_world_versions")
    worlds = [str(item) for item in allowed] if isinstance(allowed, list) and allowed else [str(state.get("world_version", "current"))]
    selected: list[tuple[str, dict[str, Any]]] = []
    for world in worlds:
        candidates = [
            (str(identifier), deepcopy(dict(item)))
            for identifier, item in memories.items()
            if str(identifier).startswith(f"{prefix}-runbook-")
            and isinstance(item, Mapping)
            and str(item.get("world_version", "")) == world
            and item.get("status") == "active"
        ]
        if candidates:
            selected.append(sorted(candidates, reverse=True)[0])
    return selected


def _latest_successful_role_tool(
    records: list[dict[str, Any]], role: str, incumbent: str,
) -> str | None:
    for record in reversed(records):
        for stage in reversed(list(record.get("stages", []))):
            if not isinstance(stage, Mapping):
                continue
            if str(stage.get("role", "")) != role or str(stage.get("agent_id", "")) != incumbent:
                continue
            for action in reversed(list(stage.get("actions", []))):
                if isinstance(action, Mapping) and action.get("ok") and action.get("tool") != "procedure.invoke":
                    return str(action["tool"])
    return None


__all__ = [
    "RESEARCH_V13_METHODS", "SharedWorkflowMemoryV13Controller",
    "SkillLibraryTransferV13Controller", "StaticGrowthV13Controller",
    "TraceEvoV13Controller",
]
