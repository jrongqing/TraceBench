"""Auditable TRACEBench baseline and TRACE-RKE method controllers.

These are benchmark adaptations of published mechanism families, not claims of
bit-for-bit reproduction of the original systems in their original domains.
All decisions use completed-task state only and never inspect held-out answers.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import re
from typing import Any, Mapping

from .credit_controller import CreditGuidedController
from .rke import RKE_MUTATING_TOOLS, RKE_TOOL_DESCRIPTIONS


METHOD_NAMES = (
    "static_local_growth_v1",
    "shared_workflow_memory_v1",
    "skill_library_transfer_v1",
    "capability_only_role_alignment_v1",
    "trace_evo_v1",
    "static_growth_v11",
    "shared_workflow_memory_v11",
    "skill_library_transfer_v11",
    "trace_evo_v11",
    "static_growth_v12",
    "shared_workflow_memory_v12",
    "skill_library_transfer_v12",
    "trace_evo_v12",
    "static_growth_v13",
    "shared_workflow_memory_v13",
    "skill_library_transfer_v13",
    "trace_evo_v13",
    "static_growth_v14",
    "shared_workflow_memory_v14",
    "skill_library_transfer_v14",
    "trace_evo_v14",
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
    "static_growth",
    "raw_count_v0_1",
    "raw_count_skill_growth",
    "raw_count_memory_growth",
    "raw_count_skill_memory",
    "raw_count_knowledge_handoff",
    "private_experience",
    "shared_workflow_memory",
    "skill_library_transfer",
    "communication_search",
    "role_only_search",
    "trace_rke",
    "profile_guided_evolution",
    "profile_guided_evolution_v0_2",
    "trace_evo_align_v0_1",
    "trace_evo_align_v0_2",
    "trace_evo_align_v0_2_tx",
    "trace_evo_global_align_v0_3_tx",
    "capability_first_global_align_v0_1",
    "capability_first_global_align_v0_2",
    "periodic_team_experience_sharing_v0_1",
    "capability_first_with_team_sharing_v0_1",
    "align_knowledge_only_v0_2",
    "align_role_only_v0_2",
    "safe_gate",
    "regime_aware",
    "knowledge_portfolio",
    "role_optimizer",
    "counterfactual_critic",
    "workflow_graph",
    "fast_slow_evolution",
)


@dataclass(frozen=True)
class MethodAction:
    tool: str
    args: dict[str, Any]
    actor: str
    reason: str


class MethodController:
    name = "static_growth"
    allowed_rke_tools: frozenset[str] = frozenset()
    review_enabled = False
    organization_changes = False
    final_review_enabled = False
    team_meeting_enabled = False

    def snapshot_state(self) -> dict[str, Any]:
        """Return JSON-serializable controller state for exact run resumption."""
        return deepcopy(self.__dict__)

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore controller state saved after a completed episode."""
        self.__dict__.clear()
        self.__dict__.update(deepcopy(dict(state)))

    def configure_spec(self, spec: dict[str, Any]) -> None:
        """Restrict the case to this method's registered intervention family."""
        from .research_protocol import is_research_v1

        equal_worker_tools = is_research_v1(spec)
        for episode in spec["episodes"] + spec["heldout"]:
            for stage in episode["stages"]:
                stage["tools"] = [
                    tool for tool in stage["tools"]
                    if (
                        tool not in RKE_TOOL_DESCRIPTIONS
                        or (
                            not equal_worker_tools
                            and
                            tool in self.allowed_rke_tools
                            and not (episode.get("heldout") and tool in RKE_MUTATING_TOOLS)
                        )
                    )
                ]
            if not episode.get("heldout"):
                episode["method"] = self.name
        for key, actions in list(spec.get("oracle_actions", {}).items()):
            spec["oracle_actions"][key] = [
                action for action in actions
                if action.get("tool") not in RKE_TOOL_DESCRIPTIONS
                or (not equal_worker_tools and action.get("tool") in self.allowed_rke_tools)
            ]
        spec["method_profile"] = {
            "name": self.name,
            "allowed_rke_tools": sorted(self.allowed_rke_tools),
            "worker_rke_tools": [] if equal_worker_tools else sorted(self.allowed_rke_tools),
            "controller_only_rke_tools": sorted(self.allowed_rke_tools) if equal_worker_tools else [],
            "review_enabled": self.review_enabled,
            "organization_changes": self.organization_changes,
        }

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        return []

    def normalize_agent_action(
        self, tool: str, args: Mapping[str, Any], actor: str,
    ) -> tuple[str, dict[str, Any]]:
        if tool in RKE_TOOL_DESCRIPTIONS and tool not in self.allowed_rke_tools:
            raise ValueError(f"{self.name} is not allowed to use {tool}")
        return tool, deepcopy(dict(args))

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        return []

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any],
        knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the auditable knowledge context exposed to one stage."""
        return deepcopy(dict(knowledge))

    def select_artifacts(
        self, *, role: str, state: Mapping[str, Any], artifacts: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return prior-stage artifacts visible through this method's workflow."""
        return deepcopy(dict(artifacts))

    def should_run_team_meeting(self, completed_growth_tasks: int) -> bool:
        return False

    def record_team_meeting(
        self, *, meeting_id: str, completed_growth_tasks: int,
        notes: list[dict[str, Any]], failures: list[dict[str, Any]],
    ) -> None:
        return None


class StaticGrowthController(MethodController):
    """B0: fixed organization with only the benchmark's legacy natural growth."""


class RawCountController(MethodController):
    """B1: the repository's previous tool-count credit controller."""

    name = "raw_count_v0_1"
    review_enabled = True
    organization_changes = True

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        decision = CreditGuidedController("raw_count_v0_1").decide(
            review_window=review_window, history=deepcopy(history), state=deepcopy(dict(state)), employees=employees,
        )
        leader = str(state["organization"]["leader"])
        return [_from_serialized(action, leader, "raw-count credit decision") for action in decision["actions"]]


class _RawCountKnowledgeController(RawCountController):
    """Add bounded, trajectory-grounded knowledge to the raw-count policy."""

    grow_skills = False
    grow_memories = False

    def __init__(self) -> None:
        self._observed_tools: list[tuple[str, str]] = []
        self._pending_recertification: dict[str, tuple[str, str]] = {}

    def normalize_agent_action(
        self, tool: str, args: Mapping[str, Any], actor: str,
    ) -> tuple[str, dict[str, Any]]:
        normalized_tool, normalized_args = super().normalize_agent_action(tool, args, actor)
        if normalized_tool not in RKE_TOOL_DESCRIPTIONS and normalized_tool not in {
            "organization.keep", "organization.update",
        }:
            self._observed_tools.append((actor, normalized_tool))
        return normalized_tool, normalized_args

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        role_tools = _actual_role_tools(episode, state, self._observed_tools)
        self._observed_tools = []
        passed_checks = [
            str(item["check_id"]) for item in evaluation.get("checks", [])
            if item.get("passed") and item.get("check_id") is not None
        ]
        if episode.get("heldout") or not evaluation.get("success") or not passed_checks or not role_tools:
            return []

        actions: list[MethodAction] = []
        if self.grow_skills:
            actions.extend(_skill_growth_actions(episode, state, role_tools, passed_checks))
        if self.grow_memories:
            memory = _memory_growth_action(episode, state, role_tools, passed_checks)
            if memory is not None:
                actions.append(memory)
        actions.extend(self._recertify_inherited(episode, state, role_tools, actions))
        return actions

    def _recertify_inherited(
        self, episode: Mapping[str, Any], state: Mapping[str, Any],
        role_tools: Mapping[str, list[str]], existing_actions: list[MethodAction],
    ) -> list[MethodAction]:
        already_certified = {
            str(action.args.get("id")) for action in existing_actions
            if action.tool == "skill.recertify"
        }
        roles = state["organization"]["roles"]
        actions: list[MethodAction] = []
        pending = dict(self._pending_recertification)
        for audit in state.get("rke_audit", []):
            if audit.get("tool") != "skill.transfer":
                continue
            skill_id = str(audit.get("skill_id", ""))
            skill = state.get("skills", {}).get(skill_id, {})
            targets = list(skill.get("target_roles", []))
            receiver = str(audit.get("owner", skill.get("owner", "")))
            if len(targets) == 1 and skill.get("status") == "candidate":
                pending.setdefault(skill_id, (str(targets[0]), receiver))
        for skill_id, (role, receiver) in list(pending.items()):
            skill = state.get("skills", {}).get(skill_id)
            if (
                role not in role_tools or roles.get(role) != receiver or not skill
                or skill.get("owner") != receiver
            ):
                continue
            if skill_id not in already_certified:
                actions.append(MethodAction(
                    "skill.recertify",
                    {"id": skill_id, "success": True, "evidence_id": str(episode["episode_id"])},
                    receiver,
                    f"recertify inherited skill from successful {episode['episode_id']} execution",
                ))
            self._pending_recertification.pop(skill_id, None)
        return actions


class RawCountSkillGrowthController(_RawCountKnowledgeController):
    name = "raw_count_skill_growth"
    grow_skills = True
    allowed_rke_tools = frozenset({"skill.create", "skill.refine", "skill.recertify"})


class RawCountMemoryGrowthController(_RawCountKnowledgeController):
    name = "raw_count_memory_growth"
    grow_memories = True
    allowed_rke_tools = frozenset({"memory.write"})


class RawCountSkillMemoryController(_RawCountKnowledgeController):
    name = "raw_count_skill_memory"
    grow_skills = True
    grow_memories = True
    allowed_rke_tools = frozenset({
        "skill.create", "skill.refine", "skill.recertify", "memory.write",
    })


class RawCountKnowledgeHandoffController(RawCountSkillMemoryController):
    name = "raw_count_knowledge_handoff"
    allowed_rke_tools = frozenset({
        "skill.create", "skill.refine", "skill.recertify", "skill.transfer",
        "memory.write", "memory.transfer", "organization.handoff",
    })

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        raw_actions = super().review(
            review_window=review_window, history=history, state=state, employees=employees,
        )
        if review_window != "R3" or not any(action.tool == "organization.update" for action in raw_actions):
            return raw_actions

        roles = state["organization"]["roles"]
        leader = str(state["organization"]["leader"])
        transfers: list[MethodAction] = []
        handoffs: list[MethodAction] = []
        seen_roles: set[str] = set()
        update = next(action for action in raw_actions if action.tool == "organization.update")
        for pair in update.args.get("swap_roles", []):
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            for role, receiving_role in ((str(pair[0]), str(pair[1])), (str(pair[1]), str(pair[0]))):
                if role in seen_roles or role not in roles or receiving_role not in roles:
                    continue
                seen_roles.add(role)
                source = str(roles[role])
                receiver = str(roles[receiving_role])
                skill_ids = _relevant_active_ids(state.get("skills", {}), role, source, skill=True)
                memory_ids = _relevant_active_ids(state.get("memories", {}), role, source, skill=False)
                for skill_id in skill_ids:
                    transfers.append(MethodAction(
                        "skill.transfer", {"id": skill_id, "owner": receiver}, leader,
                        f"transfer active {role} skill before Raw-count reassignment",
                    ))
                    self._pending_recertification[skill_id] = (role, receiver)
                for memory_id in memory_ids:
                    transfers.append(MethodAction(
                        "memory.transfer", {"id": memory_id, "owner": receiver, "scope": "role"}, leader,
                        f"transfer active {role} memory before Raw-count reassignment",
                    ))
                handoffs.append(MethodAction(
                    "organization.handoff", {
                        "role": role, "from_employee": source, "to_employee": receiver,
                        "skill_ids": skill_ids, "memory_ids": memory_ids,
                        "risks": ["inherited skills remain candidate until successful recertification"],
                    }, leader, "record the knowledge transferred before Raw-count reassignment",
                ))
        return [*transfers, *handoffs, *raw_actions]


class PrivateExperienceController(MethodController):
    """B2: Reflexion/ExpeL-style private experience, with no sharing or role change."""

    name = "private_experience"
    allowed_rke_tools = frozenset({"memory.write", "memory.retrieve"})

    def normalize_agent_action(self, tool: str, args: Mapping[str, Any], actor: str) -> tuple[str, dict[str, Any]]:
        tool, normalized = super().normalize_agent_action(tool, args, actor)
        if tool == "memory.write":
            normalized["scope"] = "private"
            normalized["target_roles"] = []
        return tool, normalized

    def after_episode(self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        if episode.get("heldout") or not evaluation.get("success"):
            return []
        role = str(episode["stages"][-1]["role"])
        actor = str(state["organization"]["roles"][role])
        identifier = f"PX-{episode['episode_id']}-{actor}"
        if identifier in state["memories"]:
            return []
        failed = [item["check_id"] for item in evaluation.get("checks", []) if not item.get("passed")]
        content = f"Private experience from {episode['episode_id']}: score={evaluation.get('score')}; failed_checks={failed or ['none']}."
        return [MethodAction("memory.write", {
            "id": identifier, "type": "episodic", "content": content, "scope": "private",
            "world_version": _world_version(state), "evidence_ids": [str(episode["episode_id"])],
        }, actor, "store successful personal experience")]


class SharedWorkflowMemoryController(MethodController):
    """B3: AWM-style organization workflow induction and selective retrieval."""

    name = "shared_workflow_memory"
    allowed_rke_tools = frozenset({"memory.write", "memory.distill", "memory.retrieve"})

    def __init__(self) -> None:
        self._observed_tools: list[tuple[str, str]] = []

    def normalize_agent_action(
        self, tool: str, args: Mapping[str, Any], actor: str,
    ) -> tuple[str, dict[str, Any]]:
        normalized_tool, normalized_args = super().normalize_agent_action(tool, args, actor)
        if normalized_tool not in RKE_TOOL_DESCRIPTIONS:
            self._observed_tools.append((actor, normalized_tool))
        return normalized_tool, normalized_args

    def after_episode(self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        role_tools = _actual_role_tools(episode, state, self._observed_tools)
        self._observed_tools = []
        passed_checks = [
            str(item["check_id"]) for item in evaluation.get("checks", [])
            if item.get("passed") and item.get("check_id") is not None
        ]
        if episode.get("heldout") or not evaluation.get("success") or not role_tools or not passed_checks:
            return []
        ordinal = _ordinal(str(episode["episode_id"]))
        if ordinal not in {6, 12, 18, 24}:
            return []
        leader = str(state["organization"]["leader"])
        source_id = f"AWM-source-{episode['episode_id']}"
        workflow_id = f"AWM-workflow-{episode['episode_id']}"
        if workflow_id in state["memories"]:
            return []
        role_sequence = [str(stage["role"]) for stage in episode.get("stages", []) if stage.get("role")]
        ordered_tools = [tool for role in role_sequence for tool in role_tools.get(role, [])]
        procedure = _evidence_text(episode, passed_checks, ordered_tools)
        procedure += f" Role sequence: {' -> '.join(role_sequence)}. Trigger world: {_world_version(state)}."
        return [
            MethodAction("memory.write", {
                "id": source_id, "type": "episodic", "content": procedure, "scope": "private",
                "world_version": _world_version(state), "evidence_ids": [str(episode["episode_id"])],
            }, leader, "record successful workflow trace"),
            MethodAction("memory.distill", {
                "id": workflow_id, "source_ids": [source_id], "content": procedure,
                "scope": "team", "world_version": _world_version(state),
            }, leader, "distill a team-visible workflow memory"),
        ]


class SkillLibraryTransferController(MethodController):
    """B4: Voyager/SkillWeaver-style executable skill creation and transfer."""

    name = "skill_library_transfer"
    allowed_rke_tools = frozenset({
        "skill.create", "skill.copy", "skill.recertify", "skill.refine", "skill.fork",
    })

    def __init__(self) -> None:
        self._observed_tools: list[tuple[str, str]] = []
        self._pending_recertification: dict[str, tuple[str, str]] = {}

    def normalize_agent_action(
        self, tool: str, args: Mapping[str, Any], actor: str,
    ) -> tuple[str, dict[str, Any]]:
        normalized_tool, normalized_args = super().normalize_agent_action(tool, args, actor)
        if normalized_tool not in RKE_TOOL_DESCRIPTIONS:
            self._observed_tools.append((actor, normalized_tool))
        return normalized_tool, normalized_args

    def after_episode(self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        role_tools = _actual_role_tools(episode, state, self._observed_tools)
        self._observed_tools = []
        passed_checks = [
            str(item["check_id"]) for item in evaluation.get("checks", [])
            if item.get("passed") and item.get("check_id") is not None
        ]
        if episode.get("heldout") or not evaluation.get("success") or not role_tools or not passed_checks:
            return []
        actions = self._recertify_from_real_work(episode, state, role_tools)
        ordinal = _ordinal(str(episode["episode_id"]))
        if ordinal not in {6, 12, 18, 23}:
            return actions
        roles = state["organization"]["roles"]
        source_role = next((
            str(stage["role"]) for stage in episode.get("stages", [])
            if str(stage.get("role", "")) in role_tools
        ), next(iter(role_tools)))
        source = str(roles[source_role])
        receiver = _transfer_receiver(source, employees)
        receiver_role = next(str(role) for role, actor in roles.items() if str(actor) == receiver)
        skill_id = f"SL-{episode['episode_id']}-skill"
        copy_id = f"SL-{episode['episode_id']}-{receiver}"
        if copy_id in state["skills"]:
            return actions
        procedure = _evidence_text(episode, passed_checks, role_tools[source_role])
        actions.extend([
            MethodAction("skill.create", {
                "id": skill_id, "procedure": procedure,
                "target_roles": list(dict.fromkeys([source_role, receiver_role])),
                "preconditions": [f"world={_world_version(state)}"], "postconditions": ["independent verification passes"],
                "world_version": _world_version(state),
            }, source, "distill repeated execution into a skill"),
            MethodAction("skill.recertify", {"id": skill_id, "success": True, "evidence_id": str(episode["episode_id"])}, source, "certify the author"),
            MethodAction("skill.copy", {"id": skill_id, "new_id": copy_id, "owner": receiver}, source, "copy the skill to another model tier"),
        ])
        self._pending_recertification[copy_id] = (receiver_role, receiver)
        return actions

    def _recertify_from_real_work(
        self, episode: Mapping[str, Any], state: Mapping[str, Any],
        role_tools: Mapping[str, list[str]],
    ) -> list[MethodAction]:
        roles = state["organization"]["roles"]
        actions: list[MethodAction] = []
        for skill_id, (role, receiver) in list(self._pending_recertification.items()):
            skill = state.get("skills", {}).get(skill_id)
            if not skill or roles.get(role) != receiver or role not in role_tools:
                continue
            actions.append(MethodAction(
                "skill.recertify",
                {"id": skill_id, "success": True, "evidence_id": str(episode["episode_id"])},
                receiver,
                f"recertify transferred skill after successful real work in {episode['episode_id']}",
            ))
            self._pending_recertification.pop(skill_id, None)
        return actions


class CommunicationSearchController(MethodController):
    """B5: GPTSwarm/AgentPrune-style role communication and reviewer routing."""

    name = "communication_search"
    allowed_rke_tools = frozenset({
        "communication.add_edge", "communication.remove_edge", "communication.set_reviewer",
    })
    review_enabled = True

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        roles = state["organization"]["roles"]
        leader = str(state["organization"]["leader"])
        scores = _role_scores(history)
        target = min((role for role in roles if role != "leader"), key=lambda role: scores.get(role, 10.0))
        reviewer = _reviewer_role(state)
        actions = [MethodAction("communication.set_reviewer", {
            "role": target, "reviewer_role": reviewer,
            "reason": f"lowest observed role at {review_window}; add independent review",
        }, leader, "route the bottleneck role through independent review")]
        if target != reviewer:
            actions.append(MethodAction("communication.add_edge", {
                "source_role": target, "target_role": reviewer, "channel": "evidence_packet",
                "reason": "retain only a direct evidence review path",
            }, leader, "add sparse evidence edge"))
        return actions


class RoleOnlySearchController(MethodController):
    """B6: online role-only search; knowledge and communication are fixed."""

    name = "role_only_search"
    review_enabled = True
    organization_changes = True

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        leader = str(state["organization"]["leader"])
        if review_window != "R3":
            return [MethodAction("organization.keep", {"reason": "role-only search waits for post-shift evidence"}, leader, "defer costly role change")]
        scores = _role_scores(history)
        role = min(state["organization"]["roles"], key=lambda item: scores.get(item, 10.0))
        current = str(state["organization"]["roles"][role])
        candidate = _best_employee_for_role(role, current, employees, state)
        if candidate == current or scores.get(role, 10.0) >= 8.0:
            return [MethodAction("organization.keep", {"reason": "no confident role-only gain above transition cost"}, leader, "keep evidence-backed assignment")]
        return [MethodAction("organization.assign", {
            "role": role, "employee": candidate,
            "reason": f"lowest role score={scores.get(role, 0):.2f}; online role-only reassignment",
        }, leader, "reassign the bottleneck role")]


class TraceRKEController(MethodController):
    """M1: joint role, knowledge, handoff, review-routing, and permission repair."""

    name = "trace_rke"
    allowed_rke_tools = frozenset(RKE_TOOL_DESCRIPTIONS)
    review_enabled = True
    organization_changes = True

    def __init__(self) -> None:
        self._private = PrivateExperienceController()
        self._workflow = SharedWorkflowMemoryController()
        self._skill = SkillLibraryTransferController()

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "private": self._private.snapshot_state(),
            "workflow": self._workflow.snapshot_state(),
            "skill": self._skill.snapshot_state(),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        self._private.restore_state(state.get("private", {}))
        self._workflow.restore_state(state.get("workflow", {}))
        self._skill.restore_state(state.get("skill", {}))

    def after_episode(self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        actions: list[MethodAction] = []
        actions.extend(self._private.after_episode(episode=episode, evaluation=evaluation, state=state, employees=employees))
        actions.extend(self._workflow.after_episode(episode=episode, evaluation=evaluation, state=state, employees=employees))
        actions.extend(self._skill.after_episode(episode=episode, evaluation=evaluation, state=state, employees=employees))
        return actions

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        roles = state["organization"]["roles"]
        leader = str(state["organization"]["leader"])
        scores = _role_scores(history)
        bottleneck = min(roles, key=lambda role: scores.get(role, 10.0))
        reviewer = _reviewer_role(state)
        actions = [MethodAction("communication.set_reviewer", {
            "role": bottleneck, "reviewer_role": reviewer,
            "reason": f"role-specific bottleneck repair at {review_window}",
        }, leader, "add role-specific quality control")]
        if review_window != "R3" or scores.get(bottleneck, 10.0) >= 8.0:
            return actions
        current = str(roles[bottleneck])
        candidate = _best_employee_for_role(bottleneck, current, employees, state)
        if candidate == current:
            return actions
        skills = _active_ids(state.get("skills", {}), limit=2)
        memories = _active_ids(state.get("memories", {}), limit=2)
        actions.append(MethodAction("organization.handoff", {
            "role": bottleneck, "from_employee": current, "to_employee": candidate,
            "skill_ids": skills, "memory_ids": memories,
            "risks": ["receiver must recertify inherited skill", "exclude superseded memory"],
        }, leader, "prepare provenance-bearing handoff before reassignment"))
        actions.append(MethodAction("organization.assign", {
            "role": bottleneck, "employee": candidate,
            "reason": f"joint repair after role score={scores.get(bottleneck, 0):.2f}",
        }, leader, "apply selective role repair after knowledge handoff"))
        return actions


class ProfileGuidedEvolutionController(RawCountSkillMemoryController):
    """Role-specific Bayesian profiles with conservative, auditable reassignment."""

    name = "profile_guided_evolution"
    allowed_rke_tools = frozenset({
        "skill.create", "skill.refine", "skill.recertify", "skill.transfer",
        "memory.write", "memory.transfer", "organization.handoff", "organization.assign",
    })
    review_enabled = True
    organization_changes = True
    final_review_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self._profile_snapshots: list[dict[str, Any]] = []
        self._profile_decisions: list[dict[str, Any]] = []
        self._active_trial: dict[str, Any] | None = None
        self._shadow_plan: dict[str, Any] | None = None

    def configure_spec(self, spec: dict[str, Any]) -> None:
        from .profiles import POLICY, PROFILE_VERSION

        super().configure_spec(spec)
        spec["method_profile"].update({
            "profile_version": PROFILE_VERSION,
            "profile_policy": deepcopy(POLICY),
            "knowledge_growth_checkpoints": [6, 12, 18, 24],
            "retrieval_limits": {"skills": 1, "memories": 2},
        })

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        # Consume each episode's observed tools, but only materialize knowledge
        # at predefined checkpoints to avoid context growth on every task.
        actions = super().after_episode(
            episode=episode, evaluation=evaluation, state=state, employees=employees,
        )
        if _ordinal(str(episode["episode_id"])) not in {6, 12, 18, 24}:
            return []
        return actions

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any],
        knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        from .profiles import select_profile_knowledge, world_version

        return select_profile_knowledge(knowledge, role=role, current_world=world_version(state))

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .profiles import build_profile_snapshot, recommend_assignment, recommend_shadow, transferable_resources

        snapshot = build_profile_snapshot(history, state, employees)
        recommendation = recommend_assignment(snapshot, state)
        self._profile_snapshots.append(snapshot)
        leader = str(state["organization"]["leader"])
        if review_window == "R4":
            actions, decision = self._finalize_trial(snapshot, state)
            self._profile_decisions.append(decision)
            return actions
        if review_window == "R2":
            shadow = recommend_shadow(snapshot, state)
            self._shadow_plan = deepcopy(shadow.get("winner")) if shadow["action"] == "shadow" else None
            reason = shadow["reason"]
            self._profile_decisions.append({
                "review_window": review_window, "recommended_action": shadow["action"],
                "executed_action": "schedule_shadow" if self._shadow_plan else "keep",
                "reason": reason, "shadow_plan": deepcopy(self._shadow_plan),
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        if review_window != "R3":
            reason = f"Profile KEEP at {review_window}: collect current-world evidence until the predefined R3 decision"
            self._profile_decisions.append({
                "review_window": review_window, "recommended_action": recommendation["action"],
                "executed_action": "keep", "reason": reason,
                "candidate_evaluations": len(recommendation.get("evaluations", [])),
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        self._shadow_plan = None
        if recommendation["action"] != "assign":
            self._profile_decisions.append({
                "review_window": review_window, "recommended_action": "keep", "executed_action": "keep",
                "reason": recommendation["reason"],
                "candidate_evaluations": len(recommendation.get("evaluations", [])),
            })
            return [MethodAction(
                "organization.keep", {"reason": recommendation["reason"]},
                leader, recommendation["reason"],
            )]

        winner = recommendation["winner"]
        role = str(winner["role"])
        incumbent = str(winner["incumbent"])
        candidate = str(winner["candidate"])
        self._active_trial = {
            "role": role, "incumbent": incumbent, "candidate": candidate,
            "baseline_incumbent_lcb": winner["incumbent_match"]["lower_confidence_bound"],
            "baseline_candidate_formal_evidence": int(
                winner["candidate_match"].get("source_counts", {}).get("formal", 0)
            ),
            "started_at": review_window,
        }
        resources = transferable_resources(
            state, role=role, owner=incumbent, current_world=str(snapshot["world_version"]),
        )
        actions: list[MethodAction] = []
        for skill_id in resources["skills"]:
            actions.append(MethodAction(
                "skill.transfer", {"id": skill_id, "owner": candidate}, leader,
                "selectively transfer one current-world role skill; receiver remains candidate until recertified",
            ))
        for memory_id in resources["memories"]:
            actions.append(MethodAction(
                "memory.transfer", {"id": memory_id, "owner": candidate, "scope": "role"}, leader,
                "selectively transfer current-world role memory",
            ))
        actions.append(MethodAction(
            "organization.handoff", {
                "role": role, "from_employee": incumbent, "to_employee": candidate,
                "skill_ids": resources["skills"], "memory_ids": resources["memories"],
                "risks": [
                    "role-family evidence carries a transfer penalty",
                    "inherited skill requires post-assignment recertification",
                    "rollback if post-assignment role evidence deteriorates",
                ],
            }, leader, "create a bounded, provenance-bearing handoff before assignment",
        ))
        actions.append(MethodAction(
            "organization.assign", {"role": role, "employee": candidate, "reason": recommendation["reason"]},
            leader, recommendation["reason"],
        ))
        self._profile_decisions.append({
            "review_window": review_window, "recommended_action": "assign", "executed_action": "trial_assign",
            "reason": recommendation["reason"], "role": role, "incumbent": incumbent,
            "candidate": candidate, "resources": resources,
            "candidate_evaluations": len(recommendation.get("evaluations", [])),
        })
        return actions

    def shadow_plan(self) -> dict[str, Any] | None:
        return deepcopy(self._shadow_plan)

    def _finalize_trial(
        self, snapshot: Mapping[str, Any], state: Mapping[str, Any],
    ) -> tuple[list[MethodAction], dict[str, Any]]:
        from .profiles import POLICY, transferable_resources

        leader = str(state["organization"]["leader"])
        if self._active_trial is None:
            reason = "Profile R4 KEEP: no probationary R3 assignment requires validation"
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)], {
                "review_window": "R4", "recommended_action": "keep", "executed_action": "keep", "reason": reason,
            }
        trial = deepcopy(self._active_trial)
        role, incumbent, candidate = trial["role"], trial["incumbent"], trial["candidate"]
        posterior = snapshot["agents"][candidate]["capability_posterior"]["roles"].get(role)
        baseline = float(trial["baseline_incumbent_lcb"])
        post_trial_formal = (
            int(posterior.get("source_counts", {}).get("formal", 0))
            - int(trial.get("baseline_candidate_formal_evidence", 0))
            if posterior else 0
        )
        validated = bool(
            posterior
            and post_trial_formal >= POLICY["minimum_exact_evidence"]
            and float(posterior["lower_confidence_bound"]) >= max(POLICY["candidate_lower_bound_minimum"], baseline)
            and float(posterior["critical_failure_rate"]) <= POLICY["maximum_critical_failure_rate"]
        )
        self._active_trial = None
        if validated:
            reason = (
                f"Profile R4 COMMIT: {candidate} produced {post_trial_formal} new formal exact-role observations "
                f"with LCB={posterior['lower_confidence_bound']:.3f} and critical risk={posterior['critical_failure_rate']:.3f}"
            )
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)], {
                "review_window": "R4", "recommended_action": "commit", "executed_action": "commit",
                "reason": reason, "trial": trial, "post_trial_formal_evidence": post_trial_formal,
                "post_trial_posterior": deepcopy(posterior),
            }

        reason = "Profile R4 ROLLBACK: probation lacks sufficient exact-role lower-bound evidence or violates critical-risk gate"
        resources = transferable_resources(
            state, role=role, owner=candidate, current_world=str(snapshot["world_version"]),
        )
        actions: list[MethodAction] = []
        for skill_id in resources["skills"]:
            actions.append(MethodAction(
                "skill.transfer", {"id": skill_id, "owner": incumbent}, leader,
                "return current-world role skill during failed-trial rollback",
            ))
        for memory_id in resources["memories"]:
            actions.append(MethodAction(
                "memory.transfer", {"id": memory_id, "owner": incumbent, "scope": "role"}, leader,
                "return current-world role memory during failed-trial rollback",
            ))
        actions.extend([
            MethodAction("organization.handoff", {
                "role": role, "from_employee": candidate, "to_employee": incumbent,
                "skill_ids": resources["skills"], "memory_ids": resources["memories"],
                "risks": ["probation failed exact-role validation"],
            }, leader, "record rollback handoff"),
            MethodAction("organization.assign", {"role": role, "employee": incumbent, "reason": reason}, leader, reason),
        ])
        return actions, {
            "review_window": "R4", "recommended_action": "rollback", "executed_action": "rollback",
            "reason": reason, "trial": trial, "post_trial_formal_evidence": post_trial_formal,
            "post_trial_posterior": deepcopy(posterior), "resources": resources,
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "profile_version": "tracebench-profile-v0.1",
            "snapshot_count": len(self._profile_snapshots),
            "decision_count": len(self._profile_decisions),
            "decisions": deepcopy(self._profile_decisions),
            "latest_snapshot": deepcopy(self._profile_snapshots[-1]) if self._profile_snapshots else None,
        }


class ProfileGuidedEvolutionV02Controller(ProfileGuidedEvolutionController):
    """Profile v0.2 with bounded process signals and no routine shadow."""

    name = "profile_guided_evolution_v0_2"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "profile_version": "tracebench-profile-v0.2-coding",
            "review_signal_provider": "review-api",
            "shadow_enabled": False,
            "hard_outcome_is_primary": True,
            "process_signal_policy": "bounded-veto-only",
        })

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        if review_window == "R2":
            from .profiles import build_profile_snapshot, recommend_assignment

            snapshot = build_profile_snapshot(history, state, employees)
            recommendation = recommend_assignment(snapshot, state)
            self._profile_snapshots.append(snapshot)
            self._shadow_plan = None
            leader = str(state["organization"]["leader"])
            reason = "Profile v0.2 R2 KEEP: collect real-task evidence; routine shadow is disabled"
            self._profile_decisions.append({
                "review_window": review_window, "recommended_action": recommendation["action"],
                "executed_action": "keep", "reason": reason,
                "candidate_evaluations": len(recommendation.get("evaluations", [])),
                "review_signals_observed": bool(history and history[-1].get("review_signals")),
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        actions = super().review(
            review_window=review_window, history=history, state=state, employees=employees,
        )
        if review_window != "R3" or not any(action.tool == "organization.assign" for action in actions):
            return actions
        decision = self._profile_decisions[-1]
        candidate = str(decision.get("candidate", ""))
        incumbent = str(decision.get("incumbent", ""))
        signals = history[-1].get("review_signals", {}).get("profile_signals", {}) if history else {}
        candidate_signal = _bounded_profile_signal(signals.get(candidate, {}))
        incumbent_signal = _bounded_profile_signal(signals.get(incumbent, {}))
        decision["candidate_process_signal"] = candidate_signal
        decision["incumbent_process_signal"] = incumbent_signal
        if candidate_signal is None or incumbent_signal is None or candidate_signal + 1.0 >= incumbent_signal:
            decision["process_signal_gate"] = "pass"
            return actions

        leader = str(state["organization"]["leader"])
        reason = (
            f"Profile v0.2 VETO: candidate process signal {candidate_signal:.3f} trails "
            f"incumbent {incumbent_signal:.3f} beyond the bounded tolerance"
        )
        self._active_trial = None
        self._profile_decisions[-1] = {
            **decision, "executed_action": "keep", "reason": reason, "process_signal_gate": "veto",
        }
        return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics["profile_version"] = "tracebench-profile-v0.2-coding"
        diagnostics["shadow_enabled"] = False
        diagnostics["process_signal_policy"] = "bounded-veto-only"
        return diagnostics


class TraceEvoAlignV01Controller(RawCountSkillMemoryController):
    """Importance-aware pair matching with two real-task probation windows."""

    name = "trace_evo_align_v0_1"
    allowed_rke_tools = frozenset({
        "skill.create", "skill.refine", "skill.recertify", "skill.transfer",
        "memory.write", "memory.transfer", "organization.handoff", "organization.assign",
    })
    review_enabled = True
    organization_changes = True
    final_review_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self._role_importance: dict[str, float] = {}
        self._active_trial: dict[str, Any] | None = None
        self._align_snapshots: list[dict[str, Any]] = []
        self._align_decisions: list[dict[str, Any]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        from .align import ALIGN_POLICY, ALIGN_VERSION, compute_role_importance

        super().configure_spec(spec)
        self._role_importance = compute_role_importance(spec)
        spec["method_profile"].update({
            "align_version": ALIGN_VERSION, "align_policy": deepcopy(ALIGN_POLICY),
            "role_importance": deepcopy(self._role_importance),
            "trial_windows": {"R1": "start", "R2": "validate", "R3": "start", "R4": "validate"},
            "agent_model_binding": "fixed_for_full_run",
            "knowledge_transfer_before_trial": True,
        })

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        actions = super().after_episode(
            episode=episode, evaluation=evaluation, state=state, employees=employees,
        )
        return actions if _ordinal(str(episode["episode_id"])) in {6, 12, 18, 24} else []

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any], knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        from .profiles import select_profile_knowledge, world_version

        return select_profile_knowledge(knowledge, role=role, current_world=world_version(state))

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import build_align_snapshot, recommend_pair_swap

        snapshot = build_align_snapshot(history, state, employees, self._role_importance)
        self._align_snapshots.append(snapshot)
        if review_window in {"R2", "R4"}:
            return self._finalize_trial(review_window, history, state)
        if review_window not in {"R1", "R3"}:
            leader = str(state["organization"]["leader"])
            reason = f"ALIGN KEEP: {review_window} is not a predefined trial boundary"
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        recommendation = recommend_pair_swap(snapshot)
        if recommendation["action"] != "trial_swap":
            leader = str(state["organization"]["leader"])
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep",
                "reason": recommendation["reason"],
                "candidate_pairs": len(recommendation.get("evaluations", [])),
            })
            return [MethodAction(
                "organization.keep", {"reason": recommendation["reason"]}, leader, recommendation["reason"],
            )]
        return self._start_trial(review_window, history, state, recommendation)

    def _start_trial(
        self, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], recommendation: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import observed_pair_value
        from .profiles import transferable_resources, world_version

        winner = deepcopy(recommendation["winner"])
        role_a, role_b = str(winner["left_role"]), str(winner["right_role"])
        agent_a, agent_b = str(winner["left_agent"]), str(winner["right_agent"])
        baseline = observed_pair_value(history[-6:], role_a, role_b, self._role_importance)
        current_world = world_version(state)
        resources_a = transferable_resources(state, role=role_a, owner=agent_a, current_world=current_world)
        resources_b = transferable_resources(state, role=role_b, owner=agent_b, current_world=current_world)
        self._active_trial = {
            "started_at": review_window, "history_index": len(history),
            "role_a": role_a, "role_b": role_b, "agent_a": agent_a, "agent_b": agent_b,
            "baseline": baseline, "predicted_gain": winner["predicted_gain"],
            "resources_a": resources_a, "resources_b": resources_b,
        }
        leader = str(state["organization"]["leader"])
        actions: list[MethodAction] = []
        actions.extend(self._transfer_actions(resources_a, agent_b, leader, "trial transfer for target role"))
        actions.extend(self._transfer_actions(resources_b, agent_a, leader, "reciprocal transfer for displaced role"))
        actions.extend([
            MethodAction("organization.handoff", {
                "role": role_a, "from_employee": agent_a, "to_employee": agent_b,
                "skill_ids": resources_a["skills"], "memory_ids": resources_a["memories"],
                "risks": ["real-task probation", "rollback if weighted hard outcomes deteriorate"],
            }, leader, "knowledge-first handoff for importance-aware trial"),
            MethodAction("organization.handoff", {
                "role": role_b, "from_employee": agent_b, "to_employee": agent_a,
                "skill_ids": resources_b["skills"], "memory_ids": resources_b["memories"],
                "risks": ["reciprocal role coverage during probation"],
            }, leader, "protect the reciprocal role during pair trial"),
            MethodAction("organization.assign", {
                "role": role_a, "employee": agent_b, "reason": recommendation["reason"],
            }, leader, recommendation["reason"]),
        ])
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "trial_swap",
            "reason": recommendation["reason"], "trial": deepcopy(self._active_trial),
            "candidate_pairs": len(recommendation.get("evaluations", [])),
        })
        return actions

    def _finalize_trial(
        self, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import ALIGN_POLICY, observed_pair_value

        leader = str(state["organization"]["leader"])
        if self._active_trial is None:
            reason = f"ALIGN {review_window} KEEP: no active probation requires validation"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        trial = deepcopy(self._active_trial)
        post = observed_pair_value(
            history[int(trial["history_index"]):], trial["role_a"], trial["role_b"], self._role_importance,
        )
        baseline = trial["baseline"]
        gain = (
            float(post["weighted_value"]) - float(baseline["weighted_value"])
            if post["weighted_value"] is not None and baseline["weighted_value"] is not None else None
        )
        commit = bool(
            gain is not None and post["observation_count"] >= 4
            and gain >= ALIGN_POLICY["commit_margin"]
            and post["catastrophe_count"] <= baseline["catastrophe_count"]
        )
        self._active_trial = None
        if commit:
            reason = f"ALIGN {review_window} COMMIT: observed weighted gain={gain:.3f} without added catastrophes"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "commit", "reason": reason,
                "trial": trial, "post": post, "observed_gain": gain,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        reason = f"ALIGN {review_window} ROLLBACK: observed gain={gain} lacks margin or worsens catastrophic risk"
        actions: list[MethodAction] = []
        actions.extend(self._transfer_actions(trial["resources_a"], trial["agent_a"], leader, "return knowledge after rollback"))
        actions.extend(self._transfer_actions(trial["resources_b"], trial["agent_b"], leader, "return reciprocal knowledge after rollback"))
        actions.extend([
            MethodAction("organization.handoff", {
                "role": trial["role_a"], "from_employee": trial["agent_b"], "to_employee": trial["agent_a"],
                "skill_ids": trial["resources_a"]["skills"], "memory_ids": trial["resources_a"]["memories"],
                "risks": ["probation failed hard-outcome validation"],
            }, leader, "auditable rollback handoff"),
            MethodAction("organization.assign", {
                "role": trial["role_a"], "employee": trial["agent_a"], "reason": reason,
            }, leader, reason),
        ])
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "rollback", "reason": reason,
            "trial": trial, "post": post, "observed_gain": gain,
        })
        return actions

    @staticmethod
    def _transfer_actions(
        resources: Mapping[str, list[str]], receiver: str, leader: str, reason: str,
    ) -> list[MethodAction]:
        actions = [
            MethodAction("skill.transfer", {"id": identifier, "owner": receiver}, leader, reason)
            for identifier in resources.get("skills", [])
        ]
        actions.extend(
            MethodAction("memory.transfer", {"id": identifier, "owner": receiver, "scope": "role"}, leader, reason)
            for identifier in resources.get("memories", [])
        )
        return actions

    def diagnostics(self) -> dict[str, Any]:
        return {
            "align_version": "trace-evo-align-v0.1",
            "role_importance": deepcopy(self._role_importance),
            "snapshot_count": len(self._align_snapshots),
            "decision_count": len(self._align_decisions),
            "decisions": deepcopy(self._align_decisions),
            "active_trial": deepcopy(self._active_trial),
            "fixed_agent_model_binding": True,
        }


class TraceEvoAlignV02Controller(TraceEvoAlignV01Controller):
    """Difficulty-adjusted matching with failed-pair memory and role protection."""

    name = "trace_evo_align_v0_2"
    knowledge_growth_enabled = True
    knowledge_handoff_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self._failed_pairs: list[tuple[str, str, str, str]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        from .align import ALIGN_V2_POLICY, ALIGN_V2_VERSION

        super().configure_spec(spec)
        spec["method_profile"].update({
            "name": self.name, "align_version": ALIGN_V2_VERSION,
            "align_policy": deepcopy(ALIGN_V2_POLICY),
            "difficulty_adjustment": "role_score_minus_episode_hard_score",
            "failed_pair_memory": True, "weak_role_protection": True,
            "knowledge_growth_enabled": self.knowledge_growth_enabled,
            "knowledge_handoff_enabled": self.knowledge_handoff_enabled,
        })

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        if not self.knowledge_growth_enabled:
            return []
        return super().after_episode(
            episode=episode, evaluation=evaluation, state=state, employees=employees,
        )

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import build_align_snapshot, recommend_pair_swap

        snapshot = build_align_snapshot(history, state, employees, self._role_importance)
        self._align_snapshots.append(snapshot)
        if review_window in {"R2", "R4"}:
            return self._finalize_trial(review_window, history, state)
        if review_window not in {"R1", "R3"}:
            leader = str(state["organization"]["leader"])
            reason = f"ALIGN v0.2 KEEP: {review_window} is not a trial boundary"
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        recommendation = recommend_pair_swap(snapshot, excluded_pairs=self._failed_pairs)
        if recommendation["action"] != "trial_swap":
            leader = str(state["organization"]["leader"])
            reason = str(recommendation["reason"])
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
                "candidate_pairs": len(recommendation.get("evaluations", [])),
                "failed_pair_count": len(self._failed_pairs),
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        return self._start_trial(review_window, history, state, recommendation)

    def _start_trial(
        self, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], recommendation: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import observed_pair_value_v2
        from .profiles import transferable_resources, world_version

        winner = deepcopy(recommendation["winner"])
        role_a, role_b = str(winner["left_role"]), str(winner["right_role"])
        agent_a, agent_b = str(winner["left_agent"]), str(winner["right_agent"])
        empty = {"skills": [], "memories": []}
        current_world = world_version(state)
        resources_a = (
            transferable_resources(state, role=role_a, owner=agent_a, current_world=current_world)
            if self.knowledge_handoff_enabled else deepcopy(empty)
        )
        resources_b = (
            transferable_resources(state, role=role_b, owner=agent_b, current_world=current_world)
            if self.knowledge_handoff_enabled else deepcopy(empty)
        )
        pair_key = (role_a, agent_a, role_b, agent_b)
        self._active_trial = {
            "started_at": review_window, "history_index": len(history),
            "role_a": role_a, "role_b": role_b, "agent_a": agent_a, "agent_b": agent_b,
            "baseline": observed_pair_value_v2(history[-6:], role_a, role_b, self._role_importance),
            "predicted_gain": winner["predicted_gain"], "pair_key": pair_key,
            "world_version": current_world, "resources_a": resources_a, "resources_b": resources_b,
        }
        leader = str(state["organization"]["leader"])
        actions: list[MethodAction] = []
        if self.knowledge_handoff_enabled:
            actions.extend(self._transfer_actions(resources_a, agent_b, leader, "v0.2 trial target-role transfer"))
            actions.extend(self._transfer_actions(resources_b, agent_a, leader, "v0.2 reciprocal transfer"))
            actions.extend([
                MethodAction("organization.handoff", {
                    "role": role_a, "from_employee": agent_a, "to_employee": agent_b,
                    "skill_ids": resources_a["skills"], "memory_ids": resources_a["memories"],
                    "risks": ["difficulty-adjusted probation", "weak-role protection"],
                }, leader, "knowledge-first v0.2 trial"),
                MethodAction("organization.handoff", {
                    "role": role_b, "from_employee": agent_b, "to_employee": agent_a,
                    "skill_ids": resources_b["skills"], "memory_ids": resources_b["memories"],
                    "risks": ["reciprocal role protection"],
                }, leader, "protect reciprocal role in v0.2 trial"),
            ])
        actions.append(MethodAction(
            "organization.assign", {"role": role_a, "employee": agent_b, "reason": recommendation["reason"]},
            leader, str(recommendation["reason"]),
        ))
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "trial_swap",
            "reason": recommendation["reason"], "trial": deepcopy(self._active_trial),
            "candidate_pairs": len(recommendation.get("evaluations", [])),
        })
        return actions

    def _finalize_trial(
        self, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import ALIGN_V2_POLICY, observed_pair_value_v2

        leader = str(state["organization"]["leader"])
        if self._active_trial is None:
            reason = f"ALIGN v0.2 {review_window} KEEP: no active probation"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        trial = deepcopy(self._active_trial)
        post = observed_pair_value_v2(
            history[int(trial["history_index"]):], trial["role_a"], trial["role_b"], self._role_importance,
        )
        baseline = trial["baseline"]
        raw_gain = _difference(post.get("weighted_raw_value"), baseline.get("weighted_raw_value"))
        residual_gain = _difference(
            post.get("weighted_residual_value"), baseline.get("weighted_residual_value"),
        )
        adjusted_gain = (
            ALIGN_V2_POLICY["raw_gain_weight"] * raw_gain
            + ALIGN_V2_POLICY["difficulty_residual_weight"] * residual_gain
            if raw_gain is not None and residual_gain is not None else None
        )
        role_drops = {
            role: _difference(post["role_residual_means"].get(role), baseline["role_residual_means"].get(role))
            for role in (trial["role_a"], trial["role_b"])
        }
        observations_ok = all(
            post["role_observation_counts"].get(role, 0) >= ALIGN_V2_POLICY["minimum_role_observations"]
            for role in (trial["role_a"], trial["role_b"])
        )
        protected = all(
            value is not None and value >= -ALIGN_V2_POLICY["maximum_role_residual_drop"]
            for value in role_drops.values()
        )
        commit = bool(
            adjusted_gain is not None and adjusted_gain >= ALIGN_V2_POLICY["adjusted_commit_margin"]
            and observations_ok and protected
            and post["catastrophe_count"] <= baseline["catastrophe_count"]
        )
        self._active_trial = None
        diagnostic = {
            "trial": trial, "post": post, "raw_gain": raw_gain,
            "difficulty_residual_gain": residual_gain, "adjusted_gain": adjusted_gain,
            "role_residual_drops": role_drops, "observations_ok": observations_ok,
            "weak_role_protected": protected,
        }
        if commit:
            reason = f"ALIGN v0.2 {review_window} COMMIT: adjusted gain={adjusted_gain:.3f}; all roles protected"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "commit", "reason": reason, **diagnostic,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

        failed_pair = tuple(trial["pair_key"])
        if failed_pair not in self._failed_pairs:
            self._failed_pairs.append(failed_pair)
        reason = f"ALIGN v0.2 {review_window} ROLLBACK: adjusted gain={adjusted_gain}; role protection={protected}"
        actions: list[MethodAction] = []
        if self.knowledge_handoff_enabled:
            actions.extend(self._transfer_actions(trial["resources_a"], trial["agent_a"], leader, "v0.2 rollback knowledge return"))
            actions.extend(self._transfer_actions(trial["resources_b"], trial["agent_b"], leader, "v0.2 reciprocal knowledge return"))
            actions.append(MethodAction("organization.handoff", {
                "role": trial["role_a"], "from_employee": trial["agent_b"], "to_employee": trial["agent_a"],
                "skill_ids": trial["resources_a"]["skills"], "memory_ids": trial["resources_a"]["memories"],
                "risks": ["difficulty-adjusted probation failed"],
            }, leader, "auditable v0.2 rollback"))
        actions.append(MethodAction(
            "organization.assign", {"role": trial["role_a"], "employee": trial["agent_a"], "reason": reason},
            leader, reason,
        ))
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "rollback", "reason": reason, **diagnostic,
        })
        return actions

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update({
            "align_version": "trace-evo-align-v0.2",
            "failed_pairs": [list(item) for item in sorted(self._failed_pairs)],
            "knowledge_growth_enabled": self.knowledge_growth_enabled,
            "knowledge_handoff_enabled": self.knowledge_handoff_enabled,
        })
        return diagnostics


class AlignKnowledgeOnlyV02Controller(TraceEvoAlignV02Controller):
    """Ablation: identical knowledge and process signals without reassignment."""

    name = "align_knowledge_only_v0_2"
    organization_changes = False

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        leader = str(state["organization"]["leader"])
        reason = f"KNOWLEDGE-ONLY {review_window}: organization frozen by ablation"
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "keep", "reason": reason,
        })
        return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]


class AlignRoleOnlyV02Controller(TraceEvoAlignV02Controller):
    """Ablation: reassignment without controller-created knowledge or transfer."""

    name = "align_role_only_v0_2"
    knowledge_growth_enabled = False
    knowledge_handoff_enabled = False
    allowed_rke_tools = frozenset({"organization.assign"})


class TraceEvoAlignV02TransactionalController(TraceEvoAlignV02Controller):
    """Full Align with non-destructive probation and commit-time inheritance."""

    name = "trace_evo_align_v0_2_tx"
    allowed_rke_tools = frozenset({
        "skill.create", "skill.refine", "skill.recertify", "skill.copy",
        "memory.write", "memory.copy", "organization.handoff", "organization.assign",
    })

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "name": self.name,
            "align_version": "trace-evo-align-v0.2-tx",
            "knowledge_handoff_mode": "temporary_delegation_then_copy_on_commit",
            "rollback_mutates_source_knowledge": False,
        })

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any],
        knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        selected = super().select_knowledge(
            agent_id=agent_id, role=role, state=state, knowledge=knowledge,
        )
        trial = self._active_trial
        if not trial:
            return selected
        resources: Mapping[str, list[str]] | None = None
        if agent_id == trial["agent_b"] and role == trial["role_a"]:
            resources = trial["resources_a"]
        elif agent_id == trial["agent_a"] and role == trial["role_b"]:
            resources = trial["resources_b"]
        if resources is None:
            return selected
        selected.setdefault("skills", {})
        selected.setdefault("memories", {})
        for identifier in resources.get("skills", []):
            item = state.get("skills", {}).get(identifier)
            if isinstance(item, Mapping) and item.get("status") in {"operational", "repeatable"}:
                delegated = deepcopy(dict(item))
                delegated["temporary_delegation"] = True
                delegated["source_owner"] = item.get("owner")
                selected["skills"][identifier] = delegated
        for identifier in resources.get("memories", []):
            item = state.get("memories", {}).get(identifier)
            if isinstance(item, Mapping) and item.get("status") == "active":
                delegated = deepcopy(dict(item))
                delegated["temporary_delegation"] = True
                delegated["source_owner"] = item.get("owner")
                selected["memories"][identifier] = delegated
        return selected

    @staticmethod
    def _transfer_actions(
        resources: Mapping[str, list[str]], receiver: str, leader: str, reason: str,
    ) -> list[MethodAction]:
        # Probation is read-only. Source ownership and certification never move.
        return []

    def _finalize_trial(
        self, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        actions = super()._finalize_trial(review_window, history, state)
        decision = self._align_decisions[-1] if self._align_decisions else {}
        if decision.get("executed_action") != "commit":
            decision["transactional_knowledge_action"] = "discard_temporary_delegation"
            return actions
        trial = decision["trial"]
        evidence_id = str(history[-1]["episode_id"]) if history else review_window
        copies: list[MethodAction] = []
        records: list[dict[str, str]] = []
        for resources_key, receiver in (
            ("resources_a", str(trial["agent_b"])),
            ("resources_b", str(trial["agent_a"])),
        ):
            resources = trial[resources_key]
            for identifier in resources.get("skills", []):
                new_id = _transactional_copy_id("TXS", review_window, identifier, receiver)
                copies.extend([
                    MethodAction(
                        "skill.copy", {"id": identifier, "new_id": new_id, "owner": receiver},
                        receiver, "copy source skill after successful probation",
                    ),
                    MethodAction(
                        "skill.recertify", {"id": new_id, "success": True, "evidence_id": evidence_id},
                        receiver, "receiver independently certifies copied skill from probation evidence",
                    ),
                ])
                records.append({"type": "skill", "source_id": identifier, "copy_id": new_id, "owner": receiver})
            for identifier in resources.get("memories", []):
                new_id = _transactional_copy_id("TXM", review_window, identifier, receiver)
                copies.append(MethodAction(
                    "memory.copy", {
                        "id": identifier, "new_id": new_id, "owner": receiver, "scope": "role",
                    }, receiver, "copy role memory after successful probation",
                ))
                records.append({"type": "memory", "source_id": identifier, "copy_id": new_id, "owner": receiver})
        decision["transactional_knowledge_action"] = "copy_and_recertify_after_commit"
        decision["transactional_copies"] = records
        return copies + actions

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update({
            "align_version": "trace-evo-align-v0.2-tx",
            "transactional_handoff": True,
            "source_knowledge_mutated_during_trial": False,
        })
        return diagnostics


class TraceEvoGlobalAlignV03TransactionalController(TraceEvoAlignV02TransactionalController):
    """Global five-role matching with three bounded real-work probation cycles."""

    name = "trace_evo_global_align_v0_3_tx"

    def __init__(self) -> None:
        super().__init__()
        self._failed_assignments: list[tuple[str, ...]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        from .align import GLOBAL_ALIGN_V3_POLICY, GLOBAL_ALIGN_V3_VERSION

        super().configure_spec(spec)
        review_ordinals = (4, 8, 12, 16, 20, 24)
        spec["review_windows"] = {
            str(spec["episodes"][ordinal - 1]["episode_id"]): f"G{index}"
            for index, ordinal in enumerate(review_ordinals, start=1)
        }
        spec["method_profile"].update({
            "name": self.name, "align_version": GLOBAL_ALIGN_V3_VERSION,
            "global_assignment": True, "matching_dimensions": [
                "role_experience", "overall_capability", "personal_ability",
                "tool_reliability", "skill_memory_fit", "style_fit",
                "process_signal", "uncertainty",
            ],
            "align_policy": deepcopy(GLOBAL_ALIGN_V3_POLICY),
            "trial_windows": {
                "G1": "start", "G2": "validate", "G3": "start",
                "G4": "validate", "G5": "start", "G6": "validate",
            },
            "review_ordinals": list(review_ordinals),
            "maximum_natural_work_trials": 3,
        })
        spec["task_protocol"]["method_review_ordinals"] = list(review_ordinals)

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import build_global_align_snapshot, recommend_global_assignment

        snapshot = build_global_align_snapshot(history, state, employees, self._role_importance)
        self._align_snapshots.append(snapshot)
        number = int(review_window[1:]) if review_window.startswith("G") else 0
        if number in {2, 4, 6}:
            return self._finalize_global_trial(review_window, history, state)
        if number not in {1, 3, 5}:
            leader = str(state["organization"]["leader"])
            reason = f"GLOBAL ALIGN KEEP: {review_window} is not a trial boundary"
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        if _recent_team_is_stably_excellent(history[-4:]):
            leader = str(state["organization"]["leader"])
            reason = "GLOBAL ALIGN KEEP: recent hard and role outcomes are stably excellent"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
                "stable_team_guard": True,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        recommendation = recommend_global_assignment(
            snapshot, excluded_assignments=self._failed_assignments,
        )
        if recommendation["action"] != "global_trial":
            leader = str(state["organization"]["leader"])
            reason = str(recommendation["reason"])
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
                **_global_recommendation_audit(recommendation),
                "failed_assignment_count": len(self._failed_assignments),
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        return self._start_global_trial(review_window, history, state, recommendation)

    def _start_global_trial(
        self, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], recommendation: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import observed_assignment_value_v3
        from .profiles import transferable_resources, world_version

        winner = deepcopy(recommendation["winner"])
        current = deepcopy(dict(state["organization"]["roles"]))
        target = deepcopy(dict(winner["assignment"]))
        changed = list(winner["changed_roles"])
        current_world = world_version(state)
        delegations: list[dict[str, Any]] = []
        for role in changed:
            source, receiver = str(current[role]), str(target[role])
            resources = transferable_resources(
                state, role=role, owner=source, current_world=current_world,
            )
            delegations.append({
                "role": role, "source": source, "receiver": receiver,
                "resources": resources,
            })
        self._active_trial = {
            "started_at": review_window, "history_index": len(history),
            "initial_roles": current, "target_roles": target, "changed_roles": changed,
            "assignment_key": list(winner["assignment_key"]),
            "predicted_gain": winner["predicted_gain"],
            "optimistic_gain": winner["optimistic_gain"],
            "world_version": current_world, "delegations": delegations,
            "baseline": observed_assignment_value_v3(
                history[-4:], changed, self._role_importance,
            ),
        }
        leader = str(state["organization"]["leader"])
        actions: list[MethodAction] = []
        for delegation in delegations:
            resources = delegation["resources"]
            actions.append(MethodAction("organization.handoff", {
                "role": delegation["role"], "from_employee": delegation["source"],
                "to_employee": delegation["receiver"],
                "skill_ids": resources["skills"], "memory_ids": resources["memories"],
                "risks": ["global assignment probation", "temporary read-only delegation"],
            }, leader, "prepare non-destructive global trial delegation"))
        actions.extend(_assignment_actions(current, target, leader, recommendation["reason"]))
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "global_trial",
            "reason": recommendation["reason"], "trial": deepcopy(self._active_trial),
            **_global_recommendation_audit(recommendation),
        })
        return actions

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any],
        knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        selected = TraceEvoAlignV02Controller.select_knowledge(
            self, agent_id=agent_id, role=role, state=state, knowledge=knowledge,
        )
        trial = self._active_trial
        if not trial:
            return selected
        delegation = next((
            item for item in trial["delegations"]
            if item["receiver"] == agent_id and item["role"] == role
        ), None)
        if not delegation:
            return selected
        selected.setdefault("skills", {}); selected.setdefault("memories", {})
        for kind in ("skills", "memories"):
            for identifier in delegation["resources"].get(kind, []):
                item = state.get(kind, {}).get(identifier)
                if not isinstance(item, Mapping):
                    continue
                delegated = deepcopy(dict(item))
                delegated["temporary_delegation"] = True
                delegated["source_owner"] = item.get("owner")
                selected[kind][identifier] = delegated
        return selected

    def _finalize_global_trial(
        self, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import observed_assignment_value_v3

        leader = str(state["organization"]["leader"])
        policy = self._global_commit_policy()
        if self._active_trial is None:
            reason = f"GLOBAL ALIGN {review_window} KEEP: no active probation"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        trial = deepcopy(self._active_trial)
        post = observed_assignment_value_v3(
            history[int(trial["history_index"]):], trial["changed_roles"], self._role_importance,
        )
        baseline = trial["baseline"]
        raw_gain = _difference(post.get("weighted_raw_value"), baseline.get("weighted_raw_value"))
        residual_gain = _difference(
            post.get("weighted_residual_value"), baseline.get("weighted_residual_value"),
        )
        adjusted_gain = (
            0.60 * raw_gain + 0.40 * residual_gain
            if raw_gain is not None and residual_gain is not None else None
        )
        role_drops = {
            role: _difference(post["role_residual_means"].get(role), baseline["role_residual_means"].get(role))
            for role in trial["changed_roles"]
        }
        observations_ok = all(
            post["role_observation_counts"].get(role, 0) >= policy["minimum_role_observations"]
            for role in trial["changed_roles"]
        )
        protected = all(
            value is not None and value >= -policy["maximum_role_residual_drop"]
            for value in role_drops.values()
        )
        catastrophe_ok = (
            post["catastrophe_count"] <= baseline["catastrophe_count"]
            + policy["maximum_additional_catastrophes"]
        )
        transfer_gate = self._global_transfer_gate(post, baseline)
        commit = bool(
            adjusted_gain is not None
            and adjusted_gain >= policy["adjusted_commit_margin"]
            and observations_ok and protected and catastrophe_ok and transfer_gate
        )
        self._active_trial = None
        diagnostic = {
            "trial": trial, "post": post, "raw_gain": raw_gain,
            "difficulty_residual_gain": residual_gain, "adjusted_gain": adjusted_gain,
            "role_residual_drops": role_drops, "observations_ok": observations_ok,
            "weak_roles_protected": protected, "catastrophe_gate": catastrophe_ok,
            "transfer_gate": transfer_gate,
        }
        if commit:
            reason = f"GLOBAL ALIGN {review_window} COMMIT: adjusted gain={adjusted_gain:.3f}"
            copies, records = self._global_commit_copies(trial, review_window, history)
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "commit", "reason": reason,
                "transactional_knowledge_action": "copy_and_recertify_after_commit",
                "transactional_copies": records, **diagnostic,
            })
            return copies + [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        key = tuple(trial["assignment_key"])
        if key not in self._failed_assignments:
            self._failed_assignments.append(key)
        reason = f"GLOBAL ALIGN {review_window} ROLLBACK: adjusted gain={adjusted_gain}"
        actions = _assignment_actions(
            dict(state["organization"]["roles"]), trial["initial_roles"], leader, reason,
        )
        self._align_decisions.append({
            "review_window": review_window, "executed_action": "rollback", "reason": reason,
            "transactional_knowledge_action": "discard_temporary_delegation", **diagnostic,
        })
        return actions or [MethodAction("organization.keep", {"reason": reason}, leader, reason)]

    def _global_commit_policy(self) -> Mapping[str, Any]:
        from .align import GLOBAL_ALIGN_V3_POLICY

        return GLOBAL_ALIGN_V3_POLICY

    def _global_transfer_gate(
        self, post: Mapping[str, Any], baseline: Mapping[str, Any],
    ) -> bool:
        return True

    def _global_commit_copies(
        self, trial: Mapping[str, Any], review_window: str, history: list[dict[str, Any]],
    ) -> tuple[list[MethodAction], list[dict[str, str]]]:
        evidence_id = str(history[-1]["episode_id"]) if history else review_window
        actions: list[MethodAction] = []; records: list[dict[str, str]] = []
        for delegation in trial["delegations"]:
            receiver = str(delegation["receiver"])
            for identifier in delegation["resources"].get("skills", []):
                new_id = _transactional_copy_id("G3S", review_window, identifier, receiver)
                actions.extend([
                    MethodAction("skill.copy", {"id": identifier, "new_id": new_id, "owner": receiver}, receiver, "copy after global probation"),
                    MethodAction("skill.recertify", {"id": new_id, "success": True, "evidence_id": evidence_id}, receiver, "recertify after global probation"),
                ])
                records.append({"type": "skill", "source_id": identifier, "copy_id": new_id, "owner": receiver})
            for identifier in delegation["resources"].get("memories", []):
                new_id = _transactional_copy_id("G3M", review_window, identifier, receiver)
                actions.append(MethodAction("memory.copy", {
                    "id": identifier, "new_id": new_id, "owner": receiver, "scope": "role",
                }, receiver, "copy memory after global probation"))
                records.append({"type": "memory", "source_id": identifier, "copy_id": new_id, "owner": receiver})
        return actions, records

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update({
            "align_version": "trace-evo-global-align-v0.3-tx",
            "global_assignment": True,
            "global_align_snapshots": deepcopy(self._align_snapshots),
            "failed_assignments": [list(item) for item in self._failed_assignments],
            "maximum_natural_work_trials": 3,
        })
        return diagnostics


class CapabilityFirstGlobalAlignV01Controller(TraceEvoGlobalAlignV03TransactionalController):
    """Assign fixed-capacity agents by learned role demand before experience fit."""

    name = "capability_first_global_align_v0_1"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        from .align import CAPABILITY_FIRST_POLICY, CAPABILITY_FIRST_VERSION

        super().configure_spec(spec)
        self._trial_observable_roles = {}
        for review_window, start in (("G1", 4), ("G3", 12), ("G5", 20)):
            roles = {
                str(stage["role"])
                for episode in spec["episodes"][start:start + 4]
                for stage in episode["stages"]
            }
            self._trial_observable_roles[review_window] = sorted(roles)
        spec["method_profile"].update({
            "name": self.name,
            "align_version": CAPABILITY_FIRST_VERSION,
            "align_policy": deepcopy(CAPABILITY_FIRST_POLICY),
            "primary_matching_signal": "role_capability_demand_x_fixed_agent_capacity",
            "role_experience_is_hard_gate": False,
            "maximum_changed_roles_per_trial": 2,
            "trial_observable_roles": deepcopy(self._trial_observable_roles),
        })

    def review(
        self, *, review_window: str, history: list[dict[str, Any]],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        from .align import (
            CAPABILITY_FIRST_POLICY, build_capability_first_snapshot,
            recommend_global_assignment,
        )

        snapshot = build_capability_first_snapshot(
            history, state, employees, self._role_importance,
        )
        self._align_snapshots.append(snapshot)
        number = int(review_window[1:]) if review_window.startswith("G") else 0
        if number in {2, 4, 6}:
            return self._finalize_global_trial(review_window, history, state)
        if number not in {1, 3, 5}:
            leader = str(state["organization"]["leader"])
            reason = f"CAPABILITY FIRST KEEP: {review_window} is not a trial boundary"
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        if _recent_team_is_stably_excellent(history[-4:]):
            leader = str(state["organization"]["leader"])
            reason = "CAPABILITY FIRST KEEP: recent hard and role outcomes are stably excellent"
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep",
                "reason": reason, "stable_team_guard": True,
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        recommendation = recommend_global_assignment(
            snapshot, excluded_assignments=self._failed_assignments,
            policy=CAPABILITY_FIRST_POLICY,
            eligible_changed_roles=self._trial_observable_roles.get(review_window, []),
        )
        if recommendation["action"] != "global_trial":
            leader = str(state["organization"]["leader"])
            reason = str(recommendation["reason"])
            self._align_decisions.append({
                "review_window": review_window, "executed_action": "keep", "reason": reason,
                **_global_recommendation_audit(recommendation),
                "failed_assignment_count": len(self._failed_assignments),
            })
            return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]
        return self._start_global_trial(review_window, history, state, recommendation)

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update({
            "align_version": "capability-first-global-align-v0.1",
            "capability_first": True,
            "role_experience_is_hard_gate": False,
        })
        return diagnostics


class CapabilityFirstGlobalAlignV02Controller(CapabilityFirstGlobalAlignV01Controller):
    """Stage-grounded alignment with version-safe, evidence-gated handoff."""

    name = "capability_first_global_align_v0_2"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        from .align import CAPABILITY_FIRST_V02_POLICY, CAPABILITY_FIRST_V02_VERSION

        super().configure_spec(spec)
        spec["method_profile"].update({
            "name": self.name,
            "align_version": CAPABILITY_FIRST_V02_VERSION,
            "align_policy": deepcopy(CAPABILITY_FIRST_V02_POLICY),
            "attribution_required": "stage-grounded-v0.2",
            "knowledge_version_policy": "exact-current-world",
            "handoff_certification": "successful-real-work-after-copy",
        })

    def _global_commit_policy(self) -> Mapping[str, Any]:
        from .align import CAPABILITY_FIRST_V02_POLICY

        return CAPABILITY_FIRST_V02_POLICY

    def after_episode(
        self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any],
        state: Mapping[str, Any], employees: Mapping[str, Any],
    ) -> list[MethodAction]:
        if _ordinal(str(episode["episode_id"])) in {6, 12, 18, 24}:
            return super().after_episode(
                episode=episode, evaluation=evaluation, state=state, employees=employees,
            )
        role_tools = _actual_role_tools(episode, state, self._observed_tools)
        self._observed_tools = []
        if episode.get("heldout") or not evaluation.get("success") or not role_tools:
            return []
        return self._recertify_inherited(episode, state, role_tools, [])

    def _global_transfer_gate(
        self, post: Mapping[str, Any], baseline: Mapping[str, Any],
    ) -> bool:
        from .align import CAPABILITY_FIRST_V02_POLICY

        success_rate = post.get("episode_success_rate")
        return bool(
            isinstance(success_rate, (int, float))
            and not isinstance(success_rate, bool)
            and float(success_rate) >= CAPABILITY_FIRST_V02_POLICY["minimum_trial_success_rate"]
        )

    def _global_commit_copies(
        self, trial: Mapping[str, Any], review_window: str, history: list[dict[str, Any]],
    ) -> tuple[list[MethodAction], list[dict[str, str]]]:
        actions: list[MethodAction] = []
        records: list[dict[str, str]] = []
        for delegation in trial["delegations"]:
            receiver = str(delegation["receiver"])
            role = str(delegation["role"])
            for identifier in delegation["resources"].get("skills", []):
                new_id = _transactional_copy_id("CF2S", review_window, identifier, receiver)
                actions.append(MethodAction(
                    "skill.copy", {"id": identifier, "new_id": new_id, "owner": receiver},
                    receiver, "copy as candidate after successful organization probation",
                ))
                self._pending_recertification[new_id] = (role, receiver)
                records.append({
                    "type": "skill", "source_id": identifier, "copy_id": new_id,
                    "owner": receiver, "certification": "pending_real_work",
                })
            for identifier in delegation["resources"].get("memories", []):
                new_id = _transactional_copy_id("CF2M", review_window, identifier, receiver)
                actions.append(MethodAction(
                    "memory.copy", {
                        "id": identifier, "new_id": new_id, "owner": receiver, "scope": "role",
                    }, receiver, "copy current-world memory after successful probation",
                ))
                records.append({
                    "type": "memory", "source_id": identifier, "copy_id": new_id,
                    "owner": receiver, "certification": "not_applicable",
                })
        return actions, records

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = super().diagnostics()
        diagnostics.update({
            "align_version": "capability-first-global-align-v0.2",
            "stage_grounded_attribution": True,
            "version_safe_top_k": True,
            "pending_real_work_recertifications": sorted(self._pending_recertification),
        })
        return diagnostics


class _PeriodicTeamMeetingMixin:
    team_meeting_enabled = True
    meeting_ordinals = (6, 12, 18, 24)

    def __init__(self) -> None:
        super().__init__()
        self._team_meetings: list[dict[str, Any]] = []
        self._team_meeting_failures: list[dict[str, Any]] = []

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "name": self.name,
            "team_meeting_enabled": True,
            "team_meeting_ordinals": list(self.meeting_ordinals),
            "meeting_note_visibility": "all_employees_read_only",
            "meeting_changes_organization": False,
            "meeting_transfers_knowledge_ownership": False,
        })
        spec["task_protocol"]["team_meeting_ordinals"] = list(self.meeting_ordinals)

    def should_run_team_meeting(self, completed_growth_tasks: int) -> bool:
        return completed_growth_tasks in self.meeting_ordinals

    def record_team_meeting(
        self, *, meeting_id: str, completed_growth_tasks: int,
        notes: list[dict[str, Any]], failures: list[dict[str, Any]],
    ) -> None:
        self._team_meetings.append({
            "meeting_id": meeting_id,
            "completed_growth_tasks": completed_growth_tasks,
            "notes": deepcopy(notes),
        })
        self._team_meeting_failures.extend(deepcopy(failures))

    def select_knowledge(
        self, *, agent_id: str, role: str, state: Mapping[str, Any],
        knowledge: Mapping[str, Any],
    ) -> dict[str, Any]:
        selected = super().select_knowledge(
            agent_id=agent_id, role=role, state=state, knowledge=knowledge,
        )
        selected["shared_team_meetings"] = deepcopy(self._team_meetings)
        return selected

    def diagnostics(self) -> dict[str, Any]:
        parent = getattr(super(), "diagnostics", None)
        diagnostics = parent() if callable(parent) else {}
        diagnostics.update({
            "team_meeting_enabled": True,
            "team_meeting_count": len(self._team_meetings),
            "team_meeting_note_count": sum(len(item["notes"]) for item in self._team_meetings),
            "team_meeting_failure_count": len(self._team_meeting_failures),
            "team_meetings": deepcopy(self._team_meetings),
            "team_meeting_failures": deepcopy(self._team_meeting_failures),
        })
        return diagnostics


class PeriodicTeamExperienceSharingV01Controller(_PeriodicTeamMeetingMixin, StaticGrowthController):
    """Fixed organization with four all-employee experience-sharing meetings."""

    name = "periodic_team_experience_sharing_v0_1"


class CapabilityFirstWithTeamSharingV01Controller(
    _PeriodicTeamMeetingMixin, CapabilityFirstGlobalAlignV01Controller,
):
    """Capability-first reassignment plus periodic all-employee sharing."""

    name = "capability_first_with_team_sharing_v0_1"


def build_method_controller(name: str) -> MethodController:
    from .evolution_controllers import EVOLUTION_CONTROLLER_CLASSES
    from .research_controllers import (
        CapabilityOnlyRoleAlignmentV1Controller, SharedWorkflowMemoryV1Controller,
        SkillLibraryTransferV1Controller, StaticLocalGrowthV1Controller,
        TraceEvoV1Controller,
    )
    from .research_v11_controllers import (
        SharedWorkflowMemoryV11Controller, SkillLibraryTransferV11Controller,
        StaticGrowthV11Controller, TraceEvoV11Controller,
    )
    from .research_v12_controllers import (
        SharedWorkflowMemoryV12Controller, SkillLibraryTransferV12Controller,
        StaticGrowthV12Controller, TraceEvoV12Controller,
    )
    from .research_v13_controllers import (
        SharedWorkflowMemoryV13Controller, SkillLibraryTransferV13Controller,
        StaticGrowthV13Controller, TraceEvoV13Controller,
    )
    from .research_v14_controllers import (
        SharedWorkflowMemoryV14Controller, SkillLibraryTransferV14Controller,
        StaticGrowthV14Controller, TraceEvoV14Controller,
    )
    from .research_v15_controllers import (
        SharedWorkflowMemoryV15Controller, SkillLibraryTransferV15Controller,
        StaticGrowthV15Controller, TraceEvoCapabilityOnlyV15Controller,
        TraceEvoExperienceFirstV15Controller, TraceEvoNoCapacityAlignV15Controller,
        TraceEvoNoHandoffV15Controller,
        TraceEvoImmediateCommitV15Controller, TraceEvoNoRollbackV15Controller,
        TraceEvoNoSkillRecertV15Controller, TraceEvoTwoRoleNoHandoffV15Controller,
        TraceEvoStaticDemandV15Controller, TraceEvoV15Controller,
    )

    mapping = {
        "static_local_growth_v1": StaticLocalGrowthV1Controller,
        "shared_workflow_memory_v1": SharedWorkflowMemoryV1Controller,
        "skill_library_transfer_v1": SkillLibraryTransferV1Controller,
        "capability_only_role_alignment_v1": CapabilityOnlyRoleAlignmentV1Controller,
        "trace_evo_v1": TraceEvoV1Controller,
        "static_growth_v11": StaticGrowthV11Controller,
        "shared_workflow_memory_v11": SharedWorkflowMemoryV11Controller,
        "skill_library_transfer_v11": SkillLibraryTransferV11Controller,
        "trace_evo_v11": TraceEvoV11Controller,
        "static_growth_v12": StaticGrowthV12Controller,
        "shared_workflow_memory_v12": SharedWorkflowMemoryV12Controller,
        "skill_library_transfer_v12": SkillLibraryTransferV12Controller,
        "trace_evo_v12": TraceEvoV12Controller,
        "static_growth_v13": StaticGrowthV13Controller,
        "shared_workflow_memory_v13": SharedWorkflowMemoryV13Controller,
        "skill_library_transfer_v13": SkillLibraryTransferV13Controller,
        "trace_evo_v13": TraceEvoV13Controller,
        "static_growth_v14": StaticGrowthV14Controller,
        "shared_workflow_memory_v14": SharedWorkflowMemoryV14Controller,
        "skill_library_transfer_v14": SkillLibraryTransferV14Controller,
        "trace_evo_v14": TraceEvoV14Controller,
        "static_growth_v15": StaticGrowthV15Controller,
        "shared_workflow_memory_v15": SharedWorkflowMemoryV15Controller,
        "skill_library_transfer_v15": SkillLibraryTransferV15Controller,
        "trace_evo_v15": TraceEvoV15Controller,
        "trace_evo_experience_first_v15": TraceEvoExperienceFirstV15Controller,
        "trace_evo_capability_only_v15": TraceEvoCapabilityOnlyV15Controller,
        "trace_evo_static_demand_v15": TraceEvoStaticDemandV15Controller,
        "trace_evo_no_capacity_align_v15": TraceEvoNoCapacityAlignV15Controller,
        "trace_evo_no_handoff_v15": TraceEvoNoHandoffV15Controller,
        "trace_evo_immediate_commit_v15": TraceEvoImmediateCommitV15Controller,
        "trace_evo_two_role_no_handoff_v15": TraceEvoTwoRoleNoHandoffV15Controller,
        "trace_evo_no_rollback_v15": TraceEvoNoRollbackV15Controller,
        "trace_evo_no_skill_recert_v15": TraceEvoNoSkillRecertV15Controller,
        "static_growth": StaticGrowthController,
        "raw_count_v0_1": RawCountController,
        "raw_count_skill_growth": RawCountSkillGrowthController,
        "raw_count_memory_growth": RawCountMemoryGrowthController,
        "raw_count_skill_memory": RawCountSkillMemoryController,
        "raw_count_knowledge_handoff": RawCountKnowledgeHandoffController,
        "private_experience": PrivateExperienceController,
        "shared_workflow_memory": SharedWorkflowMemoryController,
        "skill_library_transfer": SkillLibraryTransferController,
        "communication_search": CommunicationSearchController,
        "role_only_search": RoleOnlySearchController,
        "trace_rke": TraceRKEController,
        "profile_guided_evolution": ProfileGuidedEvolutionController,
        "profile_guided_evolution_v0_2": ProfileGuidedEvolutionV02Controller,
        "trace_evo_align_v0_1": TraceEvoAlignV01Controller,
        "trace_evo_align_v0_2": TraceEvoAlignV02Controller,
        "trace_evo_align_v0_2_tx": TraceEvoAlignV02TransactionalController,
        "trace_evo_global_align_v0_3_tx": TraceEvoGlobalAlignV03TransactionalController,
        "capability_first_global_align_v0_1": CapabilityFirstGlobalAlignV01Controller,
        "capability_first_global_align_v0_2": CapabilityFirstGlobalAlignV02Controller,
        "periodic_team_experience_sharing_v0_1": PeriodicTeamExperienceSharingV01Controller,
        "capability_first_with_team_sharing_v0_1": CapabilityFirstWithTeamSharingV01Controller,
        "align_knowledge_only_v0_2": AlignKnowledgeOnlyV02Controller,
        "align_role_only_v0_2": AlignRoleOnlyV02Controller,
        **EVOLUTION_CONTROLLER_CLASSES,
    }
    try:
        return mapping[name]()
    except KeyError:
        raise ValueError(f"unknown TRACEBench method: {name}") from None


def _from_serialized(action: Mapping[str, Any], actor: str, reason: str) -> MethodAction:
    args = json.loads(str(action.get("args_json", "{}")))
    return MethodAction(str(action["tool"]), dict(args), actor, reason)


def _bounded_profile_signal(signal: Mapping[str, Any]) -> float | None:
    values = [
        float(value) for key in ("peer_mean", "judge_mean")
        if isinstance((value := signal.get(key)), (int, float)) and not isinstance(value, bool)
    ]
    return sum(values) / len(values) if values else None


def _difference(left: Any, right: Any) -> float | None:
    if (
        isinstance(left, (int, float)) and not isinstance(left, bool)
        and isinstance(right, (int, float)) and not isinstance(right, bool)
    ):
        return float(left) - float(right)
    return None


def _transactional_copy_id(prefix: str, review_window: str, source_id: str, receiver: str) -> str:
    safe_source = re.sub(r"[^A-Za-z0-9_.-]+", "-", source_id).strip("-")
    safe_receiver = re.sub(r"[^A-Za-z0-9_.-]+", "-", receiver).strip("-")
    return f"{prefix}-{review_window}-{safe_source}-{safe_receiver}"


def _assignment_actions(
    current: Mapping[str, str], target: Mapping[str, str], actor: str, reason: str,
) -> list[MethodAction]:
    """Convert one permutation into deterministic swap operations."""
    working = dict(current)
    actions: list[MethodAction] = []
    for role in sorted(working):
        desired = str(target[role])
        if working[role] == desired:
            continue
        source_role = next(name for name, employee in working.items() if employee == desired)
        actions.append(MethodAction(
            "organization.assign", {"role": role, "employee": desired, "reason": reason},
            actor, reason,
        ))
        working[role], working[source_role] = working[source_role], working[role]
    if working != dict(target):
        raise ValueError("failed to construct the requested global assignment")
    return actions


def _recent_team_is_stably_excellent(history: list[dict[str, Any]]) -> bool:
    if len(history) < 4:
        return False
    hard_scores = [item.get("score") for item in history]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or value < 9.0 for value in hard_scores):
        return False
    role_scores = [
        metrics.get("normalized_score")
        for item in history
        for metrics in item.get("per_role", {}).get("roles", {}).values()
        if isinstance(metrics.get("normalized_score"), (int, float))
        and not isinstance(metrics.get("normalized_score"), bool)
    ]
    return bool(role_scores) and min(role_scores) >= 9.0


def _global_recommendation_audit(recommendation: Mapping[str, Any]) -> dict[str, Any]:
    """Keep enough candidate evidence for replay without bloating every metrics file."""
    from .align import GLOBAL_ALIGN_V3_POLICY

    evaluations = list(recommendation.get("evaluations", []))
    ranked = sorted(
        evaluations,
        key=lambda item: (
            float(item.get("optimistic_gain", float("-inf"))),
            float(item.get("predicted_gain", float("-inf"))),
        ),
        reverse=True,
    )
    return {
        "candidate_assignments": len(evaluations),
        "eligible_assignments": sum(bool(item.get("eligible")) for item in evaluations),
        "rejection_counts": {
            "hard_gate": sum(not bool(item.get("hard_gate")) for item in evaluations),
            "reallocation_gate": sum(not bool(item.get("bottleneck_or_reallocation")) for item in evaluations),
            "gain_gate": sum(
                float(item.get("optimistic_gain", float("-inf")))
                < GLOBAL_ALIGN_V3_POLICY["minimum_optimistic_gain"]
                for item in evaluations
            ),
            "previously_failed": sum(bool(item.get("excluded")) for item in evaluations),
        },
        "top_candidate_assignments": deepcopy(ranked[:5]),
    }


def _ordinal(episode_id: str) -> int:
    match = re.search(r"(\d+)$", episode_id)
    return int(match.group(1)) if match else -1


def _world_version(state: Mapping[str, Any]) -> str:
    main = state.get("main", {})
    return f"policy-v{main.get('policy_version', state.get('policy', {}).get('version', 1))}-tool-v{main.get('tool_version', state.get('tooling', {}).get('version', 1))}"


def _actual_role_tools(
    episode: Mapping[str, Any], state: Mapping[str, Any], observed: list[tuple[str, str]],
) -> dict[str, list[str]]:
    """Resolve executed tools from completed stage records or live normalization."""
    embedded: dict[str, list[str]] = {}
    for stage in episode.get("stages", []):
        role = str(stage.get("role", ""))
        tools = [
            str(result["tool"]) for result in stage.get("tool_results", [])
            if isinstance(result, Mapping) and result.get("tool")
        ]
        if not tools:
            tools = [
                str(action["tool"]) for action in stage.get("actions", [])
                if isinstance(action, Mapping) and action.get("tool")
            ]
        if role and tools:
            embedded.setdefault(role, []).extend(tools)
    if embedded:
        return embedded

    role_by_actor = {
        str(actor): str(role) for role, actor in state.get("organization", {}).get("roles", {}).items()
    }
    resolved: dict[str, list[str]] = {}
    for actor, tool in observed:
        role = role_by_actor.get(actor)
        if role:
            resolved.setdefault(role, []).append(tool)
    return resolved


def _evidence_text(
    episode: Mapping[str, Any], passed_checks: list[str], tools: list[str],
) -> str:
    title = str(episode.get("title") or episode["episode_id"])
    goal = str(episode.get("public_goal") or title)
    return (
        f"Completed {episode['episode_id']} ({title}). Goal: {goal} "
        f"Executed tools in order: {', '.join(tools)}. "
        f"Passed checks: {', '.join(passed_checks)}."
    )


def _role_skill_id(role: str) -> str:
    return "RC-skill-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", role).strip("-")


def _skill_growth_actions(
    episode: Mapping[str, Any], state: Mapping[str, Any],
    role_tools: Mapping[str, list[str]], passed_checks: list[str],
) -> list[MethodAction]:
    actions: list[MethodAction] = []
    roles = state["organization"]["roles"]
    for role, tools in role_tools.items():
        if role not in roles:
            continue
        actor = str(roles[role])
        skill_id = _role_skill_id(role)
        procedure = _evidence_text(episode, passed_checks, tools)
        if skill_id in state.get("skills", {}):
            previous = str(state["skills"][skill_id].get("procedure", "")).strip()
            if previous:
                procedure = (previous + "\n" + procedure)[-1800:]
            actions.append(MethodAction(
                "skill.refine", {"id": skill_id, "procedure": procedure, "reason": f"successful {episode['episode_id']} evidence"},
                actor, "refine the role's bounded skill with a real successful trajectory",
            ))
        else:
            actions.append(MethodAction(
                "skill.create", {
                    "id": skill_id, "procedure": procedure, "target_roles": [role],
                    "preconditions": [f"world={_world_version(state)}"],
                    "postconditions": [f"checks={','.join(passed_checks)}"],
                    "world_version": _world_version(state),
                }, actor, "create the role's single trajectory-grounded skill",
            ))
        actions.append(MethodAction(
            "skill.recertify", {"id": skill_id, "success": True, "evidence_id": str(episode["episode_id"])},
            actor, "certify the skill from this completed successful execution",
        ))
    return actions


def _memory_growth_action(
    episode: Mapping[str, Any], state: Mapping[str, Any],
    role_tools: Mapping[str, list[str]], passed_checks: list[str],
) -> MethodAction | None:
    memory_id = f"RC-memory-{episode['episode_id']}"
    if memory_id in state.get("memories", {}):
        return None
    role = next(reversed(role_tools))
    actor = str(state["organization"]["roles"][role])
    ordered_tools = [tool for tools in role_tools.values() for tool in tools]
    return MethodAction(
        "memory.write", {
            "id": memory_id, "type": "episodic",
            "content": _evidence_text(episode, passed_checks, ordered_tools),
            "scope": "role", "target_roles": [role],
            "world_version": _world_version(state), "evidence_ids": [str(episode["episode_id"])],
        }, actor, "store at most one grounded memory for the successful episode",
    )


def _relevant_active_ids(
    store: Mapping[str, Any], role: str, owner: str, *, skill: bool,
) -> list[str]:
    active = {"operational", "repeatable"} if skill else {"active"}
    identifiers: list[str] = []
    for identifier, item in sorted(store.items()):
        targets = item.get("target_roles", [])
        if item.get("owner") != owner or item.get("status") not in active:
            continue
        if role not in targets:
            continue
        identifiers.append(str(identifier))
    return identifiers


def _transfer_receiver(source: str, employees: Mapping[str, Any]) -> str:
    source_tier = employees[source].get("model_tier")
    different = [employee for employee, record in employees.items() if employee != source and record.get("model_tier") != source_tier]
    return sorted(different or [employee for employee in employees if employee != source])[0]


def _role_scores(history: list[dict[str, Any]]) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for record in history:
        for role, metrics in record.get("per_role", {}).get("roles", {}).items():
            score = metrics.get("normalized_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                values.setdefault(role, []).append(float(score))
    return {role: sum(scores) / len(scores) for role, scores in values.items() if scores}


def _reviewer_role(state: Mapping[str, Any]) -> str:
    cards = state.get("role_cards", {})
    candidates = [role for role, card in cards.items() if card.get("archetype") == "reviewer"]
    return sorted(candidates)[0] if candidates else "leader"


def _best_employee_for_role(role: str, current: str, employees: Mapping[str, Any], state: Mapping[str, Any]) -> str:
    roles = state["organization"]["roles"]
    occupant_role = {employee: held_role for held_role, employee in roles.items()}
    archetype = state.get("role_cards", {}).get(role, {}).get("archetype")

    def score(employee: str) -> tuple[float, str]:
        record = employees[employee]
        value = 2.0 if record.get("model_tier") == "strong" else 1.0
        style = str(record.get("style", ""))
        if archetype == "reviewer" and any(token in style for token in ("review", "precision", "compliance")):
            value += 1.0
        if archetype == "leader" and "coordination" in style:
            value += 1.0
        if occupant_role.get(employee) == role:
            value += 0.25
        return value, employee

    return max(employees, key=score)


def _active_ids(store: Mapping[str, Any], limit: int) -> list[str]:
    return [identifier for identifier, item in sorted(store.items()) if item.get("status") in {"active", "operational", "repeatable"}][:limit]


__all__ = ["METHOD_NAMES", "MethodAction", "MethodController", "build_method_controller"]
