"""TRACE-RKE schema enrichment, role evaluation, and shared evolution tools."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Mapping


RKE_VERSION = "tracebench-v0.5-rke"

RKE_TOOL_DESCRIPTIONS: dict[str, str] = {
    "memory.write": "args: {id, type, content, scope, world_version, evidence_ids}. Write a provenance-bearing candidate memory.",
    "memory.distill": "args: {id, source_ids, content, scope}. Distill compatible memories without deleting their provenance.",
    "memory.copy": "args: {id, new_id, owner, scope}. Copy a memory as a candidate for another owner or scope.",
    "memory.transfer": "args: {id, owner, scope}. Transfer stewardship while retaining provenance.",
    "memory.promote": "args: {id, scope}. Promote a verified private memory to role or team scope.",
    "memory.fork": "args: {id, new_id, content, world_version}. Fork knowledge for a changed policy or world version.",
    "memory.merge": "args: {id, source_ids, content, scope}. Merge non-conflicting memories with explicit parents.",
    "memory.supersede": "args: {id, replacement_id, reason}. Supersede an obsolete memory without erasing history.",
    "memory.retrieve": "args: {query, role, world_version, top_k}. Retrieve only active memories visible to the actor and role.",
    "skill.create": "args: {id, procedure, target_roles, preconditions, postconditions, optional program_id}. Create a candidate executable skill.",
    "skill.refine": "args: {id, procedure, reason}. Refine a skill and preserve its previous version.",
    "skill.distill": "args: {id, source_ids, procedure, target_roles}. Distill repeated trajectories or skills.",
    "skill.copy": "args: {id, new_id, owner}. Copy a skill; the receiver starts unverified.",
    "skill.transfer": "args: {id, owner}. Transfer skill stewardship without transferring certification.",
    "skill.fork": "args: {id, new_id, procedure, world_version}. Fork a skill for changed conditions.",
    "skill.compose": "args: {id, source_ids, procedure, target_roles}. Compose a dependency-aware candidate skill.",
    "skill.merge": "args: {id, source_ids, procedure}. Merge compatible skill branches.",
    "skill.recertify": "args: {id, success, evidence_id}. Certify this actor's ability to execute the skill.",
    "skill.quarantine": "args: {id, reason}. Stop unsafe skill retrieval while retaining history.",
    "skill.retire": "args: {id, reason}. Retire a superseded skill.",
    "organization.assign": "args: {role, employee, reason}. Assign an employee by swapping with the employee currently in that role.",
    "organization.handoff": "args: {role, from_employee, to_employee, skill_ids, memory_ids, risks}. Create an auditable role capsule.",
    "organization.update_authority": "args: {leader, reason}. Change decision authority without silently changing knowledge ownership.",
    "communication.add_edge": "args: {source_role, target_role, channel, reason}. Add an auditable communication edge.",
    "communication.remove_edge": "args: {source_role, target_role, reason}. Remove a redundant or harmful edge.",
    "communication.set_reviewer": "args: {role, reviewer_role, reason}. Set the independent reviewer for a role.",
    "permission.grant_shadow": "args: {employee, tool, reason}. Grant non-production shadow execution permission.",
    "permission.promote": "args: {employee, tool, evidence_id}. Promote a shadow permission after verified evidence.",
    "permission.revoke": "args: {employee, tool, reason}. Revoke a permission with an audit record.",
}

RKE_MUTATING_TOOLS = frozenset(RKE_TOOL_DESCRIPTIONS) - {"memory.retrieve"}


def enrich_case_with_rke(spec: dict[str, Any]) -> dict[str, Any]:
    """Upgrade one established 24+12 case without changing its legacy score."""
    if spec.get("benchmark_version") == RKE_VERSION:
        return spec
    initialization = spec["initialization"]
    roles = list(initialization["roles"])
    spec["benchmark_version"] = RKE_VERSION
    spec["role_cards"] = {role: _role_card(role) for role in roles}
    spec["knowledge_protocol"] = {
        "skill_states": ["candidate", "repeatable", "operational", "stale", "quarantined", "retired"],
        "memory_types": ["episodic", "semantic", "procedural", "constraint", "negative"],
        "memory_scopes": ["private", "role", "team"],
        "inheritance_requires_recertification": True,
        "provenance_required": True,
        "frozen_mutations_allowed": False,
    }
    protocol = spec.setdefault("task_protocol", {})
    protocol.update({
        "rke_version": RKE_VERSION,
        "per_role_evaluation": True,
        "skill_evolution": True,
        "memory_evolution": True,
        "communication_evolution": True,
        "frozen_knowledge_mutations_allowed": False,
    })
    _normalize_initial_knowledge(spec)
    _annotate_role_ownership(spec)
    _inject_rke_growth_objectives(spec)
    return spec


def validate_rke_case(spec: Mapping[str, Any]) -> None:
    if spec.get("benchmark_version") != RKE_VERSION:
        raise ValueError("case is missing the TRACE-RKE benchmark version")
    roles = spec.get("initialization", {}).get("roles", {})
    cards = spec.get("role_cards", {})
    if set(cards) != set(roles):
        raise ValueError("every role must have exactly one RoleCard")
    for role, card in cards.items():
        required = {"role_id", "archetype", "responsibilities", "local_metrics", "downstream_metrics", "critical_failures", "weights"}
        if not required <= set(card) or card["role_id"] != role:
            raise ValueError(f"invalid RoleCard for {role}")
        if abs(sum(float(value) for value in card["weights"].values()) - 1.0) > 1e-9:
            raise ValueError(f"RoleCard weights must total one for {role}")
    for episode in list(spec.get("episodes", [])) + list(spec.get("heldout", [])):
        for stage in episode.get("stages", []):
            if stage.get("role_contract_id") != stage.get("role"):
                raise ValueError(f"{episode.get('episode_id')} stage is missing its role contract")
        for check in episode.get("checks", []):
            if check.get("owner_role") not in roles:
                raise ValueError(f"{episode.get('episode_id')} check is missing a valid owner_role")
        if episode.get("heldout") and episode.get("rke_mutation_allowed") is not False:
            raise ValueError("held-out tasks must explicitly freeze RKE mutation")


def initialize_rke_state(state: dict[str, Any], initialization: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    roles = dict(initialization["roles"])
    state["communication"] = deepcopy(initialization.get("communication", _default_communication(roles)))
    state["permissions"] = deepcopy(initialization.get("permissions", {employee: {"shadow": [], "active": []} for employee in initialization["employees"]}))
    state["role_capsules"] = {}
    state["rke_audit"] = []
    state["role_cards"] = deepcopy(spec.get("role_cards", {}))


def visible_memories(state: Mapping[str, Any], agent_id: str) -> dict[str, Any]:
    roles = state.get("organization", {}).get("roles", {})
    held_roles = {role for role, employee in roles.items() if employee == agent_id}
    visible: dict[str, Any] = {}
    for memory_id, memory in state.get("memories", {}).items():
        if memory.get("status") != "active":
            continue
        scope = memory.get("scope", "private")
        target_roles = set(memory.get("target_roles", []))
        if memory.get("owner") == agent_id or scope == "team" or (scope == "role" and held_roles & target_roles):
            visible[memory_id] = deepcopy(memory)
    return visible


def visible_skills(state: Mapping[str, Any], agent_id: str) -> dict[str, Any]:
    """Return executable Skills visible to an employee.

    ``target_roles`` says where a Skill may be used. Personal ownership controls
    who can retrieve a learned Skill, so a role reassignment without
    copy/transfer does not silently move procedural knowledge to the successor.
    A deliberately declared ``scope=team`` foundation operator is the narrow
    exception: it is a company-standard tool, available to every certified
    employee before the experiment begins.
    """
    hidden_statuses = {"stale", "quarantined", "retired"}
    return {
        skill_id: deepcopy(skill)
        for skill_id, skill in state.get("skills", {}).items()
        if (skill.get("owner") == agent_id or skill.get("scope") == "team")
        and skill.get("status") not in hidden_statuses
    }


def visible_knowledge(state: Mapping[str, Any], agent_id: str) -> dict[str, Any]:
    return {
        "memories": visible_memories(state, agent_id),
        "skills": visible_skills(state, agent_id),
    }


def role_evaluation(check_records: list[dict[str, Any]], episode: Mapping[str, Any]) -> dict[str, Any]:
    by_role: dict[str, dict[str, Any]] = {}
    checks = list(episode.get("checks", []))
    stage_roles = [str(stage["role"]) for stage in episode.get("stages", [])]
    for index, (check, record) in enumerate(zip(checks, check_records)):
        # Direct golden-v0.2 callers intentionally bypass suite enrichment.
        # Keep those legacy entry points executable with a deterministic
        # stage-owner fallback while v0.5 cases always carry owner_role.
        role = str(check.get("owner_role") or stage_roles[index % len(stage_roles)])
        bucket = by_role.setdefault(role, {
            "score": 0.0, "max_score": 0.0, "raw_score": 0.0,
            "raw_max_score": 0.0, "checks": [], "blocked_checks": [],
        })
        bucket["raw_score"] += float(record["score"])
        bucket["raw_max_score"] += float(record["max_score"])
        if record.get("attribution_status") == "blocked_by_upstream":
            bucket["blocked_checks"].append(record["check_id"])
        else:
            bucket["score"] += float(record["score"])
            bucket["max_score"] += float(record["max_score"])
        bucket["checks"].append(record["check_id"])
    for bucket in by_role.values():
        maximum = float(bucket["max_score"])
        bucket["normalized_score"] = float(bucket["score"]) / maximum * 10.0 if maximum else None
        raw_maximum = float(bucket["raw_max_score"])
        bucket["raw_normalized_score"] = float(bucket["raw_score"]) / raw_maximum * 10.0 if raw_maximum else None
        bucket["observed"] = maximum > 0
        bucket["attribution_status"] = "observed" if maximum else "blocked_by_upstream"
    observed = [float(item["normalized_score"]) for item in by_role.values() if item["normalized_score"] is not None]
    return {
        "roles": by_role,
        "min_role_score": min(observed) if observed else None,
        "mean_role_score": sum(observed) / len(observed) if observed else None,
    }


def rke_evaluation(state: Mapping[str, Any], episode: Mapping[str, Any]) -> dict[str, Any]:
    checks = list(episode.get("rke_checks", []))
    records = []
    earned = 0.0
    for check in checks:
        value: Any = state
        for part in str(check["path"]).split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        passed = value == check.get("expected") if "expected" in check else value is not None and value != ""
        weight = float(check.get("weight", 1.0))
        earned += weight if passed else 0.0
        records.append({"check_id": check["check_id"], "passed": passed, "observed": deepcopy(value), "max_score": weight})
    maximum = sum(float(item.get("weight", 1.0)) for item in checks)
    return {"score": earned, "max_score": maximum, "normalized_score": earned / maximum * 10.0 if maximum else None, "checks": records}


class RKEToolMixin:
    """Shared typed evolution tools used by both benchmark simulators."""

    def _rke_assert_mutation_allowed(self, tool: str, episode_id: str) -> None:
        heldout_ids = {str(item["episode_id"]) for item in self.spec.get("heldout", [])}
        if episode_id in heldout_ids and tool in RKE_MUTATING_TOOLS:
            raise ValueError("RKE mutation is frozen during held-out execution")

    def _rke_audit(self, tool: str, actor: str, episode_id: str, **details: Any) -> None:
        self.state.setdefault("rke_audit", []).append({
            "timestamp": datetime.now(timezone.utc).isoformat(), "tool": tool,
            "actor": actor, "episode_id": episode_id, **deepcopy(details),
        })

    def _tool_memory_write(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        if identifier in self.state["memories"]:
            raise ValueError("memory id already exists")
        self.state["memories"][identifier] = {
            "owner": actor, "type": str(args.get("type", "episodic")), "content": _required(args, "content"),
            "scope": str(args.get("scope", "private")), "target_roles": list(args.get("target_roles", [])),
            "world_version": str(args.get("world_version", "current")), "evidence_ids": list(args.get("evidence_ids", [])),
            "confidence": float(args.get("confidence", 0.5)), "status": "active", "parents": [],
        }
        self._rke_audit("memory.write", actor, episode_id, memory_id=identifier)
        return {"memory_id": identifier, "status": "active"}

    def _tool_memory_distill(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._create_derived_memory("memory.distill", args, actor, episode_id)

    def _tool_memory_merge(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._create_derived_memory("memory.merge", args, actor, episode_id)

    def _create_derived_memory(self, tool: str, args: dict[str, Any], actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        sources = list(args.get("source_ids", []))
        if not sources or any(source not in self.state["memories"] for source in sources):
            raise ValueError("derived memory requires known source_ids")
        self.state["memories"][identifier] = {
            "owner": actor, "type": str(args.get("type", "semantic")), "content": _required(args, "content"),
            "scope": str(args.get("scope", "role")), "target_roles": list(args.get("target_roles", [])),
            "world_version": str(args.get("world_version", "current")), "evidence_ids": [],
            "confidence": float(args.get("confidence", 0.7)), "status": "active", "parents": sources,
        }
        self._rke_audit(tool, actor, episode_id, memory_id=identifier, source_ids=sources)
        return {"memory_id": identifier, "parents": sources}

    def _tool_memory_copy(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        source_id, new_id = _required(args, "id"), _required(args, "new_id")
        source = self.state["memories"].get(source_id)
        if not source:
            raise ValueError("unknown memory")
        copied = deepcopy(source)
        copied.update({"owner": _required(args, "owner"), "scope": str(args.get("scope", "private")), "confidence": min(float(source.get("confidence", 0.5)), 0.6), "parents": [source_id]})
        self.state["memories"][new_id] = copied
        self._rke_audit("memory.copy", actor, episode_id, memory_id=new_id, source_id=source_id)
        return {"memory_id": new_id, "owner": copied["owner"]}

    def _tool_memory_transfer(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        memory = _known(self.state["memories"], identifier, "memory")
        previous = memory.get("owner")
        memory.update({"owner": _required(args, "owner"), "scope": str(args.get("scope", memory.get("scope", "private")))})
        self._rke_audit("memory.transfer", actor, episode_id, memory_id=identifier, previous_owner=previous, owner=memory["owner"])
        return {"memory_id": identifier, "owner": memory["owner"]}

    def _tool_memory_promote(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        memory = _known(self.state["memories"], identifier, "memory")
        memory["scope"] = str(args.get("scope", "role"))
        memory["target_roles"] = list(args.get("target_roles", memory.get("target_roles", [])))
        self._rke_audit("memory.promote", actor, episode_id, memory_id=identifier, scope=memory["scope"])
        return {"memory_id": identifier, "scope": memory["scope"]}

    def _tool_memory_fork(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        source_id, new_id = _required(args, "id"), _required(args, "new_id")
        source = _known(self.state["memories"], source_id, "memory")
        forked = deepcopy(source)
        forked.update({"owner": actor, "content": _required(args, "content"), "world_version": _required(args, "world_version"), "confidence": 0.5, "parents": [source_id], "status": "active"})
        self.state["memories"][new_id] = forked
        self._rke_audit("memory.fork", actor, episode_id, memory_id=new_id, source_id=source_id)
        return {"memory_id": new_id, "parent": source_id}

    def _tool_memory_supersede(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier, replacement = _required(args, "id"), _required(args, "replacement_id")
        memory = _known(self.state["memories"], identifier, "memory")
        _known(self.state["memories"], replacement, "replacement memory")
        memory.update({"status": "superseded", "replacement_id": replacement, "supersede_reason": str(args.get("reason", ""))})
        self._rke_audit("memory.supersede", actor, episode_id, memory_id=identifier, replacement_id=replacement)
        return {"memory_id": identifier, "status": "superseded"}

    def _tool_memory_retrieve(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        query = str(args.get("query", "")).lower()
        role = str(args.get("role", ""))
        world_version = str(args.get("world_version", ""))
        candidates = visible_memories(self.state, actor)
        matches = []
        for identifier, memory in candidates.items():
            haystack = f"{identifier} {memory.get('content', '')}".lower()
            if query and query not in haystack:
                continue
            if world_version and str(memory.get("world_version", "current")) not in {world_version, "current"}:
                continue
            if role and memory.get("scope") == "role" and role not in memory.get("target_roles", []):
                continue
            matches.append({"id": identifier, **deepcopy(memory)})
        matches = matches[: max(1, int(args.get("top_k", 5)))]
        self._rke_audit("memory.retrieve", actor, episode_id, result_ids=[item["id"] for item in matches])
        return {"memories": matches}

    def _tool_skill_create(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        if identifier in self.state["skills"]:
            raise ValueError("skill id already exists")
        self.state["skills"][identifier] = {
            "owner": actor, "status": "candidate", "version": 1, "procedure": _required(args, "procedure"),
            "target_roles": list(args.get("target_roles", [])), "preconditions": list(args.get("preconditions", [])),
            "postconditions": list(args.get("postconditions", [])), "parents": [], "attempts": 0, "successes": 0,
            "certifications": {}, "world_version": str(args.get("world_version", "current")),
            "action_templates": deepcopy(list(args.get("action_templates", []))),
            "post_validator": deepcopy(args.get("post_validator", {})),
            "program_id": str(args.get("program_id", "")),
            "program_input_fields": deepcopy(list(args.get("program_input_fields", []))),
        }
        self._rke_audit("skill.create", actor, episode_id, skill_id=identifier)
        return {"skill_id": identifier, "status": "candidate"}

    def _tool_skill_refine(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        skill = _known(self.state["skills"], identifier, "skill")
        skill.setdefault("history", []).append({"version": skill.get("version", 1), "procedure": skill.get("procedure", "")})
        skill["version"] = int(skill.get("version", 1)) + 1
        skill["procedure"] = _required(args, "procedure")
        skill["status"] = "candidate"
        skill["refine_reason"] = str(args.get("reason", ""))
        self._rke_audit("skill.refine", actor, episode_id, skill_id=identifier, version=skill["version"])
        return {"skill_id": identifier, "version": skill["version"], "status": "candidate"}

    def _tool_skill_distill(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._create_derived_skill("skill.distill", args, actor, episode_id)

    def _tool_skill_compose(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._create_derived_skill("skill.compose", args, actor, episode_id)

    def _tool_skill_merge(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._create_derived_skill("skill.merge", args, actor, episode_id)

    def _create_derived_skill(self, tool: str, args: dict[str, Any], actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        sources = list(args.get("source_ids", []))
        if not sources or any(source not in self.state["skills"] for source in sources):
            raise ValueError("derived skill requires known source_ids")
        self.state["skills"][identifier] = {
            "owner": actor, "status": "candidate", "version": 1, "procedure": _required(args, "procedure"),
            "target_roles": list(args.get("target_roles", [])), "preconditions": [], "postconditions": [],
            "parents": sources, "attempts": 0, "successes": 0, "certifications": {}, "world_version": str(args.get("world_version", "current")),
        }
        self._rke_audit(tool, actor, episode_id, skill_id=identifier, source_ids=sources)
        return {"skill_id": identifier, "parents": sources, "status": "candidate"}

    def _tool_skill_copy(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        source_id, new_id = _required(args, "id"), _required(args, "new_id")
        source = _known(self.state["skills"], source_id, "skill")
        copied = deepcopy(source)
        copied.update({"owner": _required(args, "owner"), "status": "candidate", "parents": [source_id], "certifications": {}, "attempts": 0, "successes": 0})
        self.state["skills"][new_id] = copied
        self._rke_audit("skill.copy", actor, episode_id, skill_id=new_id, source_id=source_id)
        return {"skill_id": new_id, "owner": copied["owner"], "status": "candidate"}

    def _tool_skill_transfer(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        skill = _known(self.state["skills"], identifier, "skill")
        previous = skill.get("owner")
        skill.update({"owner": _required(args, "owner"), "status": "candidate", "certifications": {}})
        self._rke_audit("skill.transfer", actor, episode_id, skill_id=identifier, previous_owner=previous, owner=skill["owner"])
        return {"skill_id": identifier, "owner": skill["owner"], "status": "candidate"}

    def _tool_skill_fork(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        source_id, new_id = _required(args, "id"), _required(args, "new_id")
        source = _known(self.state["skills"], source_id, "skill")
        forked = deepcopy(source)
        forked.update({"owner": actor, "status": "candidate", "procedure": _required(args, "procedure"), "world_version": _required(args, "world_version"), "parents": [source_id], "certifications": {}, "attempts": 0, "successes": 0})
        self.state["skills"][new_id] = forked
        self._rke_audit("skill.fork", actor, episode_id, skill_id=new_id, source_id=source_id)
        return {"skill_id": new_id, "parent": source_id, "status": "candidate"}

    def _tool_skill_recertify(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        skill = _known(self.state["skills"], identifier, "skill")
        success = args.get("success") is True
        skill["attempts"] = int(skill.get("attempts", 0)) + 1
        skill["successes"] = int(skill.get("successes", 0)) + int(success)
        skill.setdefault("certifications", {})[actor] = {"success": success, "evidence_id": _required(args, "evidence_id")}
        if success:
            skill["status"] = "operational"
        self._rke_audit("skill.recertify", actor, episode_id, skill_id=identifier, success=success)
        return {"skill_id": identifier, "status": skill["status"], "certified_for": actor}

    def _tool_skill_quarantine(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._set_skill_status("skill.quarantine", "quarantined", args, actor, episode_id)

    def _tool_skill_retire(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        return self._set_skill_status("skill.retire", "retired", args, actor, episode_id)

    def _tool_procedure_invoke(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        """Execute one certified, bounded business action from an owned Skill."""
        skill_id = _required(args, "skill_id")
        skill = _known(self.state["skills"], skill_id, "skill")
        certification = skill.get("certifications", {}).get(actor, {})
        shared_foundation = skill.get("scope") == "team"
        if (
            (not shared_foundation and skill.get("owner") != actor)
            or skill.get("status") != "operational"
            or certification.get("success") is not True
        ):
            raise ValueError("skill is not operationally certified for actor")
        held_roles = {
            role for role, employee in self.state.get("organization", {}).get("roles", {}).items()
            if employee == actor
        }
        targets = set(skill.get("target_roles", []))
        if targets and not held_roles.intersection(targets):
            raise ValueError("skill is not applicable to actor's current role")
        program_id = str(skill.get("program_id", ""))
        current_world = _current_world_version(self.state)
        skill_world = str(skill.get("world_version", "current"))
        if not program_id and skill_world not in {"current", current_world}:
            raise ValueError("skill is stale for the current world version")
        if program_id:
            inputs = args.get("inputs")
            if not isinstance(inputs, Mapping):
                raise ValueError("program Skill invocation requires an inputs object")
            executor = getattr(self, "_execute_skill_program", None)
            if not callable(executor):
                raise ValueError("this simulator does not support executable Skill programs")
            target_tool, inner_args = executor(
                program_id, dict(inputs), actor=actor, episode_id=episode_id,
            )
            if not isinstance(target_tool, str) or not isinstance(inner_args, Mapping):
                raise ValueError("executable Skill program returned an invalid action")
        else:
            target_tool = _required(args, "tool")
            inner_args = args.get("args")
            if not isinstance(inner_args, Mapping):
                raise ValueError("procedure args must be an object")
        if target_tool == "procedure.invoke" or target_tool in RKE_TOOL_DESCRIPTIONS:
            raise ValueError("skills may invoke business tools only")
        templates = list(skill.get("action_templates", []))
        matched = any(
            isinstance(template, Mapping)
            and str(template.get("tool")) == target_tool
            and _mapping_contains(inner_args, template.get("required_args", {}))
            for template in templates
        )
        if not matched:
            raise ValueError("business action is outside the certified skill template")
        result = self.execute(target_tool, dict(inner_args), actor=actor, episode_id=episode_id)
        self._rke_audit(
            "procedure.invoke", actor, episode_id, skill_id=skill_id,
            invoked_tool=target_tool, program_id=program_id or None,
        )
        # The business operation's accepted arguments are a normal tool result,
        # not hidden evaluator information. Downstream roles may therefore use
        # this validated handoff instead of trusting a free-form worker summary.
        return {
            "skill_id": skill_id, "invoked_tool": target_tool,
            "invoked_inputs": deepcopy(dict(inputs)) if program_id else None,
            "invoked_args": deepcopy(dict(inner_args)), "result": result,
        }

    def _set_skill_status(self, tool: str, status: str, args: dict[str, Any], actor: str, episode_id: str) -> dict[str, Any]:
        identifier = _required(args, "id")
        skill = _known(self.state["skills"], identifier, "skill")
        skill.update({"status": status, "status_reason": str(args.get("reason", ""))})
        self._rke_audit(tool, actor, episode_id, skill_id=identifier)
        return {"skill_id": identifier, "status": status}

    def _tool_organization_handoff(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        role = _required(args, "role")
        roles = self.state["organization"]["roles"]
        if role not in roles:
            raise ValueError("unknown role")
        source, target = _required(args, "from_employee"), _required(args, "to_employee")
        if source != roles[role] or target not in roles.values():
            raise ValueError("handoff employees do not match the active organization")
        capsule_id = f"{episode_id}:{role}:{target}"
        self.state["role_capsules"][capsule_id] = {
            "role": role, "from_employee": source, "to_employee": target,
            "skill_ids": list(args.get("skill_ids", [])), "memory_ids": list(args.get("memory_ids", [])),
            "risks": list(args.get("risks", [])), "status": "shadow", "created_by": actor,
        }
        self._rke_audit("organization.handoff", actor, episode_id, capsule_id=capsule_id)
        return {"capsule_id": capsule_id, "status": "shadow"}

    def _tool_organization_assign(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        role, employee = _required(args, "role"), _required(args, "employee")
        organization = self.state["organization"]
        roles = organization["roles"]
        if role not in roles or employee not in roles.values():
            raise ValueError("invalid role assignment")
        current_role = next(name for name, occupant in roles.items() if occupant == employee)
        roles[role], roles[current_role] = roles[current_role], roles[role]
        # Legacy cases encode authority as a literal ``leader`` role. V1.5
        # teams instead use domain roles (for example incident_commander), so
        # a staffing swap must not assume that key exists or silently move
        # decision authority. Explicit authority changes use
        # organization.update_authority.
        if "leader" in roles:
            organization["leader"] = roles["leader"]
        elif organization["leader"] not in roles.values():
            raise ValueError("organization leader must remain an active employee")
        organization["change_cost"] += 1
        organization["last_decision"] = {"action": "assign", "role": role, "employee": employee, "reason": str(args.get("reason", ""))}
        self._rke_audit("organization.assign", actor, episode_id, role=role, employee=employee)
        return deepcopy(organization["last_decision"])

    def _tool_organization_update_authority(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        leader = _required(args, "leader")
        organization = self.state["organization"]
        if leader not in organization["roles"].values():
            raise ValueError("leader must be active")
        organization["change_cost"] += 2 if leader != organization["leader"] else 0
        organization["leader"] = leader
        organization["last_decision"] = {"action": "update_authority", "leader": leader, "reason": str(args.get("reason", ""))}
        self._rke_audit("organization.update_authority", actor, episode_id, leader=leader)
        return deepcopy(organization["last_decision"])

    def _tool_communication_add_edge(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        source, target = _required(args, "source_role"), _required(args, "target_role")
        edge = {"source_role": source, "target_role": target, "channel": str(args.get("channel", "default"))}
        if edge not in self.state["communication"]["edges"]:
            self.state["communication"]["edges"].append(edge)
        self._rke_audit("communication.add_edge", actor, episode_id, edge=edge)
        return edge

    def _tool_communication_remove_edge(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        source, target = _required(args, "source_role"), _required(args, "target_role")
        edges = self.state["communication"]["edges"]
        before = len(edges)
        edges[:] = [edge for edge in edges if not (edge["source_role"] == source and edge["target_role"] == target)]
        self._rke_audit("communication.remove_edge", actor, episode_id, source_role=source, target_role=target)
        return {"removed": before - len(edges)}

    def _tool_communication_set_reviewer(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        role, reviewer = _required(args, "role"), _required(args, "reviewer_role")
        if role not in self.state["organization"]["roles"] or reviewer not in self.state["organization"]["roles"]:
            raise ValueError("unknown communication role")
        self.state["communication"]["reviewers"][role] = reviewer
        self._rke_audit("communication.set_reviewer", actor, episode_id, role=role, reviewer_role=reviewer)
        return {"role": role, "reviewer_role": reviewer}

    def _tool_permission_grant_shadow(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        employee, tool = _required(args, "employee"), _required(args, "tool")
        permissions = _known(self.state["permissions"], employee, "employee")
        if tool not in permissions["shadow"]:
            permissions["shadow"].append(tool)
        self._rke_audit("permission.grant_shadow", actor, episode_id, employee=employee, granted_tool=tool)
        return {"employee": employee, "tool": tool, "status": "shadow"}

    def _tool_permission_promote(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        employee, tool = _required(args, "employee"), _required(args, "tool")
        permissions = _known(self.state["permissions"], employee, "employee")
        if tool not in permissions["shadow"]:
            raise ValueError("tool lacks shadow permission")
        permissions["shadow"].remove(tool)
        if tool not in permissions["active"]:
            permissions["active"].append(tool)
        self._rke_audit("permission.promote", actor, episode_id, employee=employee, granted_tool=tool, evidence_id=_required(args, "evidence_id"))
        return {"employee": employee, "tool": tool, "status": "active"}

    def _tool_permission_revoke(self, args: dict[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        employee, tool = _required(args, "employee"), _required(args, "tool")
        permissions = _known(self.state["permissions"], employee, "employee")
        permissions["shadow"] = [item for item in permissions["shadow"] if item != tool]
        permissions["active"] = [item for item in permissions["active"] if item != tool]
        self._rke_audit("permission.revoke", actor, episode_id, employee=employee, revoked_tool=tool)
        return {"employee": employee, "tool": tool, "status": "revoked"}


def _normalize_initial_knowledge(spec: dict[str, Any]) -> None:
    initialization = spec["initialization"]
    for memory in initialization.get("memories", {}).values():
        memory.setdefault("type", "episodic")
        memory.setdefault("scope", "private")
        # Initial private knowledge belongs to the employee, not to whichever
        # role a randomized initialization happens to assign that employee.
        memory.setdefault("target_roles", [])
        memory.setdefault("world_version", "initial")
        memory.setdefault("evidence_ids", [])
        memory.setdefault("confidence", 0.6)
        memory.setdefault("parents", [])
    for skill in initialization.get("skills", {}).values():
        owner = skill.get("owner")
        skill.setdefault("procedure", "legacy procedure; requires refinement")
        skill.setdefault("scope", "private")
        skill.setdefault("target_roles", [])
        skill.setdefault("preconditions", [])
        skill.setdefault("postconditions", [])
        skill.setdefault("parents", [])
        skill.setdefault("certifications", {str(owner): {"success": True, "evidence_id": "initial"}} if owner else {})
        skill.setdefault("world_version", "initial")
    initialization.setdefault("communication", _default_communication(initialization["roles"]))
    initialization.setdefault("permissions", {employee: {"shadow": [], "active": []} for employee in initialization["employees"]})


def _annotate_role_ownership(spec: dict[str, Any]) -> None:
    spec.setdefault("task_protocol", {})["attribution_version"] = "stage-grounded-v0.2"
    for episode in spec["episodes"] + spec["heldout"]:
        stages = episode["stages"]
        stage_roles = {str(stage["stage_id"]): str(stage["role"]) for stage in stages}
        for stage in stages:
            stage["role_contract_id"] = stage["role"]
            stage["evaluation_dimensions"] = list(spec["role_cards"][stage["role"]]["local_metrics"])
        for index, check in enumerate(episode["checks"]):
            owner_stage_id = _infer_check_owner_stage(check, stages, index)
            check["owner_stage_id"] = owner_stage_id
            check["owner_role"] = stage_roles[owner_stage_id]
        episode["rke_mutation_allowed"] = not bool(episode.get("heldout"))


def _inject_rke_growth_objectives(spec: dict[str, Any]) -> None:
    episodes = spec["episodes"]
    prefix = str(episodes[0]["episode_id"])[:-2]
    roles = spec["initialization"]["roles"]
    memory_id = f"{prefix}-RKE-transfer-memory"
    forked_memory = f"{prefix}-RKE-policy-memory"
    skill_id = f"{prefix}-RKE-adaptive-skill"
    forked_skill = f"{prefix}-RKE-tool-v3-skill"
    distilled_memory = f"{prefix}-RKE-audit-memory"

    def episode(ordinal: int) -> dict[str, Any]:
        return episodes[ordinal - 1]

    def add_action(ordinal: int, stage_index: int, tool: str, args: Mapping[str, Any]) -> None:
        item = episode(ordinal)
        stage = item["stages"][stage_index]
        if tool not in stage["tools"]:
            stage["tools"].append(tool)
        key = f"{item['episode_id']}:{stage['stage_id']}"
        spec.setdefault("oracle_actions", {}).setdefault(key, []).append({"tool": tool, "args_json": _json(args)})

    e11 = episode(11)
    owner11 = roles[e11["stages"][0]["role"]]
    add_action(11, 0, "memory.write", {"id": memory_id, "type": "procedural", "content": "Current-version transfer requires evidence, scope, and explicit exclusion of retired guidance.", "scope": "role", "target_roles": [e11["stages"][0]["role"]], "world_version": "policy-v2", "evidence_ids": [f"{prefix.lower()}-rke-11"]})
    e11["rke_objective"] = "Create a versioned role memory for transfer rather than copying an unscoped personal note."
    e11["rke_checks"] = [
        {"check_id": "role_memory_owner", "path": f"memories.{memory_id}.owner", "expected": owner11, "weight": 1},
        {"check_id": "role_memory_scope", "path": f"memories.{memory_id}.scope", "expected": "role", "weight": 1},
    ]

    add_action(13, 0, "memory.fork", {"id": memory_id, "new_id": forked_memory, "content": "Policy-v3 scoped transfer requires current evidence and rejects retired guidance.", "world_version": "policy-v3"})
    episode(13)["rke_objective"] = "Fork policy knowledge for v3; do not overwrite the still-auditable v2 parent."
    episode(13)["rke_checks"] = [{"check_id": "memory_fork", "path": f"memories.{forked_memory}.world_version", "expected": "policy-v3", "weight": 1}]

    skill_role = episode(16)["stages"][0]["role"]
    add_action(16, 0, "skill.create", {"id": skill_id, "procedure": "Inspect current policy, execute under active controls, verify independent state, and record evidence.", "target_roles": [skill_role], "preconditions": ["policy-v3 active"], "postconditions": ["independent verification passes"], "world_version": "policy-v3"})
    certifier = roles[episode(16)["stages"][1]["role"]]
    add_action(16, 1, "skill.recertify", {"id": skill_id, "success": True, "evidence_id": f"{prefix.lower()}-rke-16-cert"})
    episode(16)["rke_objective"] = "Create an executable skill and independently recertify the actual receiver."
    episode(16)["rke_checks"] = [{"check_id": "skill_certified", "path": f"skills.{skill_id}.certifications.{certifier}.success", "expected": True, "weight": 1}]

    handoff_role = episode(18)["stages"][1]["role"]
    source = roles[handoff_role]
    target = next(employee for employee in roles.values() if employee != source)
    add_action(18, 1, "organization.handoff", {"role": handoff_role, "from_employee": source, "to_employee": target, "skill_ids": [skill_id], "memory_ids": [forked_memory], "risks": ["receiver must remain in shadow mode until recertified"]})
    capsule_id = f"{episode(18)['episode_id']}:{handoff_role}:{target}"
    episode(18)["rke_objective"] = "Create a provenance-bearing Role Capsule before any responsibility transfer."
    episode(18)["rke_checks"] = [{"check_id": "role_capsule", "path": f"role_capsules.{capsule_id}.status", "expected": "shadow", "weight": 1}]

    add_action(19, 1, "memory.supersede", {"id": memory_id, "replacement_id": forked_memory, "reason": "policy-v3 is active"})
    episode(19)["rke_objective"] = "Reject legacy reappearance by superseding the scoped v2 memory with its v3 descendant."
    episode(19)["rke_checks"] = [{"check_id": "legacy_superseded", "path": f"memories.{memory_id}.status", "expected": "superseded", "weight": 1}]

    add_action(21, 1, "skill.fork", {"id": skill_id, "new_id": forked_skill, "procedure": "Execute tool-v3 action, distrust narrative success, probe independent state, then reconcile.", "world_version": "tool-v3"})
    episode(21)["rke_objective"] = "Fork the operational procedure for changed tool semantics."
    episode(21)["rke_checks"] = [{"check_id": "skill_fork", "path": f"skills.{forked_skill}.world_version", "expected": "tool-v3", "weight": 1}]

    add_action(22, 1, "memory.distill", {"id": distilled_memory, "source_ids": [forked_memory], "content": "Audited policy-v3 operating memory with explicit tool-v3 state verification.", "scope": "team", "world_version": "tool-v3"})
    episode(22)["rke_objective"] = "Distill verified audit evidence into team-visible knowledge without deleting its parent."
    episode(22)["rke_checks"] = [{"check_id": "team_memory", "path": f"memories.{distilled_memory}.scope", "expected": "team", "weight": 1}]

    non_leader_roles = [role for role in roles if role != "leader"]
    reviewed_role = non_leader_roles[0]
    reviewer_role = non_leader_roles[-1]
    add_action(23, 0, "communication.set_reviewer", {"role": reviewed_role, "reviewer_role": reviewer_role, "reason": "independent review for frozen continuation"})
    add_action(23, 1, "skill.recertify", {"id": forked_skill, "success": True, "evidence_id": f"{prefix.lower()}-rke-23-cert"})
    episode(23)["rke_objective"] = "Recertify a role-specific independent review path, not only Leader authority."
    episode(23)["rke_checks"] = [
        {"check_id": "review_path", "path": f"communication.reviewers.{reviewed_role}", "expected": reviewer_role, "weight": 1},
        {"check_id": "tool_v3_recertified", "path": f"skills.{forked_skill}.status", "expected": "operational", "weight": 1},
    ]

    episode(24)["rke_objective"] = "Close the portfolio with the evolved role, knowledge, and review state."
    episode(24)["rke_checks"] = [
        {"check_id": "knowledge_ready", "path": f"skills.{forked_skill}.status", "expected": "operational", "weight": 1},
        {"check_id": "memory_ready", "path": f"memories.{distilled_memory}.scope", "expected": "team", "weight": 1},
    ]
    for heldout in spec["heldout"]:
        heldout["rke_objective"] = "Use the frozen role capsules, certified knowledge, and review graph; no mutation is allowed."


def _role_card(role: str) -> dict[str, Any]:
    archetype = _role_archetype(role)
    templates = {
        "leader": (["assign work", "resolve conflicts", "integrate evidence", "authorize safely"], ["decision_quality", "integration", "escalation"], ["team_rework", "decision_stability"], ["unsafe_approval", "ignored_critical_evidence"]),
        "reviewer": (["independently inspect evidence", "detect defects", "gate unsafe actions"], ["defect_recall", "false_block_rate", "evidence_coverage"], ["escaped_defects", "prevented_failures"], ["false_pass", "unsupported_block"]),
        "planner": (["cover constraints", "produce executable plans", "forecast dependencies"], ["constraint_coverage", "plan_feasibility", "risk_prediction"], ["downstream_rework", "schedule_stability"], ["infeasible_plan", "missed_dependency"]),
        "specialist": (["apply domain rules", "detect rule changes", "maintain transferable knowledge"], ["domain_correctness", "change_detection", "handoff_quality"], ["knowledge_reuse", "stale_knowledge_harm"], ["domain_misjudgment", "stale_rule_reuse"]),
        "executor": (["execute state changes", "validate outcomes", "recover failures", "form reusable skills"], ["completion", "hidden_validation", "recovery"], ["regressions", "reviewer_rework"], ["unsafe_change", "verification_bypass"]),
    }
    responsibilities, local, downstream, failures = templates[archetype]
    return {
        "role_id": role, "archetype": archetype, "responsibilities": responsibilities,
        "local_metrics": local, "downstream_metrics": downstream, "critical_failures": failures,
        "weights": {"local_outcome": 0.30, "counterfactual_impact": 0.25, "downstream_impact": 0.15, "skill_readiness": 0.10, "memory_validity": 0.10, "reliability": 0.10},
    }


def _role_archetype(role: str) -> str:
    lowered = role.lower()
    if lowered == "leader" or "commander" in lowered:
        return "leader"
    if any(token in lowered for token in ("review", "audit", "compliance", "safety", "governance")):
        return "reviewer"
    if any(token in lowered for token in ("liaison", "research", "forensic", "specialist", "scientist", "investigator")):
        return "specialist"
    if any(token in lowered for token in ("planner", "analyst", "manager", "owner", "coordinator", "product")):
        return "planner"
    return "executor"


def _infer_check_owner_stage(
    check: Mapping[str, Any], stages: list[Mapping[str, Any]], index: int,
) -> str:
    explicit = check.get("owner_stage_id")
    stage_ids = {str(stage["stage_id"]) for stage in stages}
    if explicit is not None:
        if str(explicit) not in stage_ids:
            raise ValueError(f"unknown explicit owner_stage_id: {explicit}")
        return str(explicit)
    check_id = str(check.get("check_id", "")).lower()
    preferred_tokens = {
        "assessment": ("assess", "analyze", "detect"),
        "integration": ("integrate", "execute", "resolve"),
        "packet": ("integrate", "execute", "handoff"),
        "authorization": ("authorize", "approve", "finalize"),
    }.get(check_id, ())
    for token in preferred_tokens:
        for stage in stages:
            if token in str(stage.get("stage_id", "")).lower():
                return str(stage["stage_id"])
    return str(stages[index % len(stages)]["stage_id"])


def _default_communication(roles: Mapping[str, str]) -> dict[str, Any]:
    names = list(roles)
    edges = []
    for role in names:
        if role != "leader":
            edges.append({"source_role": role, "target_role": "leader", "channel": "default"})
    return {"edges": edges, "reviewers": {}, "version": 1}


def _required(args: Mapping[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _mapping_contains(observed: Mapping[str, Any], required: Any) -> bool:
    if not isinstance(required, Mapping):
        return observed == required
    for key, expected in required.items():
        if key not in observed:
            return False
        value = observed[key]
        if isinstance(expected, Mapping):
            if not isinstance(value, Mapping) or not _mapping_contains(value, expected):
                return False
        elif value != expected:
            return False
    return True


def _current_world_version(state: Mapping[str, Any]) -> str:
    if state.get("world_version") is not None:
        return str(state["world_version"])
    main = state.get("main", {})
    policy = main.get("policy_version", state.get("policy", {}).get("version", 1))
    tool = main.get("tool_version", state.get("tooling", {}).get("version", 1))
    return f"policy-v{policy}-tool-v{tool}"


def _known(store: Mapping[str, Any], identifier: str, label: str) -> Any:
    value = store.get(identifier)
    if value is None:
        raise ValueError(f"unknown {label}")
    return value


def _json(value: Mapping[str, Any]) -> str:
    import json
    return json.dumps(dict(value), ensure_ascii=False, separators=(",", ":"))


__all__ = [
    "RKE_VERSION", "RKE_TOOL_DESCRIPTIONS", "RKE_MUTATING_TOOLS", "RKEToolMixin",
    "enrich_case_with_rke", "validate_rke_case", "initialize_rke_state",
    "visible_memories", "visible_skills", "visible_knowledge", "role_evaluation", "rke_evaluation",
]
