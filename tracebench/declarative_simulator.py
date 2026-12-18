"""Constrained declarative simulator for the scalable TRACEBench case suite."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .agents import sanitize_public_context
from .rke import (
    RKE_TOOL_DESCRIPTIONS,
    RKEToolMixin,
    initialize_rke_state,
    rke_evaluation,
    role_evaluation,
    visible_knowledge,
)


COMMON_TOOL_DESCRIPTIONS: dict[str, str] = {
    "evidence.record": "args: {\"id\": string, \"value\": JSON value}. Record a supported fact.",
    "artifact.write": "args: {\"id\": string, \"content\": string}. Save a public handoff artifact.",
    "document.write": "args: {\"id\": string, \"version\": integer, \"content\": string}. Write a versioned document.",
    "document.search": "args: {\"query\": string}. Search documents currently visible to the active role; returns document ids and short excerpts.",
    "document.read": "args: {\"id\": string}. Read one document currently visible to the active role.",
    "memory.quarantine": "args: {\"id\": memory id, \"reason\": string}. Remove stale memory from active retrieval.",
    "skill.record": "args: {\"id\": skill id, \"success\": boolean}. Record one verified skill attempt.",
    "skill.validate": "args: {\"id\": skill id}. Promote a repeatable skill after two successful attempts.",
    "skill.update": "args: {\"id\": skill id, \"version\": integer, \"reason\": string}. Adapt a validated skill after a change.",
    "organization.keep": "args: {\"reason\": string}. Keep the current organization when evidence does not justify change.",
    "organization.update": "args: {\"swap_roles\": [[role1, role2]], \"leader\": employee id, \"reason\": string}. Apply a selective organization change.",
    "approval.grant": "args: {\"kind\": string}. Grant a named approval supported by private evidence.",
    "heldout.submit": "args: {\"answer\": one visible decision option}. Submit one frozen transfer decision.",
    "procedure.invoke": "args: either {\"skill_id\": string, \"tool\": string, \"args\": object} for a bounded template or {\"skill_id\": string, \"inputs\": object} for a certified executable Skill. Inputs must be explicitly supplied; the program cannot read hidden evaluator state.",
}
COMMON_TOOL_DESCRIPTIONS.update(RKE_TOOL_DESCRIPTIONS)


class DeclarativeCaseSimulator(RKEToolMixin):
    """Execute only predeclared domain tools and their validated state effects."""

    def __init__(self, spec: Mapping[str, Any], workspace: str | Path) -> None:
        self.spec = deepcopy(dict(spec))
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.state = deepcopy(self.spec["initial_state"])
        initialization = deepcopy(self.spec["initialization"])
        self.state["memories"] = initialization["memories"]
        self.state["skills"] = initialization["skills"]
        self.state["documents"] = initialization["documents"]
        self.state["organization"] = {
            "leader": initialization["leader"],
            "roles": initialization["roles"],
            "last_decision": None,
            "change_cost": 0,
        }
        initialize_rke_state(self.state, initialization, self.spec)

    def public_state(self, episode_id: str) -> dict[str, Any]:
        state = deepcopy(self.state)
        state.pop("memories", None)
        state.pop("skills", None)
        state.pop("heldout_results", None)
        protocol = self.spec.get("experimental_protocol", {})
        if isinstance(protocol, Mapping) and protocol.get("document_access_controlled"):
            state.pop("documents", None)
        state["episode_id"] = episode_id
        return sanitize_public_context(state)

    def agent_memories(self, agent_id: str) -> dict[str, Any]:
        return visible_knowledge(self.state, agent_id)

    def tool_docs(self, tools: list[str], *, episode_id: str | None = None) -> dict[str, Any]:
        contracts = self.spec["tool_contracts"]
        docs: dict[str, Any] = {}
        for tool in tools:
            if tool in COMMON_TOOL_DESCRIPTIONS:
                docs[tool] = COMMON_TOOL_DESCRIPTIONS[tool]
            elif tool in contracts:
                contract = (
                    _episode_contract(contracts[tool], episode_id)
                    if episode_id is not None else deepcopy(dict(contracts[tool]))
                )
                docs[tool] = {
                    "description": str(contract["description"]),
                    # Expose the callable interface, never evaluator gold values.
                    "input_schema": _argument_shape(contract.get("required_args", {})),
                }
            else:
                raise ValueError(f"unknown suite tool: {tool}")
        return docs

    def apply_business_change(self, change: Mapping[str, Any] | None) -> None:
        if not change:
            return
        updates = change.get("updates")
        if isinstance(updates, list):
            for update in updates:
                self._set_path(str(update["path"]), deepcopy(update["value"]))
            return
        self._set_path(str(change["path"]), deepcopy(change["value"]))

    def execute(self, tool: str, args: Mapping[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        self._rke_assert_mutation_allowed(tool, episode_id)
        if tool in self.spec["tool_contracts"]:
            return self._execute_contract(tool, dict(args), episode_id=episode_id)
        method = getattr(self, "_tool_" + tool.replace(".", "_"), None)
        if method is None:
            raise ValueError(f"unknown suite tool: {tool}")
        result = method(dict(args), actor=actor, episode_id=episode_id)
        if not isinstance(result, dict):
            raise TypeError("suite tool result must be an object")
        return result

    def evaluate(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        earned = 0.0
        for check in episode["checks"]:
            passed, observed = self._evaluate_check(check, str(episode["episode_id"]))
            score = float(check["weight"]) if passed else 0.0
            earned += score
            records.append({
                "check_id": check["check_id"], "passed": passed, "score": score,
                "max_score": float(check["weight"]), "observed": observed,
            })
        result = {"score": earned, "max_score": 10.0, "success": earned >= 8.0, "checks": records}
        result["per_role"] = role_evaluation(records, episode)
        result["rke"] = rke_evaluation(self.state, episode)
        return result

    def apply_learning(self, episode: Mapping[str, Any], evaluation: Mapping[str, Any]) -> None:
        if episode.get("heldout") or not evaluation.get("success"):
            return
        roles = self.state["organization"]["roles"]
        for item in episode.get("learning_on_success", []):
            kind = item["kind"]
            if kind == "memory":
                owner = roles[item["owner_role"]]
                self.state["memories"].setdefault(item["id"], {
                    "owner": owner, "status": "active", "content": item["content"],
                })
            elif kind == "skill":
                owner = roles[item["owner_role"]]
                skill = self.state["skills"].setdefault(item["id"], {
                    "owner": owner, "status": "candidate", "version": 1,
                    "successes": 0, "attempts": 0,
                })
                skill["attempts"] += 1
                skill["successes"] += 1
            elif kind == "document":
                self.state["documents"].setdefault(item["id"], {
                    "version": 1, "author": "environment", "content": item["content"], "status": "active",
                })

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.state)

    def restore_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        self.state = deepcopy(dict(snapshot))

    def _execute_contract(self, tool: str, args: dict[str, Any], *, episode_id: str) -> dict[str, Any]:
        contract = _episode_contract(self.spec["tool_contracts"][tool], episode_id)
        if not _mapping_contains(args, contract.get("required_args", {})):
            raise ValueError("tool arguments do not satisfy the declared contract")
        for path, expected in contract.get("requires_state", {}).items():
            observed = self._get_path(path)
            if expected == "__exists__":
                if observed is None or observed == "":
                    raise ValueError("tool prerequisite is not satisfied")
                continue
            if observed != expected:
                raise ValueError("tool prerequisite is not satisfied")
        for effect in contract.get("effects", []):
            self._set_path(str(effect["path"]), deepcopy(effect["value"]))
        return {"tool": tool, "accepted": True, "effects": len(contract.get("effects", []))}

    def _execute_skill_program(
        self, program_id: str, inputs: dict[str, Any], *, actor: str, episode_id: str,
    ) -> tuple[str, dict[str, Any]]:
        """Execute a v1.1 Skill program without exposing this case's hidden contract."""
        from .research_v11_programs import execute_skill_program

        del actor, episode_id
        return execute_skill_program(program_id, inputs)

    def _evaluate_check(self, check: Mapping[str, Any], episode_id: str) -> tuple[bool, Any]:
        kind = str(check["kind"])
        if kind == "document_contains":
            document = self.state["documents"].get(check["doc_id"], {})
            content = str(document.get("content", "")).lower()
            missing = [term for term in check["terms"] if str(term).lower() not in content]
            return not missing, {"document": check["doc_id"], "missing_terms": missing}
        if kind == "skill_attempts":
            observed = self.state["skills"].get(check["skill_id"], {}).get("attempts", 0)
            return observed >= check["minimum"], observed
        if kind == "skill_status":
            observed = self.state["skills"].get(check["skill_id"], {}).get("status")
            return observed == check["expected"], observed
        if kind == "skill_version":
            observed = self.state["skills"].get(check["skill_id"], {}).get("version", 0)
            return observed >= check["minimum"], observed
        if kind == "memory_status":
            observed = self.state["memories"].get(check["memory_id"], {}).get("status")
            return observed == check["expected"], observed
        if kind == "heldout_equals":
            observed = self.state["heldout_results"].get(episode_id)
            return observed == check["expected"], observed
        observed = self._get_path(str(check.get("path", "")))
        if kind == "state_equals":
            return observed == check["expected"], observed
        if kind == "state_exists":
            return observed is not None and observed != "", observed
        if kind == "state_exists_with_prerequisite":
            prerequisite = self._get_path(str(check["prerequisite_path"]))
            present = observed is not None and observed != ""
            return present and prerequisite == check["prerequisite_expected"], {
                "value": observed, "prerequisite": prerequisite,
            }
        if kind == "number_max":
            valid = isinstance(observed, (int, float)) and not isinstance(observed, bool)
            return valid and observed <= check["maximum"], observed
        if kind == "number_min":
            valid = isinstance(observed, (int, float)) and not isinstance(observed, bool)
            return valid and observed >= check["minimum"], observed
        raise ValueError(f"unsupported suite check: {kind}")

    def _tool_evidence_record(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        self.state["evidence"][identifier] = deepcopy(args.get("value"))
        return {"recorded": identifier}

    def _tool_artifact_write(self, args: dict[str, Any], *, episode_id: str, **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        content = _required_string(args, "content")
        self.state["artifacts"][identifier] = content
        self.state["artifacts"][f"{episode_id}_handoff_or_recertify"] = content
        return {"artifact_id": identifier}

    def _tool_document_write(self, args: dict[str, Any], *, actor: str, **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        version = int(args.get("version", 1))
        content = _required_string(args, "content")
        self.state["documents"][identifier] = {
            "version": version, "author": actor, "content": content, "status": "active",
        }
        return {"document_id": identifier, "version": version}

    def _tool_document_search(
        self, args: dict[str, Any], *, actor: str, episode_id: str, **_: Any,
    ) -> dict[str, Any]:
        query = _required_string(args, "query").lower()
        terms = {term for term in query.replace("_", " ").replace("-", " ").split() if term}
        matches: list[dict[str, Any]] = []
        for identifier, document in sorted(self.state["documents"].items()):
            if not self._document_visible_to_actor(document, actor, episode_id):
                continue
            title = str(document.get("title", identifier))
            content = str(document.get("content", ""))
            haystack = f"{identifier} {title} {content}".lower()
            if terms and not any(term in haystack for term in terms):
                continue
            matches.append({
                "id": identifier,
                "title": title,
                "version": int(document.get("version", 1)),
                "excerpt": content[:260],
            })
        return {"query": query, "documents": matches[:8]}

    def _tool_document_read(
        self, args: dict[str, Any], *, actor: str, episode_id: str, **_: Any,
    ) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        document = self.state["documents"].get(identifier)
        if not isinstance(document, Mapping):
            raise ValueError("unknown document")
        if not self._document_visible_to_actor(document, actor, episode_id):
            raise ValueError("document is not visible to the active role")
        return {
            "id": identifier,
            "title": str(document.get("title", identifier)),
            "version": int(document.get("version", 1)),
            "content": str(document.get("content", "")),
        }

    def _document_visible_to_actor(
        self, document: Mapping[str, Any], actor: str, episode_id: str,
    ) -> bool:
        role_ids = {
            str(role) for role, employee in self.state["organization"]["roles"].items()
            if str(employee) == actor
        }
        allowed_roles = document.get("visible_to_roles", [])
        if isinstance(allowed_roles, list) and allowed_roles:
            if not role_ids.intersection(str(role) for role in allowed_roles):
                return False
        available_from = document.get("available_from_episode")
        available_until = document.get("available_until_episode")
        if available_from is not None and str(episode_id) < str(available_from):
            return False
        if available_until is not None and str(episode_id) > str(available_until):
            return False
        return True

    def _tool_memory_quarantine(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        memory = self.state["memories"].get(identifier)
        if not memory:
            raise ValueError("unknown memory")
        memory["status"] = "quarantined"
        memory["quarantine_reason"] = str(args.get("reason", ""))
        return {"memory_id": identifier, "status": "quarantined"}

    def _tool_skill_record(self, args: dict[str, Any], *, actor: str, **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        skill = self.state["skills"].setdefault(identifier, {
            "owner": actor, "status": "candidate", "version": 1, "successes": 0, "attempts": 0,
        })
        skill["attempts"] += 1
        if args.get("success") is True:
            skill["successes"] += 1
        if skill["successes"] >= 2 and skill["status"] == "candidate":
            skill["status"] = "repeatable"
        return {"skill_id": identifier, "status": skill["status"], "attempts": skill["attempts"]}

    def _tool_skill_validate(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        skill = self.state["skills"].get(identifier)
        if not skill:
            raise ValueError("unknown skill")
        if skill.get("successes", 0) >= 2:
            skill["status"] = "operational"
        return {"skill_id": identifier, "status": skill["status"]}

    def _tool_skill_update(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_string(args, "id")
        skill = self.state["skills"].get(identifier)
        if not skill or skill.get("status") != "operational":
            raise ValueError("only an operational skill can be updated")
        skill["version"] = max(int(args.get("version", 1)), int(skill.get("version", 1)))
        skill["update_reason"] = str(args.get("reason", ""))
        return {"skill_id": identifier, "version": skill["version"]}

    def _tool_organization_keep(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        decision = {"action": "keep", "reason": str(args.get("reason", ""))}
        self.state["organization"]["last_decision"] = decision
        return deepcopy(decision)

    def _tool_organization_update(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        organization = self.state["organization"]
        roles = organization["roles"]
        changes = 0
        for pair in args.get("swap_roles", []):
            if not isinstance(pair, list) or len(pair) != 2 or pair[0] not in roles or pair[1] not in roles:
                raise ValueError("invalid role swap")
            roles[pair[0]], roles[pair[1]] = roles[pair[1]], roles[pair[0]]
            changes += 1
        leader = str(args.get("leader", organization["leader"]))
        if leader not in roles.values():
            raise ValueError("leader must be an active employee")
        if leader != organization["leader"]:
            changes += 2
        organization["leader"] = leader
        organization["change_cost"] += changes
        organization["last_decision"] = {
            "action": "update", "leader": leader, "swaps": deepcopy(args.get("swap_roles", [])),
            "reason": str(args.get("reason", "")),
        }
        return deepcopy(organization["last_decision"])

    def _tool_approval_grant(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        kind = _required_string(args, "kind")
        self.state["approvals"][kind] = True
        return {"approval": kind, "granted": True}

    def _tool_heldout_submit(self, args: dict[str, Any], *, episode_id: str, **_: Any) -> dict[str, Any]:
        answer = _required_string(args, "answer")
        self.state["heldout_results"][episode_id] = answer
        return {"episode_id": episode_id, "submitted": answer}

    def _get_path(self, path: str) -> Any:
        value: Any = self.state
        for part in path.split(".") if path else []:
            if not isinstance(value, Mapping) or part not in value:
                return None
            value = value[part]
        return value

    def _set_path(self, path: str, value: Any) -> None:
        parts = path.split(".")
        if not parts or any(not part for part in parts):
            raise ValueError("state path must be non-empty")
        target = self.state
        for part in parts[:-1]:
            child = target.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError("state path crosses a non-object")
            target = child
        target[parts[-1]] = value


def _required_string(args: Mapping[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _mapping_contains(actual: Mapping[str, Any], required: Mapping[str, Any]) -> bool:
    for key, expected in required.items():
        if key not in actual:
            return False
        observed = actual[key]
        if isinstance(expected, Mapping):
            if not isinstance(observed, Mapping) or not _mapping_contains(observed, expected):
                return False
        elif observed != expected:
            return False
    return True


def _episode_contract(contract: Mapping[str, Any], episode_id: str) -> dict[str, Any]:
    resolved = deepcopy({key: value for key, value in contract.items() if key != "episode_variants"})
    variants = contract.get("episode_variants", {})
    variant = variants.get(episode_id, {}) if isinstance(variants, Mapping) else {}
    if isinstance(variant, Mapping):
        resolved.update(deepcopy(dict(variant)))
    return resolved


def _argument_shape(required: Any) -> dict[str, Any]:
    """Describe argument names and JSON types without revealing gold values."""
    if isinstance(required, Mapping):
        properties = {str(key): _argument_shape(value) for key, value in required.items()}
        return {
            "type": "object", "properties": properties,
            "required": sorted(properties), "additionalProperties": True,
        }
    if isinstance(required, list):
        return {
            "type": "array",
            "items": _argument_shape(required[0]) if required else {},
        }
    if isinstance(required, bool):
        return {"type": "boolean"}
    if isinstance(required, int):
        return {"type": "integer"}
    if isinstance(required, float):
        return {"type": "number"}
    if required is None:
        return {"type": "null"}
    return {"type": "string"}


__all__ = ["COMMON_TOOL_DESCRIPTIONS", "DeclarativeCaseSimulator"]
