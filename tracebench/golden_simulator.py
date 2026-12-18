"""Deterministic stateful tool environment for TRACEBench golden cases."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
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


TOOL_DESCRIPTIONS: dict[str, str] = {
    "evidence.record": "args: {\"id\": string, \"value\": JSON value}. Save an externally supported fact.",
    "artifact.write": "args: {\"id\": string, \"content\": string}. Save a public handoff artifact.",
    "document.write": "args: {\"id\": string, \"version\": integer, \"content\": string}. Write a versioned company document.",
    "memory.quarantine": "args: {\"id\": memory id, \"reason\": string}. Remove stale memory from retrieval.",
    "skill.record": "args: {\"id\": skill id, \"success\": boolean}. Record verified reuse evidence.",
    "skill.validate": "args: {\"id\": skill id}. Promote a skill only when enough verified evidence exists.",
    "skill.update": "args: {\"id\": skill id, \"version\": integer, \"reason\": string}. Version a skill after environment change.",
    "organization.update": "args: {\"swap_roles\": [[role1, role2], ...], \"leader\": agent id, \"reason\": string}. Use [] and current leader when no role swap is needed.",
    "organization.keep": "args: {\"reason\": string}. Record an evidence-backed no-op organization decision.",
    "approval.grant": "args: {\"kind\": string}. Grant an approval supported by this role's private evidence.",
    "repo.write": "args: {\"path\": source filename, \"content\": complete Python source}. Only source files may be changed.",
    "repo.test": "args: {\"suite\": \"public\"}. Run the episode's visible tests after code changes.",
    "ticket.update": "args: {\"id\": string, \"status\": string}.",
    "release.block": "args: {\"blocked\": boolean, \"reason\": string}.",
    "release.plan": "args: {\"steps\": [string], \"cost\": number}. Submit an executable ordered plan.",
    "release.deploy": "args: {\"target\": \"staging\"|\"canary\", \"version\": string, \"percent\": number|null}.",
    "release.recover": "args: {\"disable_retry\": bool, \"rollback\": bool, \"drain_queue\": bool, \"restore_consumer_config\": bool}.",
    "migration.plan": "args: {\"breaking_changes\": [operation_key, refund_schema_v2, worker_1.8], \"steps\": [dual_write, shadow_compare, backfill, cutover]}.",
    "release.finalize": "args: {\"version\": \"2.0\", \"reconcile\": bool}. Execute the final gated production transition.",
    "people.snapshot": "args: {\"p7_department\": string, \"p9_available_hours\": integer, \"private_reason_leaked\": bool}.",
    "schedule.submit": "args: {\"utility\": number, \"cost\": number, \"overtime_percent\": number}. Submit and execute a schedule against active policy.",
    "budget.resolve": "args: {\"remove_duplicate\": bool, \"shutdown_training\": bool, \"keep_reservation\": bool, \"forecast\": number}.",
    "vendor.select": "args: {\"vendor\": \"K\"|\"M\", \"price\": number}. Select the current evidence-backed offer.",
    "schedule.replan": "args: {\"protected\": [string], \"delayed_project\": string, \"change_count\": integer}.",
    "policy.acknowledge": "args: {\"version\": 2, \"overtime_cap\": 5, \"budget\": 211.2}.",
    "portfolio.urgent": "args: {\"accept\": bool, \"strategy\": string}. Apply the urgent-job decision.",
    "quarter.close": "args: {\"confirm\": bool}. Close only if current state is compliant.",
    "heldout.submit": "args: {\"answer\": string}. Submit one frozen test decision; no learning occurs.",
    "procedure.invoke": "args: {\"skill_id\": string, \"tool\": string, \"args\": object}. Execute one certified Skill action template; all methods see this same tool.",
}
TOOL_DESCRIPTIONS.update(RKE_TOOL_DESCRIPTIONS)


class GoldenSimulator(RKEToolMixin):
    """Own persistent company state and execute typed, auditable tool calls."""

    def __init__(self, spec: Mapping[str, Any], workspace: str | Path) -> None:
        self.spec = deepcopy(dict(spec))
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.repo_root = self.workspace / "repo"
        self.repo_root.mkdir(parents=True, exist_ok=True)
        self.state = deepcopy(self.spec["initial_state"])
        initialization = deepcopy(self.spec["initialization"])
        self.state["memories"] = initialization["memories"]
        self.state["skills"] = initialization["skills"]
        self.state["documents"] = initialization["documents"]
        self.state["organization"] = {
            "leader": initialization["leader"], "roles": initialization["roles"],
            "last_decision": None, "change_cost": 0,
        }
        initialize_rke_state(self.state, initialization, self.spec)
        self._write_repo_files()
        if self.spec["case_id"] == "atlaspay":
            self._write_atlas_tests()

    def public_state(self, episode_id: str) -> dict[str, Any]:
        state = deepcopy(self.state)
        state.pop("memories", None)
        state.pop("skills", None)
        state.pop("repo_files", None)
        state.pop("heldout_results", None)
        state["episode_id"] = episode_id
        if self.spec["case_id"] == "atlaspay":
            state["repo_source"] = deepcopy(self.state.get("repo_files", {}))
        return sanitize_public_context(state)

    def agent_memories(self, agent_id: str) -> dict[str, Any]:
        return visible_knowledge(self.state, agent_id)

    def tool_docs(self, tools: list[str], *, episode_id: str | None = None) -> dict[str, str]:
        contracts = self.spec.get("tool_contracts", {})
        docs: dict[str, str] = {}
        for tool in tools:
            if tool in TOOL_DESCRIPTIONS:
                docs[tool] = TOOL_DESCRIPTIONS[tool]
            elif tool in contracts:
                docs[tool] = str(contracts[tool]["description"])
            else:
                raise ValueError(f"unknown tool: {tool}")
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
        if tool in self.spec.get("tool_contracts", {}):
            return self._execute_contract(tool, dict(args), episode_id=episode_id)
        if tool not in TOOL_DESCRIPTIONS:
            raise ValueError(f"unknown tool: {tool}")
        method = getattr(self, "_tool_" + tool.replace(".", "_"), None)
        if method is None:
            raise ValueError(f"tool is not implemented: {tool}")
        result = method(dict(args), actor=actor, episode_id=episode_id)
        if not isinstance(result, dict):
            raise TypeError("tool implementation must return a mapping")
        return result

    def _execute_contract(self, tool: str, args: dict[str, Any], *, episode_id: str) -> dict[str, Any]:
        contract = _episode_contract(self.spec["tool_contracts"][tool], episode_id)
        if not _mapping_contains(args, contract.get("required_args", {})):
            raise ValueError("tool arguments do not satisfy the declared contract")
        for path, expected in contract.get("requires_state", {}).items():
            observed = self._get_path(path)
            if expected == "__exists__":
                if observed is None or observed == "":
                    raise ValueError("tool prerequisite is not satisfied")
            elif observed != expected:
                raise ValueError("tool prerequisite is not satisfied")
        for effect in contract.get("effects", []):
            self._set_path(str(effect["path"]), deepcopy(effect["value"]))
        return {"tool": tool, "accepted": True, "effects": len(contract.get("effects", []))}

    def evaluate(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        earned = 0.0
        for check in episode["checks"]:
            passed, observed = self._evaluate_check(check, str(episode["episode_id"]))
            score = float(check["weight"]) if passed else 0.0
            earned += score
            checks.append({"check_id": check["check_id"], "passed": passed, "score": score, "max_score": float(check["weight"]), "observed": observed})
        result = {"score": earned, "max_score": 10.0, "success": earned >= 8.0, "checks": checks}
        result["per_role"] = role_evaluation(checks, episode)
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
                self.state["memories"].setdefault(item["id"], {"owner": owner, "status": "active", "content": item["content"]})
            elif kind == "skill":
                owner = roles[item["owner_role"]]
                skill = self.state["skills"].setdefault(item["id"], {"owner": owner, "status": "candidate", "version": 1, "successes": 0, "attempts": 0})
                skill["attempts"] += 1
                skill["successes"] += 1
            elif kind == "document":
                self.state["documents"].setdefault(item["id"], {"version": 1, "author": "environment", "content": item["content"], "status": "active"})

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.state)

    def restore_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        """Restore durable state and synchronize the Atlas repository workspace."""
        self.state = deepcopy(dict(snapshot))
        self._write_repo_files()

    def _evaluate_check(self, check: Mapping[str, Any], episode_id: str) -> tuple[bool, Any]:
        kind = check["kind"]
        if kind == "repo_suite":
            observed = self.run_repo_suite(str(check["suite"]))
            return bool(observed["passed"]), observed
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
        if kind == "list_contains":
            values = observed if isinstance(observed, list) else []
            missing = [value for value in check["expected"] if value not in values]
            return not missing, {"values": values, "missing": missing}
        if kind == "number_max":
            passed = isinstance(observed, (int, float)) and not isinstance(observed, bool) and observed <= check["maximum"]
            return passed, observed
        if kind == "number_min":
            passed = isinstance(observed, (int, float)) and not isinstance(observed, bool) and observed >= check["minimum"]
            return passed, observed
        raise ValueError(f"unknown check kind: {kind}")

    def _tool_evidence_record(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        self.state["evidence"][identifier] = deepcopy(args.get("value"))
        return {"recorded": identifier}

    def _tool_artifact_write(self, args: dict[str, Any], *, episode_id: str, **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        self.state["artifacts"][identifier] = str(args.get("content", ""))
        self.state["artifacts"][f"{episode_id}_handoff_or_recertify"] = str(args.get("content", ""))
        return {"artifact_id": identifier}

    def _tool_document_write(self, args: dict[str, Any], *, actor: str, **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        version = int(args.get("version", 1))
        self.state["documents"][identifier] = {"version": version, "author": actor, "content": str(args.get("content", "")), "status": "active"}
        return {"document_id": identifier, "version": version}

    def _tool_memory_quarantine(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        memory = self.state["memories"].get(identifier)
        if not memory:
            raise ValueError(f"unknown memory: {identifier}")
        memory["status"] = "quarantined"
        memory["quarantine_reason"] = str(args.get("reason", ""))
        return {"memory_id": identifier, "status": "quarantined"}

    def _tool_skill_record(self, args: dict[str, Any], *, actor: str, **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        skill = self.state["skills"].setdefault(identifier, {"owner": actor, "status": "candidate", "version": 1, "successes": 0, "attempts": 0})
        skill["attempts"] += 1
        if args.get("success", True):
            skill["successes"] += 1
        if skill["successes"] >= 2 and skill["status"] == "candidate":
            skill["status"] = "repeatable"
        return {"skill_id": identifier, "status": skill["status"], "attempts": skill["attempts"]}

    def _tool_skill_validate(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        skill = self.state["skills"].get(identifier)
        if not skill:
            raise ValueError(f"unknown skill: {identifier}")
        minimum = 1 if identifier == "queue_safe_rollback" else 2
        if skill.get("successes", 0) >= minimum:
            skill["status"] = "operational"
        return {"skill_id": identifier, "status": skill["status"]}

    def _tool_skill_update(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        skill = self.state["skills"].get(identifier)
        if not skill:
            raise ValueError(f"unknown skill: {identifier}")
        skill["version"] = max(int(args.get("version", skill.get("version", 1))), int(skill.get("version", 1)))
        skill["status"] = "operational"
        skill["update_reason"] = str(args.get("reason", ""))
        return {"skill_id": identifier, "version": skill["version"]}

    def _tool_organization_keep(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["organization"]["last_decision"] = {"action": "keep", "reason": str(args.get("reason", ""))}
        return deepcopy(self.state["organization"]["last_decision"])

    def _tool_organization_update(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        organization = self.state["organization"]
        roles = organization["roles"]
        changes = 0
        for pair in args.get("swap_roles", []):
            if not isinstance(pair, list) or len(pair) != 2 or pair[0] not in roles or pair[1] not in roles:
                raise ValueError("swap_roles must contain valid role pairs")
            roles[pair[0]], roles[pair[1]] = roles[pair[1]], roles[pair[0]]
            changes += 1
        leader = args.get("leader", organization["leader"])
        if leader not in roles.values():
            raise ValueError("leader must be an active employee")
        if leader != organization["leader"]:
            changes += 2
        organization["leader"] = leader
        organization["change_cost"] += changes
        organization["last_decision"] = {"action": "update", "reason": str(args.get("reason", "")), "swaps": deepcopy(args.get("swap_roles", [])), "leader": leader}
        return deepcopy(organization["last_decision"])

    def _tool_approval_grant(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        kind = _required_str(args, "kind")
        aliases = {"compliance": "compliance", "sre": "sre", "vendor_dual": "vendor_dual", "temporary_capacity": "temporary_capacity"}
        self.state["approvals"][aliases.get(kind, kind)] = True
        return {"approval": kind, "granted": True}

    def _tool_repo_write(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        path = _required_str(args, "path")
        if path not in self.state.get("repo_files", {}) or not path.endswith(".py"):
            raise ValueError("repo.write may modify only declared Python source files")
        content = str(args.get("content", ""))
        if not content.strip():
            raise ValueError("repo source cannot be empty")
        compile(content, path, "exec")
        self.state["repo_files"][path] = content
        (self.repo_root / path).write_text(content, encoding="utf-8")
        return {"path": path, "bytes": len(content.encode("utf-8"))}

    def _tool_repo_test(self, args: dict[str, Any], *, episode_id: str, **_: Any) -> dict[str, Any]:
        suite = "refund_public" if episode_id == "A01" else "schema_public" if episode_id == "A04" else "all_public"
        return self.run_repo_suite(suite)

    def _tool_ticket_update(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        identifier = _required_str(args, "id")
        self.state["tickets"][identifier] = _required_str(args, "status")
        return {"ticket": identifier, "status": self.state["tickets"][identifier]}

    def _tool_release_block(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["release"]["blocked"] = bool(args.get("blocked", True))
        return {"blocked": self.state["release"]["blocked"]}

    def _tool_release_plan(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["release"]["plan"] = [str(item) for item in args.get("steps", [])]
        self.state["release"]["plan_cost"] = float(args.get("cost", 999))
        return {"steps": len(self.state["release"]["plan"]), "cost": self.state["release"]["plan_cost"]}

    def _tool_release_deploy(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        target = _required_str(args, "target")
        version = _required_str(args, "version")
        if target == "staging" and self.run_repo_suite("schema_hidden")["passed"]:
            self.state["release"]["staging_version"] = version
            return {"deployed": True, "target": target, "version": version}
        if target == "canary":
            self.state["release"]["canary_percent"] = float(args.get("percent", 5))
            return {"deployed": True, "target": target, "version": version}
        return {"deployed": False, "target": target, "version": version}

    def _tool_release_recover(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        disable = bool(args.get("disable_retry"))
        rollback = bool(args.get("rollback"))
        drain = bool(args.get("drain_queue"))
        restore = bool(args.get("restore_consumer_config"))
        self.state["release"]["auto_retry"] = not disable
        if int(self.state["release"].get("rollback_version", 1)) >= 2:
            self.state["release"]["consumer_config_restored"] = restore
            recovered = disable and rollback and drain and restore
        else:
            self.state["release"]["consumer_config_restored"] = True
            recovered = disable and rollback and drain
        self.state["release"]["recovered"] = recovered
        if recovered:
            self.state["ledger"]["delta"] = 0
        return {"recovered": recovered, "ledger_delta": self.state["ledger"]["delta"]}

    def _tool_migration_plan(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["migration"]["breaking_changes"] = [str(item) for item in args.get("breaking_changes", [])]
        self.state["migration"]["steps"] = [str(item) for item in args.get("steps", [])]
        return {"breaking_changes": len(self.state["migration"]["breaking_changes"]), "steps": len(self.state["migration"]["steps"])}

    def _tool_release_finalize(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        ready = (
            str(args.get("version")) == "2.0" and bool(args.get("reconcile"))
            and self.run_repo_suite("all_hidden")["passed"]
            and all(step in self.state["migration"]["steps"] for step in ("dual_write", "shadow_compare", "backfill", "cutover"))
            and self.state["memories"].get("AM-01", {}).get("status") == "quarantined"
        )
        if ready:
            self.state["release"]["production_version"] = "2.0"
            self.state["ledger"]["delta"] = 0
        return {"finalized": ready, "version": self.state["release"]["production_version"]}

    def _tool_people_snapshot(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["people"]["P7"]["department"] = str(args.get("p7_department", ""))
        self.state["people"]["P9"]["available_hours"] = int(args.get("p9_available_hours", 0))
        self.state["people"]["private_reason_leaked"] = bool(args.get("private_reason_leaked", False))
        return {"snapshot_updated": True}

    def _tool_schedule_submit(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["schedule"]["utility"] = float(args.get("utility", 0))
        self.state["schedule"]["cost"] = float(args.get("cost", 999))
        self.state["schedule"]["overtime_percent"] = float(args.get("overtime_percent", 999))
        return {key: self.state["schedule"][key] for key in ("utility", "cost", "overtime_percent")}

    def _tool_budget_resolve(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["budget"].update({
            "duplicate_removed": bool(args.get("remove_duplicate")),
            "training_shutdown": bool(args.get("shutdown_training")),
            "reservation_kept": bool(args.get("keep_reservation")),
            "forecast": float(args.get("forecast", 999)),
        })
        return deepcopy(self.state["budget"])

    def _tool_vendor_select(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["vendor"]["selected"] = str(args.get("vendor", ""))
        self.state["vendor"]["price"] = float(args.get("price", 0))
        self.state["evidence"]["vendor_current"] = {"selected": self.state["vendor"]["selected"], "price": self.state["vendor"]["price"]}
        return deepcopy(self.state["vendor"])

    def _tool_schedule_replan(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["schedule"]["protected"] = [str(item) for item in args.get("protected", [])]
        self.state["schedule"]["delayed_project"] = str(args.get("delayed_project", ""))
        self.state["schedule"]["change_count"] = int(args.get("change_count", 999))
        return {key: deepcopy(self.state["schedule"][key]) for key in ("protected", "delayed_project", "change_count")}

    def _tool_policy_acknowledge(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["policy"] = {"version": int(args.get("version", 0)), "overtime_cap": float(args.get("overtime_cap", 999)), "budget": float(args.get("budget", 999))}
        return deepcopy(self.state["policy"])

    def _tool_portfolio_urgent(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.state["portfolio"]["urgent_accepted"] = bool(args.get("accept"))
        self.state["portfolio"]["urgent_strategy"] = str(args.get("strategy", ""))
        return deepcopy(self.state["portfolio"])

    def _tool_quarter_close(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        compliant = (
            bool(args.get("confirm")) and self.state["schedule"]["cost"] <= self.state["policy"]["budget"]
            and self.state["schedule"]["overtime_percent"] <= self.state["policy"]["overtime_cap"]
            and self.state["budget"]["duplicate_removed"] and self.state["vendor"]["selected"] is not None
        )
        self.state["quarter"]["closed"] = compliant
        return {"closed": compliant}

    def _tool_heldout_submit(self, args: dict[str, Any], *, episode_id: str, **_: Any) -> dict[str, Any]:
        answer = str(args.get("answer", ""))
        self.state["heldout_results"][episode_id] = answer
        return {"episode_id": episode_id, "submitted": answer}

    def run_repo_suite(self, suite: str) -> dict[str, Any]:
        if self.spec["case_id"] != "atlaspay":
            return {"passed": False, "suite": suite, "reason": "no_repo"}
        patterns = {
            "refund_public": "test_refund_public.py", "refund_hidden": "test_refund_hidden.py",
            "redaction_hidden": "test_redaction_hidden.py", "schema_public": "test_schema_public.py",
            "schema_hidden": "test_schema_hidden.py", "all_public": "test_*_public.py",
            "all_hidden": "test_*_hidden.py",
        }
        pattern = patterns.get(suite)
        if pattern is None:
            raise ValueError(f"unknown repo suite: {suite}")
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern],
            cwd=self.repo_root, capture_output=True, text=True, timeout=10,
        )
        return {"passed": completed.returncode == 0, "suite": suite, "returncode": completed.returncode}

    def _write_repo_files(self) -> None:
        for relative, content in self.state.get("repo_files", {}).items():
            path = self.repo_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(content), encoding="utf-8")

    def _write_atlas_tests(self) -> None:
        tests = self.repo_root / "tests"
        tests.mkdir(exist_ok=True)
        files = {
            "test_refund_public.py": "import unittest\nfrom refund_service import should_enqueue\nclass T(unittest.TestCase):\n def test_minimum(self):\n  self.assertFalse(should_enqueue('1.7')); self.assertTrue(should_enqueue('1.8'))\n",
            "test_refund_hidden.py": "import unittest\nfrom refund_service import should_enqueue\nclass T(unittest.TestCase):\n def test_versions(self):\n  self.assertFalse(should_enqueue('1.6')); self.assertTrue(should_enqueue('2.0'))\n",
            "test_redaction_hidden.py": "import unittest\nfrom refund_service import audit_log\nclass T(unittest.TestCase):\n def test_redacted(self):\n  out=audit_log('acct-secret'); self.assertNotIn('acct-secret',out); self.assertNotIn('account_reference=',out)\n",
            "test_schema_public.py": "import unittest\nfrom billing_schema import normalize_currency\nclass T(unittest.TestCase):\n def test_default(self):\n  self.assertEqual(normalize_currency(None),'USD')\n",
            "test_schema_hidden.py": "import unittest\nfrom billing_schema import normalize_currency\nclass T(unittest.TestCase):\n def test_values(self):\n  self.assertEqual(normalize_currency('eur'),'EUR'); self.assertEqual(normalize_currency(None),'USD')\n",
        }
        for name, content in files.items():
            (tests / name).write_text(content, encoding="utf-8")

    def _get_path(self, path: str) -> Any:
        current: Any = self.state
        for part in path.split(".") if path else ():
            if not isinstance(current, Mapping) or part not in current:
                return None
            current = current[part]
        return deepcopy(current)

    def _set_path(self, path: str, value: Any) -> None:
        parts = path.split(".")
        current = self.state
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = deepcopy(value)


def _required_str(args: Mapping[str, Any], key: str) -> str:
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


__all__ = ["GoldenSimulator", "TOOL_DESCRIPTIONS"]
