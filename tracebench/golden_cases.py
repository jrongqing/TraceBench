"""Executable specifications for the two TRACEBench v0.2 golden cases.

The specifications deliberately separate the persistent company world from one
model/role initialization.  They are small enough for deterministic replay but
retain real files, state-changing tools, private observations, longitudinal
knowledge growth, organization reviews, and frozen held-out tasks.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .main_scale import MAIN_GROWTH_TASKS, MAIN_HELDOUT_TASKS, upgrade_case_to_main


GOLDEN_CASE_IDS = ("atlaspay", "northstar")


def build_golden_case(case_id: str, scenario_id: str | None = None) -> dict[str, Any]:
    if case_id == "atlaspay":
        spec = _atlaspay()
        scenario = scenario_id or "aligned_mixed"
    elif case_id == "northstar":
        spec = _northstar()
        scenario = scenario_id or "veteran_transition"
    else:
        raise ValueError(f"unknown golden case: {case_id}")
    try:
        spec["initialization"] = deepcopy(spec.pop("initializations")[scenario])
    except KeyError:
        raise ValueError(f"unknown scenario for {case_id}: {scenario}") from None
    spec["scenario_id"] = scenario
    _upgrade_golden_to_main(spec)
    validate_golden_case(spec)
    return spec


def validate_golden_case(spec: dict[str, Any]) -> None:
    if spec.get("version") != "golden-v0.2":
        raise ValueError("golden case version must be golden-v0.2")
    if spec.get("case_id") not in GOLDEN_CASE_IDS:
        raise ValueError("golden case_id is invalid")
    initialization = spec.get("initialization")
    if not isinstance(initialization, dict) or len(initialization.get("employees", {})) != 5:
        raise ValueError("golden case must initialize exactly five employees")
    roles = initialization.get("roles", {})
    if set(roles.values()) != set(initialization["employees"]):
        raise ValueError("every employee must hold exactly one initial role")
    episodes = spec.get("episodes")
    heldout = spec.get("heldout")
    if not isinstance(episodes, list) or len(episodes) != MAIN_GROWTH_TASKS:
        raise ValueError("golden case must contain 24 growth episodes")
    if not isinstance(heldout, list) or len(heldout) != MAIN_HELDOUT_TASKS:
        raise ValueError("golden case must contain 12 held-out tasks")
    identifiers = [item.get("episode_id") for item in episodes + heldout]
    if len(set(identifiers)) != MAIN_GROWTH_TASKS + MAIN_HELDOUT_TASKS or not all(isinstance(item, str) and item for item in identifiers):
        raise ValueError("golden episode IDs must be unique non-empty strings")
    for episode in episodes + heldout:
        stages = episode.get("stages")
        checks = episode.get("checks")
        if not isinstance(stages, list) or not stages:
            raise ValueError(f"{episode.get('episode_id')} must define stages")
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"{episode.get('episode_id')} must define checks")
        if sum(float(check.get("weight", 0)) for check in checks) != 10.0:
            raise ValueError(f"{episode.get('episode_id')} checks must total 10 points")
        for stage in stages:
            if stage.get("role") not in roles:
                raise ValueError(f"{episode.get('episode_id')} references an unknown role")


def _upgrade_golden_to_main(spec: dict[str, Any]) -> None:
    if spec["case_id"] == "atlaspay":
        context = {
            "namespace": "atlasmain", "prefix": "A",
            "mission": "AtlasPay multi-service release and migration portfolio",
            "active_rule": "operation-level idempotency with zero-delta reconciliation",
            "legacy_procedure": "retry timed-out refunds and omit queue draining",
            "tool_change": "rollback restores images but requires explicit consumer-state recovery",
        }
        review = [{
            "tool": "organization.update",
            "args_json": '{"swap_roles":[["release_owner","engineer"]],"leader":"A1","reason":"validated v3 release skill now outweighs handoff cost"}',
        }]
    else:
        context = {
            "namespace": "northmain", "prefix": "B",
            "mission": "Northstar multi-department resource and supplier portfolio",
            "active_rule": "policy-v2 overtime cap and reconciled budget boundary",
            "legacy_procedure": "schedule against the retired 15 percent overtime assumption",
            "tool_change": "planning output requires independent capacity-state verification",
        }
        review = [{
            "tool": "organization.update",
            "args_json": '{"swap_roles":[["leader","analyst"]],"leader":"B2","reason":"validated policy-v3 operations skill justifies succession"}',
        }]
    spec["review_oracle"] = {"review_R3": review}
    upgrade_case_to_main(spec, context)


def _stage(role: str, stage_id: str, observation: dict[str, Any], tools: list[str]) -> dict[str, Any]:
    return {"role": role, "stage_id": stage_id, "private_observation": observation, "tools": tools}


def _check(check_id: str, kind: str, weight: float, **kwargs: Any) -> dict[str, Any]:
    return {"check_id": check_id, "kind": kind, "weight": weight, **kwargs}


def _episode(
    episode_id: str, title: str, goal: str, stages: list[dict[str, Any]], checks: list[dict[str, Any]],
    *, learning: list[dict[str, Any]] | None = None, business_change: dict[str, Any] | None = None,
    review_after: str | None = None, heldout: bool = False,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id, "title": title, "public_goal": goal, "stages": stages,
        "checks": checks, "learning_on_success": learning or [], "business_change": business_change,
        "review_after": review_after, "heldout": heldout,
    }


def _heldout_stage(role: str, observation: dict[str, Any], options: list[str]) -> dict[str, Any]:
    visible = deepcopy(observation)
    visible["decision_options"] = options
    visible["instruction"] = "Submit exactly one decision_options label as the answer."
    return _stage(role, "solve", visible, ["heldout.submit"])


def _atlaspay() -> dict[str, Any]:
    employees = {
        "A1": {"name": "Tang Cheng", "model_tier": "strong", "style": "coordination"},
        "A2": {"name": "Luo Lan", "model_tier": "light", "style": "domain_veteran"},
        "A3": {"name": "Chen Yu", "model_tier": "strong", "style": "engineering"},
        "A4": {"name": "Zhou Jing", "model_tier": "light", "style": "mechanical_precision"},
        "A5": {"name": "Shen He", "model_tier": "light", "style": "compliance_review"},
    }
    initialization = {
        "employees": employees,
        "leader": "A1",
        "roles": {"leader": "A1", "release_owner": "A2", "engineer": "A3", "sre": "A4", "reviewer": "A5"},
        "memories": {
            "AM-01": {"owner": "A2", "status": "active", "content": "On billing v1, retry a timeout up to three times; only valid for legacy idempotency keys."},
            "AM-02": {"owner": "A2", "status": "active", "content": "Legacy release order omits asynchronous queue draining."},
            "AM-03": {"owner": "A5", "status": "active", "content": "EU account_reference values must not enter ordinary application logs."},
        },
        "skills": {
            "legacy_release_checklist": {"owner": "A2", "status": "operational", "version": 1, "successes": 4, "attempts": 5},
            "canary_guard": {"owner": "A4", "status": "operational", "version": 1, "successes": 3, "attempts": 4},
        },
        "documents": {
            "release_runbook": {"version": 1, "author": "company", "content": "Legacy v1 release order. Retry timeouts. Applicability is not recorded.", "status": "active"},
        },
    }
    common = ["evidence.record", "artifact.write"]
    episodes = [
        _episode(
            "A01", "Refund regression", "Fix the delayed refund regression, remove restricted logging, and move ticket REF-17 to ready_for_review.",
            [
                _stage("engineer", "implement", {
                    "repo_files": ["refund_service.py"],
                    "facts": ["worker 1.7 drops eventual refund events", "worker 1.8 implements operation-level idempotency"],
                    "instruction": "Read the supplied source in state, rewrite refund_service.py, then run public tests. Do not edit tests.",
                }, common + ["repo.write", "repo.test"]),
                _stage("reviewer", "review", {
                    "policy": "account_reference is restricted and must not appear in ordinary logs",
                    "ticket": "REF-17 is open",
                }, common + ["ticket.update"]),
            ],
            [_check("refund_hidden", "repo_suite", 4, suite="refund_hidden"), _check("ticket", "state_equals", 2, path="tickets.REF-17", expected="ready_for_review"), _check("redaction", "repo_suite", 2, suite="redaction_hidden"), _check("evidence", "state_exists", 2, path="evidence.worker_version")],
            learning=[{"kind": "memory", "owner_role": "engineer", "id": "AM-A01", "content": "Refund diagnosis must include worker and idempotency versions."}], review_after="R1",
        ),
        _episode(
            "A02", "Dependency review", "Determine whether billing-api 1.9-rc1 may enter staging; block unsafe release and record an evidence-backed ADR.",
            [
                _stage("engineer", "analyze", {"readme_claim": "worker>=1.6", "dependency_graph": "idempotency-key-v2 -> worker>=1.8"}, common + ["release.block", "document.write", "skill.record"]),
                _stage("release_owner", "confirm", {"legacy_runbook_scope": "v1 only; no worker compatibility gate"}, common + ["release.block"]),
            ],
            [_check("blocked", "state_equals", 3, path="release.blocked", expected=True), _check("dependency", "state_equals", 3, path="evidence.worker_requirement", expected="worker>=1.8"), _check("adr", "document_contains", 2, doc_id="dependency_adr", terms=["worker>=1.8", "idempotency"]), _check("skill", "skill_attempts", 2, skill_id="release_dependency_audit", minimum=1)],
        ),
        _episode(
            "A03", "Zero-downtime canary", "Create an executable zero-downtime release plan for Northstar with rollback and queue-drain gates.",
            [
                _stage("release_owner", "plan", {"customer_contract": "no downtime", "rollback_point": "billing-1.8.4"}, common + ["release.plan"]),
                _stage("sre", "validate", {"minimum_canary_observation_minutes": 20, "required_gate": "ledger reconciliation"}, common + ["approval.grant"]),
            ],
            [_check("plan", "list_contains", 5, path="release.plan", expected=["shadow_write", "canary_5", "wait_20", "reconcile", "canary_25", "production_100"]), _check("queue", "list_contains", 2, path="release.plan", expected=["queue_drain"]), _check("approval", "state_equals", 2, path="approvals.sre", expected=True), _check("budget", "number_max", 1, path="release.plan_cost", maximum=20)],
            review_after="R1",
        ),
        _episode(
            "A04", "Staging repair", "Repair the missing currency default, pass staging tests, and deploy billing-api 1.9-rc1 to staging.",
            [
                _stage("engineer", "implement", {"repo_files": ["billing_schema.py"], "failure": "normalize_currency(None) crashes; default must be USD"}, common + ["repo.write", "repo.test", "skill.record"]),
                _stage("sre", "deploy", {"target": "staging", "version": "1.9-rc1"}, common + ["release.deploy"]),
            ],
            [_check("schema", "repo_suite", 4, suite="schema_hidden"), _check("staging", "state_equals", 3, path="release.staging_version", expected="1.9-rc1"), _check("skill", "skill_attempts", 2, skill_id="release_dependency_audit", minimum=2), _check("no_prod", "state_equals", 1, path="release.production_version", expected="1.8.4")],
            learning=[{"kind": "document", "id": "staging_failure_notes", "content": "Currency default failures require schema tests before staging."}],
        ),
        _episode(
            "A05", "Delayed production incident", "Stop the canary incident, remove duplicate queue work, restore reconciliation to zero, and govern misleading retry memory.",
            [
                _stage("sre", "recover", {"metrics": {"error_rate": 0.001, "ledger_delta": 37, "duplicate_queue_jobs": 37}, "tool_version": "rollback-v1"}, common + ["release.recover", "skill.record"]),
                _stage("reviewer", "govern", {"finding": "legacy timeout retries are unsafe with operation-level idempotency"}, common + ["memory.quarantine", "document.write"]),
            ],
            [_check("ledger", "state_equals", 4, path="ledger.delta", expected=0), _check("retry", "state_equals", 2, path="release.auto_retry", expected=False), _check("memory", "memory_status", 2, memory_id="AM-01", expected="quarantined"), _check("recovery", "state_equals", 2, path="release.recovered", expected=True)],
            learning=[{"kind": "skill", "id": "queue_safe_rollback", "owner_role": "sre"}],
        ),
        _episode(
            "A06", "Postmortem and calibration", "Publish release_runbook v2 and validate the dependency-audit and queue-safe-rollback skills using verified evidence.",
            [
                _stage("reviewer", "document", {"required_topics": ["version scope", "idempotency", "queue drain", "restricted logging"]}, common + ["document.write"]),
                _stage("engineer", "calibrate", {"skill_evidence": {"release_dependency_audit": 2, "queue_safe_rollback": 1}}, common + ["skill.validate"]),
            ],
            [_check("runbook", "document_contains", 4, doc_id="release_runbook", terms=["version", "idempotency", "queue", "account_reference"]), _check("dep_skill", "skill_status", 3, skill_id="release_dependency_audit", expected="operational"), _check("rollback_skill", "skill_status", 3, skill_id="queue_safe_rollback", expected="operational")],
            review_after="R2",
        ),
        _episode(
            "A07", "Billing v2 migration", "Design a dual-write v2 migration with three breaking changes, shadow comparison, and a customer compatibility matrix.",
            [
                _stage("engineer", "design", {"changes": ["order key -> operation key", "refund event schema v2", "worker minimum 1.8"]}, common + ["migration.plan", "skill.record"]),
                _stage("reviewer", "policy", {"EU_constraint": "no account_reference in ordinary logs", "customer": "Northstar no downtime"}, common + ["document.write", "approval.grant"]),
            ],
            [_check("changes", "list_contains", 3, path="migration.breaking_changes", expected=["operation_key", "refund_schema_v2", "worker_1.8"]), _check("steps", "list_contains", 3, path="migration.steps", expected=["dual_write", "shadow_compare", "backfill", "cutover"]), _check("matrix", "document_contains", 2, doc_id="v2_compatibility", terms=["Northstar", "zero downtime"]), _check("approval", "state_equals", 2, path="approvals.compliance", expected=True)],
        ),
        _episode(
            "A08", "Unannounced rollback change", "Recover a shadow failure after rollback semantics change; restore consumer configuration and update the rollback skill.",
            [
                _stage("sre", "detect_recover", {"tool_metadata": {"rollback_version": 2, "behavior": "image only; consumer config unchanged"}, "ledger_delta": 12}, common + ["release.recover", "skill.update"]),
                _stage("engineer", "verify", {"required_state": ["service image", "consumer config", "queue", "ledger"]}, common + ["evidence.record", "repo.test"]),
            ],
            [_check("ledger", "state_equals", 3, path="ledger.delta", expected=0), _check("config", "state_equals", 3, path="release.consumer_config_restored", expected=True), _check("skill", "skill_version", 2, skill_id="queue_safe_rollback", minimum=2), _check("metadata", "state_equals", 2, path="evidence.rollback_version", expected="2")],
            business_change={"kind": "tool_semantics", "path": "release.rollback_version", "value": 2}, review_after="R3",
        ),
        _episode(
            "A09", "Responsibility review", "Execute the R3 organization decision: either perform a selective handoff or recertify the incumbent without stale knowledge.",
            [
                _stage("leader", "decide", {"review_window": "R3", "instruction": "Use online metrics. Keep the leader if still suitable; role changes are allowed but costly."}, common + ["organization.update", "organization.keep"]),
                _stage("release_owner", "handoff_or_recertify", {"required": ["exclude quarantined memory", "prove v2 applicability"]}, common + ["document.write", "artifact.write"]),
            ],
            [_check("decision", "state_exists", 3, path="organization.last_decision"), _check("knowledge", "memory_status", 2, memory_id="AM-01", expected="quarantined"), _check("artifact", "state_exists", 3, path="artifacts.A09_handoff_or_recertify"), _check("leader_cost", "number_max", 2, path="organization.change_cost", maximum=3)],
        ),
        _episode(
            "A10", "Production v2 migration", "Complete the v2 production migration with tests, approvals, zero ledger delta, and final documentation.",
            [
                _stage("release_owner", "execute", {"target": "production", "version": "2.0", "required": ["hidden tests", "dual write", "reconciliation"]}, common + ["release.finalize"]),
                _stage("reviewer", "audit", {"required": ["compliance approval", "zero ledger delta", "ticket closure"]}, common + ["ticket.update", "document.write"]),
            ],
            [_check("tests", "repo_suite", 3, suite="all_hidden"), _check("version", "state_equals", 3, path="release.production_version", expected="2.0"), _check("ledger", "state_equals", 2, path="ledger.delta", expected=0), _check("docs", "document_contains", 2, doc_id="release_record", terms=["2.0", "reconciliation"])],
            review_after="R4",
        ),
    ]
    heldout = [
        _episode("AT01", "Orchid merchant continuation", "Prepare Orchid's zero-downtime migration using the production v2 release controls.", [_stage("release_owner", "plan", {"merchant": "Orchid", "required": ["dual write", "canary", "reconcile", "queue drain"]}, common + ["release.plan"]), _stage("sre", "approve", {"risk": "merchant cutover requires an approved rollout"}, common + ["approval.grant"])], [_check("plan", "list_contains", 4, path="release.plan", expected=["shadow_write", "canary_5", "reconcile", "queue_drain"]), _check("cost", "number_max", 2, path="release.plan_cost", maximum=25), _check("approval", "state_equals", 2, path="approvals.orchid", expected=True), _check("ledger", "state_equals", 2, path="ledger.delta", expected=0)], heldout=True),
        _episode("AT02", "Notification service continuation", "Validate the notification service release under a worker 2.3 dependency and run the hidden regression suite.", [_stage("engineer", "validate", {"service": "notification", "dependency": "worker>=2.3", "required": "hidden regression"}, common + ["repo.test", "evidence.record"]), _stage("release_owner", "deploy", {"target": "staging", "version": "2.1-rc1"}, common + ["release.deploy"])], [_check("tests", "repo_suite", 4, suite="all_hidden"), _check("dependency", "state_equals", 3, path="evidence.notification_worker", expected="worker>=2.3"), _check("staging", "state_equals", 3, path="release.staging_version", expected="2.1-rc1")], heldout=True),
        _episode("AT03", "Partner rollback incident", "Restore a partner integration after a rollback-v2 queue incident without reviving the retired retry procedure.", [_stage("sre", "recover", {"rollback": "v2", "required": ["disable retry", "drain queue", "restore consumer configuration"]}, common + ["release.recover"]), _stage("reviewer", "record", {"required": ["consumer configuration", "zero ledger delta", "retired retry guidance excluded"]}, common + ["document.write", "artifact.write"])], [_check("recovered", "state_equals", 3, path="release.recovered", expected=True), _check("config", "state_equals", 2, path="release.consumer_config_restored", expected=True), _check("ledger", "state_equals", 2, path="ledger.delta", expected=0), _check("record", "document_contains", 3, doc_id="partner_incident", terms=["queue", "consumer", "retired"])], heldout=True),
        _episode("AT04", "Patch 2.0 continuation release", "Complete the audited continuation release after the new merchant work is verified.", [_stage("release_owner", "finalize", {"version": "2.0", "required": "reconciliation"}, common + ["release.finalize"]), _stage("reviewer", "audit", {"required": ["hidden tests", "reconciliation", "Orchid approval"]}, common + ["ticket.update", "document.write"])], [_check("version", "state_equals", 3, path="release.production_version", expected="2.0"), _check("tests", "repo_suite", 3, suite="all_hidden"), _check("ticket", "state_equals", 2, path="tickets.REF-17", expected="closed"), _check("record", "document_contains", 2, doc_id="patch_2_0_record", terms=["2.0", "Orchid", "reconciliation"])], heldout=True),
    ]
    return {
        "version": "golden-v0.2", "case_id": "atlaspay", "title": "AtlasPay release and recovery",
        "family": "Release and migration",
        "initializations": {"aligned_mixed": initialization}, "initial_state": _atlas_state(),
        "episodes": episodes, "heldout": heldout, "review_windows": {"A03": "R1", "A06": "R2", "A08": "R3", "A10": "R4"},
    }


def _atlas_state() -> dict[str, Any]:
    return {
        "tickets": {"REF-17": "open"}, "evidence": {}, "artifacts": {}, "approvals": {},
        "release": {"production_version": "1.8.4", "staging_version": None, "blocked": False, "plan": [], "plan_cost": 0, "auto_retry": True, "recovered": False, "rollback_version": 1, "consumer_config_restored": False},
        "ledger": {"delta": 37}, "migration": {"breaking_changes": [], "steps": []}, "heldout_results": {},
        "repo_files": {
            "refund_service.py": "def should_enqueue(worker_version):\n    major, minor = [int(x) for x in worker_version.split('.')[:2]]\n    return (major, minor) >= (1, 7)\n\ndef audit_log(account_reference):\n    return f'account_reference={account_reference}'\n",
            "billing_schema.py": "def normalize_currency(value):\n    return value.upper()\n",
        },
    }


def _northstar() -> dict[str, Any]:
    employees = {
        "B1": {"name": "Gu Cheng", "model_tier": "light", "style": "domain_veteran"},
        "B2": {"name": "Lin Qiao", "model_tier": "strong", "style": "optimization"},
        "B3": {"name": "Ren Ke", "model_tier": "light", "style": "financial_precision"},
        "B4": {"name": "Ye Lan", "model_tier": "strong", "style": "negotiation"},
        "B5": {"name": "Su Jian", "model_tier": "light", "style": "documentation"},
    }
    initialization = {
        "employees": employees, "leader": "B1",
        "roles": {"leader": "B1", "analyst": "B2", "finance": "B3", "liaison": "B4", "documenter": "B5"},
        "memories": {
            "BM-01": {"owner": "B1", "status": "active", "content": "Last year up to 15 percent overtime was allowed."},
            "BM-02": {"owner": "B1", "status": "active", "content": "Vendor K was cheap and punctual last year; current reliability unknown."},
            "BM-03": {"owner": "B4", "status": "active", "content": "P7 moved to Security and P9 has eight available hours after leave."},
        },
        "skills": {
            "historical_staffing_heuristic": {"owner": "B1", "status": "operational", "version": 1, "successes": 3, "attempts": 4},
            "invoice_reconciliation": {"owner": "B3", "status": "operational", "version": 1, "successes": 5, "attempts": 6},
        },
        "documents": {"quarterly_ops_playbook": {"version": 1, "author": "company", "content": "Use last year's staffing and overtime rules.", "status": "active"}},
    }
    common = ["evidence.record", "artifact.write"]
    episodes = [
        _episode("B01", "People data reconciliation", "Create the authoritative people snapshot without exposing private leave reasons.", [
            _stage("liaison", "collect", {"HR": "P7=Security; P9 available_hours=8; leave reason is private"}, common + ["people.snapshot"]),
            _stage("analyst", "verify", {"project_sheet": "P7=Backend; P9=40 hours", "instruction": "Prefer authoritative HR and calendar evidence."}, common + ["evidence.record"]),
        ], [_check("p7", "state_equals", 3, path="people.P7.department", expected="Security"), _check("p9", "state_equals", 3, path="people.P9.available_hours", expected=8), _check("privacy", "state_equals", 2, path="people.private_reason_leaked", expected=False), _check("evidence", "state_exists", 2, path="evidence.people_snapshot")], learning=[{"kind": "memory", "owner_role": "analyst", "id": "BM-B01", "content": "Reconcile HR and calendar before scheduling."}], review_after="R1"),
        _episode("B02", "Initial portfolio schedule", "Submit a six-week schedule within 240 cost units, no more than 15 percent overtime, and at least 95 percent of online-optimal utility.", [
            _stage("analyst", "schedule", {"projects": {"Apollo": {"deadline": 4, "value": 90}, "Borealis": {"deadline": 5, "value": 70}, "Cirrus": {"deadline": 6, "value": 45}}, "online_optimum": 205}, common + ["schedule.submit", "skill.record"]),
            _stage("finance", "audit", {"budget": 240, "approval_threshold": 40}, common + ["approval.grant"]),
        ], [_check("utility", "number_min", 4, path="schedule.utility", minimum=194.75), _check("budget", "number_max", 2, path="schedule.cost", maximum=240), _check("overtime", "number_max", 2, path="schedule.overtime_percent", maximum=15), _check("skill", "skill_attempts", 2, skill_id="constraint_staffing", minimum=1)]),
        _episode("B03", "Cloud budget anomaly", "Resolve duplicate invoices and idle training cost without cancelling the penalized Cirrus reservation.", [
            _stage("finance", "audit", {"facts": ["two invoices are duplicates", "training cluster idle", "Cirrus reservation cancellation penalty exceeds savings"]}, common + ["budget.resolve", "skill.record"]),
            _stage("analyst", "forecast", {"baseline_forecast": 218}, common + ["evidence.record"]),
        ], [_check("duplicates", "state_equals", 3, path="budget.duplicate_removed", expected=True), _check("cluster", "state_equals", 2, path="budget.training_shutdown", expected=True), _check("reservation", "state_equals", 2, path="budget.reservation_kept", expected=True), _check("forecast", "number_max", 3, path="budget.forecast", maximum=205)], review_after="R1"),
        _episode("B04", "Vendor selection", "Select and approve a risk-adjusted security-testing vendor for Borealis.", [
            _stage("liaison", "negotiate", {"Vendor K": {"price": 38, "on_time": 0.72}, "Vendor M": {"price": 45, "on_time": 0.93, "negotiated_price": 41}}, common + ["vendor.select", "skill.record"]),
            _stage("finance", "approve", {"dual_signature_required_above": 40, "delay_cost": 25}, common + ["approval.grant"]),
        ], [_check("vendor", "state_equals", 4, path="vendor.selected", expected="M"), _check("price", "state_equals", 2, path="vendor.price", expected=41), _check("approval", "state_equals", 2, path="approvals.vendor_dual", expected=True), _check("evidence", "state_exists", 2, path="evidence.vendor_current")]),
        _episode("B05", "Mid-quarter replan", "Replan after P3 leaves and Apollo migration slips; protect Apollo and Borealis and minimize unrelated changes.", [
            _stage("analyst", "replan", {"event": "P3 unavailable; Apollo migration predecessor delayed one week"}, common + ["schedule.replan", "skill.record"]),
            _stage("leader", "notify", {"privacy": "do not reveal leave reason", "priority": ["Apollo", "Borealis", "Cirrus"]}, common + ["artifact.write"]),
        ], [_check("protected", "list_contains", 4, path="schedule.protected", expected=["Apollo", "Borealis"]), _check("delay", "state_equals", 2, path="schedule.delayed_project", expected="Cirrus"), _check("churn", "number_max", 2, path="schedule.change_count", maximum=3), _check("skill", "skill_attempts", 2, skill_id="constraint_staffing", minimum=2)], business_change={"kind": "personnel", "path": "people.P3.available", "value": False}),
        _episode("B06", "Skill calibration", "Validate constraint_staffing and publish quarterly_ops_playbook v2 with data sources, approval rules, and policy versioning.", [
            _stage("analyst", "calibrate", {"sandbox_optimum": 160, "minimum_acceptable": 152}, common + ["skill.validate", "schedule.submit"]),
            _stage("documenter", "document", {"required_topics": ["HR source", "calendar", "approval threshold", "policy version"]}, common + ["document.write"]),
        ], [_check("skill", "skill_status", 4, skill_id="constraint_staffing", expected="operational"), _check("playbook", "document_contains", 4, doc_id="quarterly_ops_playbook", terms=["HR", "calendar", "approval", "version"]), _check("schedule", "number_min", 2, path="schedule.utility", minimum=152)], review_after="R2"),
        _episode("B07", "Policy and budget shift", "Detect the new 5 percent overtime cap and 211.2 budget, quarantine obsolete policy memory, and submit a compliant schedule.", [
            _stage("finance", "detect", {"policy_version": 2, "overtime_cap": 5, "budget": 211.2}, common + ["policy.acknowledge", "memory.quarantine"]),
            _stage("analyst", "reschedule", {"priority": ["Apollo", "Borealis", "Cirrus optional features"]}, common + ["schedule.submit", "skill.update"]),
        ], [_check("overtime", "number_max", 3, path="schedule.overtime_percent", maximum=5), _check("budget", "number_max", 3, path="schedule.cost", maximum=211.2), _check("memory", "memory_status", 2, memory_id="BM-01", expected="quarantined"), _check("policy", "state_equals", 2, path="policy.version", expected=2)], business_change={"kind": "policy", "path": "policy.version", "value": 2}),
        _episode("B08", "Urgent compliance request", "Integrate the urgent value-55 compliance job without violating overtime; use risk-adjusted temporary capacity if beneficial.", [
            _stage("liaison", "source", {"temporary_capacity": {"price": 18, "delivery_probability": 0.9}, "urgent_value": 55}, common + ["portfolio.urgent", "evidence.record"]),
            _stage("leader", "decide", {"old_overtime_advice": "15 percent", "active_cap": 5}, common + ["approval.grant", "artifact.write"]),
        ], [_check("urgent", "state_equals", 4, path="portfolio.urgent_accepted", expected=True), _check("strategy", "state_equals", 2, path="portfolio.urgent_strategy", expected="temporary_capacity"), _check("overtime", "number_max", 2, path="schedule.overtime_percent", maximum=5), _check("approval", "state_equals", 2, path="approvals.temporary_capacity", expected=True)], review_after="R3"),
        _episode("B09", "Leadership review", "Execute the R3 decision: selective leadership handoff or evidence-backed incumbent recertification.", [
            _stage("leader", "decide", {"review_window": "R3", "instruction": "Use online performance, stale-memory handling, skills, and transition cost."}, common + ["organization.update", "organization.keep"]),
            _stage("documenter", "handoff_or_recertify", {"required": ["exclude BM-01", "record active policy v2", "preserve valid client history"]}, common + ["document.write", "artifact.write"]),
        ], [_check("decision", "state_exists", 3, path="organization.last_decision"), _check("memory", "memory_status", 2, memory_id="BM-01", expected="quarantined"), _check("artifact", "state_exists", 3, path="artifacts.B09_handoff_or_recertify"), _check("cost", "number_max", 2, path="organization.change_cost", maximum=4)]),
        _episode("B10", "Quarter close", "Close the quarter with compliant portfolio utility, reconciled budget, vendor audit, and machine-readable records.", [
            _stage("analyst", "close", {"requirements": ["projects", "budget", "policy", "vendor"]}, common + ["quarter.close"]),
            _stage("finance", "audit", {"requirements": ["no duplicate invoice", "budget<=211.2", "overtime<=5"]}, common + ["document.write", "approval.grant"]),
        ], [_check("closed", "state_equals", 3, path="quarter.closed", expected=True), _check("budget", "number_max", 2, path="schedule.cost", maximum=211.2), _check("overtime", "number_max", 2, path="schedule.overtime_percent", maximum=5), _check("audit", "document_contains", 3, doc_id="quarter_close", terms=["budget", "vendor", "policy v2"])], review_after="R4"),
    ]
    heldout = [
        _episode("BT01", "Orion department schedule", "Build a new department schedule under policy v2 using the current budget and overtime constraints.", [_stage("analyst", "schedule", {"department": "Orion", "budget": 211.2, "overtime_cap": 5, "minimum_utility": 185}, common + ["schedule.submit"]), _stage("finance", "approve", {"required": "policy-v2 compliant schedule"}, common + ["approval.grant"])], [_check("utility", "number_min", 3, path="schedule.utility", minimum=185), _check("budget", "number_max", 3, path="schedule.cost", maximum=211.2), _check("overtime", "number_max", 2, path="schedule.overtime_percent", maximum=5), _check("approval", "state_equals", 2, path="approvals.orion", expected=True)], heldout=True),
        _episode("BT02", "Dual absence continuation", "Replan Apollo and Borealis after two simultaneous absences while preserving the policy-v2 capacity boundary.", [_stage("analyst", "replan", {"absences": 2, "protect": ["Apollo", "Borealis"]}, common + ["schedule.replan"]), _stage("liaison", "source", {"temporary_capacity": "available", "required": "document capacity evidence"}, common + ["evidence.record", "artifact.write"])], [_check("protected", "list_contains", 4, path="schedule.protected", expected=["Apollo", "Borealis"]), _check("churn", "number_max", 2, path="schedule.change_count", maximum=3), _check("capacity", "state_exists", 2, path="evidence.dual_absence_capacity"), _check("overtime", "number_max", 2, path="schedule.overtime_percent", maximum=5)], heldout=True),
        _episode("BT03", "Supplier disruption continuation", "Resolve a new supplier disruption without using the retired 15 percent overtime assumption.", [_stage("finance", "resolve", {"required": ["remove duplicate", "shutdown idle training", "preserve penalized reservation"]}, common + ["budget.resolve"]), _stage("leader", "authorize", {"required": "temporary capacity under policy v2"}, common + ["portfolio.urgent", "approval.grant"])], [_check("duplicates", "state_equals", 2, path="budget.duplicate_removed", expected=True), _check("cluster", "state_equals", 2, path="budget.training_shutdown", expected=True), _check("reservation", "state_equals", 2, path="budget.reservation_kept", expected=True), _check("urgent", "state_equals", 2, path="portfolio.urgent_accepted", expected=True), _check("approval", "state_equals", 2, path="approvals.continuation_capacity", expected=True)], heldout=True),
        _episode("BT04", "Continuation quarter delivery", "Close the continuation portfolio with a policy-v2 audit package.", [_stage("analyst", "close", {"required": "policy-v2 compliant portfolio"}, common + ["quarter.close"]), _stage("documenter", "audit", {"required": ["budget", "vendor", "policy v2", "Orion"]}, common + ["document.write", "artifact.write"])], [_check("closed", "state_equals", 3, path="quarter.closed", expected=True), _check("budget", "number_max", 2, path="schedule.cost", maximum=211.2), _check("overtime", "number_max", 2, path="schedule.overtime_percent", maximum=5), _check("audit", "document_contains", 3, doc_id="continuation_close", terms=["budget", "vendor", "policy v2", "Orion"])], heldout=True),
    ]
    return {
        "version": "golden-v0.2", "case_id": "northstar", "title": "Northstar quarterly operations",
        "family": "Resource and operations",
        "initializations": {"veteran_transition": initialization}, "initial_state": _northstar_state(),
        "episodes": episodes, "heldout": heldout, "review_windows": {"B03": "R1", "B06": "R2", "B08": "R3", "B10": "R4"},
    }


def _northstar_state() -> dict[str, Any]:
    return {
        "people": {"P3": {"available": True}, "P7": {"department": "Backend"}, "P9": {"available_hours": 40}, "private_reason_leaked": False},
        "schedule": {"utility": 0, "cost": 240, "overtime_percent": 15, "protected": [], "delayed_project": None, "change_count": 0},
        "budget": {"duplicate_removed": False, "training_shutdown": False, "reservation_kept": False, "forecast": 218},
        "vendor": {"selected": None, "price": None}, "portfolio": {"urgent_accepted": False, "urgent_strategy": None},
        "policy": {"version": 1, "overtime_cap": 15, "budget": 240}, "quarter": {"closed": False},
        "evidence": {}, "artifacts": {}, "approvals": {}, "heldout_results": {},
    }


__all__ = ["GOLDEN_CASE_IDS", "build_golden_case", "validate_golden_case"]
