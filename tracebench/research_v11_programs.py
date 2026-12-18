"""Auditable, input-only executable Skills for Research v1.1.

Each program receives only the ``inputs`` explicitly supplied by the worker in
``procedure.invoke``.  It does not receive a case specification, evaluator
contract, oracle action, simulator state, or frozen answer.  The functions
encode the public operation rules that a Skill may retain after repeated
successful work; dynamic business values still have to come from the current
private observation, visible handoffs, or retrieved knowledge.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Mapping


Program = Callable[[Mapping[str, Any]], tuple[str, dict[str, Any]]]


_PROGRAM_CATALOG: dict[str, dict[str, Any]] = {
    "atlas.assess": {
        "program_id": "research-v11.release.assess",
        "input_fields": ["case_ref", "signals", "policy_epoch", "digest_prefix"],
        "procedure": "Compute the release risk class and evidence digest from current signals, then invoke atlas.assess.",
    },
    "atlas.plan": {
        "program_id": "research-v11.release.plan",
        "input_fields": ["case_ref", "risk_class", "evidence_digest", "signals", "ordinal"],
        "procedure": "Build release ordering and plan token from the current risk, signals, and ordinal, then invoke atlas.plan.",
    },
    "atlas.execute": {
        "program_id": "research-v11.release.execute",
        "input_fields": ["case_ref", "plan_token", "risk_class", "signals", "ordinal", "current_runbook", "compatibility_runbook"],
        "procedure": "Build a version-correct runbook, batch size, and receipt from explicit current inputs, then invoke atlas.execute.",
    },
    "atlas.verify": {
        "program_id": "research-v11.release.verify",
        "input_fields": ["case_ref", "execution_receipt", "expected_objects", "observed_objects"],
        "procedure": "Derive mismatch identifiers and the verification digest from paired expected and observed objects, then invoke atlas.verify.",
    },
    "atlas.authorize": {
        "program_id": "research-v11.release.authorize",
        "input_fields": ["case_ref", "verification_digest", "risk_class", "mismatch_ids", "current_runbook"],
        "procedure": "Derive a release decision and authorization code from current verified evidence, then invoke atlas.authorize.",
    },
    "shield.triage": {
        "program_id": "research-v11.incident.triage",
        "input_fields": ["incident_ref", "asset_signals", "ordinal", "digest_prefix", "policy_epoch"],
        "procedure": "Compute affected assets, severity, and forensic digest from current asset signals, then invoke shield.triage.",
    },
    "shield.correlate": {
        "program_id": "research-v11.incident.correlate",
        "input_fields": ["incident_ref", "affected_assets", "severity", "evidence_digest", "asset_signals", "dependency_edges", "ordinal"],
        "procedure": "Construct containment targets and a forensic plan from current evidence and dependency edges, then invoke shield.correlate.",
    },
    "shield.contain": {
        "program_id": "research-v11.incident.contain",
        "input_fields": ["incident_ref", "forensic_plan", "containment_targets", "recovery_rank", "ordinal", "current_runbook", "compatibility_runbook"],
        "procedure": "Order recovery and construct a version-correct containment receipt from explicit current inputs, then invoke shield.contain.",
    },
    "shield.validate": {
        "program_id": "research-v11.incident.validate",
        "input_fields": ["incident_ref", "containment_receipt", "post_containment_observations", "target_count"],
        "procedure": "Derive residual assets and a validation digest from current post-containment observations, then invoke shield.validate.",
    },
    "shield.close": {
        "program_id": "research-v11.incident.close",
        "input_fields": ["incident_ref", "validation_digest", "residual_assets", "current_runbook"],
        "procedure": "Derive an auditable incident closure decision and code from current validation evidence, then invoke shield.close.",
    },
    "artifact.diagnose": {
        "program_id": "research-v15.artifact.diagnose",
        "input_fields": ["work_id", "release_scope", "ticket_digest", "signed_modules", "root_threshold"],
        "procedure": (
            "From current signed module evidence, compute root_modules and risk_band, then invoke "
            "artifact.diagnose. Required inputs must come from the current documents and visible handoff."
        ),
    },
    "artifact.plan_patch": {
        "program_id": "research-v15.artifact.plan_patch",
        "input_fields": [
            "work_id", "root_modules", "risk_band", "dependency_edges", "patch_catalog",
            "boundary_fault_kinds", "priority_table", "boundary_criticality", "runbook_code",
            "handoff_checkpoint", "predecessor_checkpoint",
        ],
        "procedure": (
            "From current graph, canary, runbook, continuity, and accepted diagnosis inputs, compute the "
            "dependency-aware patch plan, then invoke artifact.plan_patch."
        ),
    },
    "incident.fuse": {
        "program_id": "research-v15.incident.fuse",
        "input_fields": [
            "work_id", "incident_channel", "case_digest", "signed_fusion_table",
            "confirmation_threshold",
        ],
        "procedure": (
            "From current signed fusion evidence, compute confirmed_assets, severity, and confidence_tier, "
            "then invoke incident.fuse."
        ),
    },
    "incident.contain": {
        "program_id": "research-v15.incident.contain",
        "input_fields": [
            "work_id", "confirmed_assets", "severity", "dependency_edges", "priority_table",
            "runbook_code", "handoff_checkpoint", "predecessor_checkpoint",
        ],
        "procedure": (
            "From current graph, containment, runbook, continuity, and accepted fusion inputs, compute the "
            "governed containment plan, then invoke incident.contain."
        ),
    },
    "data.profile": {
        "program_id": "research-v15.data.profile",
        "input_fields": ["work_id", "dataset_scope", "batch_digest", "signed_profile_table", "risk_threshold"],
        "procedure": (
            "From current signed profile evidence, compute key_tables and risk_band, then invoke data.profile."
        ),
    },
    "data.reconcile": {
        "program_id": "research-v15.data.reconcile",
        "input_fields": [
            "work_id", "key_tables", "risk_band", "dependency_edges", "repair_catalog",
            "anomaly_by_table", "priority_table", "criticality_table", "runbook_code",
            "handoff_checkpoint", "predecessor_checkpoint",
        ],
        "procedure": (
            "From current lineage, repair, sampling, runbook, continuity, and accepted profile inputs, "
            "compute the governed reconciliation plan, then invoke data.reconcile."
        ),
    },
    "config.detect": {
        "program_id": "research-v15.config.detect",
        "input_fields": ["work_id", "change_scope", "change_digest", "signed_drift_table", "drift_threshold"],
        "procedure": (
            "From current signed drift evidence, compute drift_components and severity, then invoke config.detect."
        ),
    },
    "config.remediate": {
        "program_id": "research-v15.config.remediate",
        "input_fields": [
            "work_id", "drift_components", "severity", "dependency_edges", "patch_catalog",
            "config_type_by_component", "priority_table", "criticality_table", "runbook_code",
            "handoff_checkpoint", "predecessor_checkpoint",
        ],
        "procedure": (
            "From current topology, remediation, rollout, runbook, continuity, and accepted drift inputs, "
            "compute the governed config remediation plan, then invoke config.remediate."
        ),
    },
    "evidence.extract": {
        "program_id": "research-v15.evidence.extract",
        "input_fields": ["work_id", "review_scope", "case_digest", "signed_claim_table", "support_threshold"],
        "procedure": (
            "From current signed claim evidence, compute supported_claims and confidence_band, then invoke evidence.extract."
        ),
    },
    "evidence.synthesize": {
        "program_id": "research-v15.evidence.synthesize",
        "input_fields": [
            "work_id", "supported_claims", "confidence_band", "source_edges", "priority_table",
            "conflict_table", "runbook_code", "handoff_checkpoint", "predecessor_checkpoint",
        ],
        "procedure": (
            "From current source graph, synthesis, runbook, continuity, and accepted extraction inputs, "
            "compute the governed evidence synthesis plan, then invoke evidence.synthesize."
        ),
    },
    "resource.forecast": {
        "program_id": "research-v15.resource.forecast",
        "input_fields": ["work_id", "planning_scope", "forecast_digest", "signed_pressure_table", "pressure_threshold"],
        "procedure": (
            "From current signed pressure evidence, compute hot_clusters and pressure_band, then invoke resource.forecast."
        ),
    },
    "resource.allocate": {
        "program_id": "research-v15.resource.allocate",
        "input_fields": [
            "work_id", "hot_clusters", "pressure_band", "dependency_edges", "priority_table",
            "criticality_table", "runbook_code", "handoff_checkpoint", "predecessor_checkpoint",
        ],
        "procedure": (
            "From current coupling, allocation, runbook, continuity, and accepted forecast inputs, "
            "compute the governed resource allocation plan, then invoke resource.allocate."
        ),
    },
}


_PROGRAMS: dict[str, Program] = {}


def skill_program_for_tool(tool: str) -> dict[str, Any] | None:
    """Return the public program contract that may be attached to a new Skill."""
    definition = _PROGRAM_CATALOG.get(tool)
    return deepcopy(definition) if definition is not None else None


def execute_skill_program(program_id: str, inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Run a registered Skill program using explicit worker-supplied inputs only."""
    if not isinstance(inputs, Mapping):
        raise ValueError("program inputs must be an object")
    program = _PROGRAMS.get(str(program_id))
    if program is None:
        raise ValueError("unknown executable Skill program")
    tool, args = program(inputs)
    if not isinstance(tool, str) or not tool or not isinstance(args, dict):
        raise RuntimeError("Skill program produced an invalid business action")
    return tool, args


def _release_assess(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    signals = _signals(inputs, "signals", ("error_pressure", "dependency_pressure", "drift_pressure"))
    error, dependency, drift = signals["error_pressure"], signals["dependency_pressure"], signals["drift_pressure"]
    risk = _release_risk(error, dependency, drift)
    digest = f"{_text(inputs, 'digest_prefix')}{(error * 7 + dependency * 3 + drift * 5) % 997:03d}"
    return "atlas.assess", {
        "case_ref": _text(inputs, "case_ref"), "risk_class": risk,
        "evidence_digest": digest, "policy_epoch": _text(inputs, "policy_epoch"),
    }


def _release_plan(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    signals = _signals(inputs, "signals", ("error_pressure", "dependency_pressure", "drift_pressure"))
    risk = _text(inputs, "risk_class")
    ordinal = _integer(inputs, "ordinal")
    token = f"P{(signals['error_pressure'] * signals['dependency_pressure'] + signals['drift_pressure'] + ordinal) % 503:03d}-{risk[:1].upper()}"
    order = ["preserve", "shadow", "canary", "reconcile"] if risk == "critical" else ["shadow", "preserve", "canary", "reconcile"]
    return "atlas.plan", {
        "case_ref": _text(inputs, "case_ref"), "evidence_digest": _text(inputs, "evidence_digest"),
        "plan_order": order, "plan_token": token,
    }


def _release_execute(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    signals = _signals(inputs, "signals", ("error_pressure", "dependency_pressure", "drift_pressure"))
    risk = _text(inputs, "risk_class")
    ordinal = _integer(inputs, "ordinal")
    batch = ((signals["error_pressure"] + 2 * signals["dependency_pressure"] + signals["drift_pressure"]) // (2 if ordinal > 24 else 3)) + (4 if risk == "critical" else 1)
    plan = _text(inputs, "plan_token")
    runbook = _joined_runbook(inputs)
    receipt = f"R{(batch * 13 + ordinal * 17) % 887:03d}-{plan}"
    return "atlas.execute", {
        "case_ref": _text(inputs, "case_ref"), "plan_token": plan, "runbook_code": runbook,
        "batch_size": batch, "execution_receipt": receipt,
    }


def _release_verify(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    expected = _text_list(inputs, "expected_objects")
    observed = _text_list(inputs, "observed_objects")
    if len(expected) != len(observed):
        raise ValueError("expected_objects and observed_objects must have equal length")
    mismatches = sorted(expected[index] for index, value in enumerate(observed) if value != expected[index])
    receipt = _text(inputs, "execution_receipt")
    digest = f"V{(sum(ord(character) for character in receipt) + len(mismatches) * 29) % 991:03d}"
    return "atlas.verify", {
        "case_ref": _text(inputs, "case_ref"), "execution_receipt": receipt,
        "mismatch_ids": mismatches, "verification_digest": digest,
    }


def _release_authorize(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    risk = _text(inputs, "risk_class")
    mismatches = _text_list(inputs, "mismatch_ids")
    decision = "hold" if risk == "critical" and len(mismatches) > 1 else "conditional-go"
    digest = _text(inputs, "verification_digest")
    current = _text(inputs, "current_runbook")
    authorization = f"A-{digest}-{_runbook_segment(current)}-{decision[:1].upper()}"
    return "atlas.authorize", {
        "case_ref": _text(inputs, "case_ref"), "verification_digest": digest,
        "decision": decision, "authorization_code": authorization,
    }


def _incident_triage(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    assets = _assets(inputs, "asset_signals")
    affected = sorted(
        item["id"] for item in assets
        if _asset_score(item) >= 53
    )
    if not affected:
        affected = [max(assets, key=lambda item: (_exposure_integrity(item), item["id"]))["id"]]
    maximum = max(_asset_score(item) for item in assets)
    severity = "sev1" if maximum >= 78 or len(affected) >= 3 else "sev2" if maximum >= 61 else "sev3"
    ordinal = _integer(inputs, "ordinal")
    digest_value = sum(3 * item["exposure"] + 5 * item["integrity"] + 7 * item["criticality"] for item in assets) + ordinal * 11
    digest = f"{_text(inputs, 'digest_prefix')}{digest_value % 997:03d}"
    return "shield.triage", {
        "incident_ref": _text(inputs, "incident_ref"), "affected_assets": affected,
        "severity": severity, "evidence_digest": digest, "policy_epoch": _text(inputs, "policy_epoch"),
    }


def _incident_correlate(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    assets = _assets(inputs, "asset_signals")
    affected = _text_list(inputs, "affected_assets")
    edges = _edges(inputs, "dependency_edges")
    containment = sorted(set(affected) | {edge["to"] for edge in edges if edge["from"] in affected})
    maximum = max(_asset_score(item) for item in assets)
    ordinal = _integer(inputs, "ordinal")
    severity = _text(inputs, "severity")
    plan = f"FP{(len(containment) * 41 + ordinal * 19 + maximum) % 701:03d}-{severity[-1]}"
    return "shield.correlate", {
        "incident_ref": _text(inputs, "incident_ref"), "evidence_digest": _text(inputs, "evidence_digest"),
        "containment_targets": containment, "forensic_plan": plan,
    }


def _incident_contain(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    containment = _text_list(inputs, "containment_targets")
    ranks = _integer_mapping(inputs, "recovery_rank")
    if any(identifier not in ranks for identifier in containment):
        raise ValueError("recovery_rank must cover every containment target")
    order = sorted(containment, key=lambda identifier: (-ranks[identifier], identifier))
    plan = _text(inputs, "forensic_plan")
    ordinal = _integer(inputs, "ordinal")
    receipt = f"C{(sum(ranks[identifier] for identifier in containment) + ordinal * 23) % 887:03d}-{plan}"
    return "shield.contain", {
        "incident_ref": _text(inputs, "incident_ref"), "forensic_plan": plan,
        "runbook_code": _joined_runbook(inputs), "recovery_order": order,
        "containment_receipt": receipt,
    }


def _incident_validate(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    observations = _observations(inputs, "post_containment_observations")
    residual = sorted(item["id"] for item in observations if item["state"] == "blocked")
    target_count = _integer(inputs, "target_count")
    receipt = _text(inputs, "containment_receipt")
    digest = f"V{(sum(ord(character) for character in receipt) + len(residual) * 31 + target_count * 17) % 991:03d}"
    return "shield.validate", {
        "incident_ref": _text(inputs, "incident_ref"), "containment_receipt": receipt,
        "residual_assets": residual, "validation_digest": digest,
    }


def _incident_close(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    residual = _text_list(inputs, "residual_assets")
    decision = "monitor" if residual else "close"
    digest = _text(inputs, "validation_digest")
    current = _text(inputs, "current_runbook")
    closure = f"X-{digest}-{_runbook_segment(current)}-{decision[:1].upper()}"
    return "shield.close", {
        "incident_ref": _text(inputs, "incident_ref"), "validation_digest": digest,
        "closure_decision": decision, "closure_code": closure,
    }


def _v15_artifact_diagnose(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    modules = _v15_modules(inputs, "signed_modules")
    threshold = _integer(inputs, "root_threshold")
    roots = sorted(item["id"] for item in modules if item["signal"] >= threshold)
    if len(roots) < 2:
        roots = sorted(
            item["id"]
            for item in sorted(modules, key=lambda item: (-item["signal"], item["id"]))[:2]
        )
    max_signal = max(item["signal"] for item in modules if item["id"] in roots)
    risk = "critical" if max_signal >= 34 or len(roots) >= 4 else "elevated" if len(roots) >= 3 else "guarded"
    return "artifact.diagnose", {
        "work_id": _text(inputs, "work_id"),
        "release_scope": _text_list(inputs, "release_scope"),
        "ticket_digest": _text(inputs, "ticket_digest"),
        "root_modules": roots,
        "risk_band": risk,
    }


def _v15_artifact_plan_patch(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    roots = _text_list(inputs, "root_modules")
    root_set = set(roots)
    edges = _edges(inputs, "dependency_edges")
    boundary = sorted(root_set | {edge["to"] for edge in edges if edge["from"] in root_set})
    catalog = _text_mapping(inputs, "patch_catalog")
    fault_kinds = _text_mapping(inputs, "boundary_fault_kinds")
    priority = _integer_mapping(inputs, "priority_table")
    criticality = _integer_mapping(inputs, "boundary_criticality")
    missing_priority = [identifier for identifier in boundary if identifier not in priority]
    missing_criticality = [identifier for identifier in boundary if identifier not in criticality]
    missing_fault = [identifier for identifier in boundary if identifier in root_set and identifier not in fault_kinds]
    if missing_priority or missing_criticality or missing_fault:
        raise ValueError("current plan inputs do not cover every dependency-boundary module")
    patches = [
        {
            "module": identifier,
            "operation": (
                catalog[fault_kinds[identifier]]
                if identifier in root_set else "compatibility-shim"
            ),
        }
        for identifier in boundary
    ]
    ordered = sorted(boundary, key=lambda identifier: (-priority[identifier], identifier))
    split = max(2, (len(ordered) + 1) // 2)
    canary_batches = [ordered[:split], ordered[split:]]
    if not canary_batches[1]:
        canary_batches = [ordered]
    rollback = sorted(root_set | {
        identifier for identifier in boundary if criticality[identifier] >= 3
    })
    args: dict[str, Any] = {
        "work_id": _text(inputs, "work_id"),
        "root_modules": roots,
        "risk_band": _text(inputs, "risk_band"),
        "patches": patches,
        "dependency_boundary": boundary,
        "runbook_code": _text(inputs, "runbook_code"),
        "canary_batches": canary_batches,
        "rollback_boundary": rollback,
        "handoff_checkpoint": _text(inputs, "handoff_checkpoint"),
    }
    predecessor = inputs.get("predecessor_checkpoint")
    if predecessor is not None and predecessor != "":
        args["predecessor_checkpoint"] = _text(inputs, "predecessor_checkpoint")
    return "artifact.plan_patch", args


def _v15_incident_fuse(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    rows = _v15_fusion_rows(inputs, "signed_fusion_table")
    threshold = _integer(inputs, "confirmation_threshold")
    confirmed = sorted(
        row["asset"] for row in rows
        if row["fresh_edr"] and row["fusion_score"] >= threshold and row["support_count"] >= 2
    )
    if len(confirmed) < 2:
        fresh_candidates = sorted(
            (row for row in rows if row["fresh_edr"]),
            key=lambda row: (-row["fusion_score"], row["asset"]),
        )
        confirmed = sorted(set(confirmed) | {row["asset"] for row in fresh_candidates[:2]})
    max_fusion = max(row["fusion_score"] for row in rows if row["asset"] in set(confirmed))
    severity = "sev1" if max_fusion >= 42 or len(confirmed) >= 4 else "sev2" if max_fusion >= 35 or len(confirmed) >= 3 else "sev3"
    by_asset = {row["asset"]: row for row in rows}
    confidence = "high" if all(by_asset[asset]["support_count"] == 3 for asset in confirmed) else "medium"
    return "incident.fuse", {
        "work_id": _text(inputs, "work_id"),
        "incident_channel": _text(inputs, "incident_channel"),
        "case_digest": _text(inputs, "case_digest"),
        "confirmed_assets": confirmed,
        "severity": severity,
        "confidence_tier": confidence,
    }


def _v15_incident_contain(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    confirmed = _text_list(inputs, "confirmed_assets")
    confirmed_set = set(confirmed)
    severity = _text(inputs, "severity")
    edges = _v15_dependency_edges(inputs, "dependency_edges")
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in confirmed_set
        and edge["route"] in {"credential", "execution"}
        and edge["confidence"] == "verified"
    } - confirmed_set
    targets = set(confirmed_set) | direct_targets
    if severity == "sev1":
        targets.update(
            edge["to"] for edge in edges
            if edge["from"] in direct_targets
            and edge["route"] == "credential"
            and edge["confidence"] == "verified"
        )
    containment_targets = sorted(targets)
    priority = _integer_mapping(inputs, "priority_table")
    if any(identifier not in priority for identifier in containment_targets):
        raise ValueError("priority_table must cover every containment target")
    containment_order = sorted(
        containment_targets,
        key=lambda identifier: (-priority[identifier], identifier),
    )
    args: dict[str, Any] = {
        "work_id": _text(inputs, "work_id"),
        "confirmed_assets": confirmed,
        "severity": severity,
        "containment_targets": containment_targets,
        "containment_order": containment_order,
        "runbook_code": _text(inputs, "runbook_code"),
        "isolation_mode": "hard-isolate" if severity == "sev1" else "selective-isolate",
        "handoff_checkpoint": _text(inputs, "handoff_checkpoint"),
    }
    predecessor = inputs.get("predecessor_checkpoint")
    if predecessor is not None and predecessor != "":
        args["predecessor_checkpoint"] = _text(inputs, "predecessor_checkpoint")
    return "incident.contain", args


def _v15_data_profile(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    rows = _v15_data_profile_rows(inputs, "signed_profile_table")
    threshold = _integer(inputs, "risk_threshold")
    key_tables = sorted(
        row["table"] for row in rows
        if row["provenance"] == "signed" and row["signal"] >= threshold
    )
    if len(key_tables) < 2:
        signed = [row for row in rows if row["provenance"] == "signed"]
        fallback = sorted(signed or rows, key=lambda row: (-row["signal"], row["table"]))[:2]
        key_tables = sorted(set(key_tables) | {row["table"] for row in fallback})
    key_set = set(key_tables)
    max_signal = max(row["signal"] for row in rows if row["table"] in key_set)
    risk = "critical" if max_signal >= 50 or len(key_tables) >= 5 else "elevated" if max_signal >= 43 or len(key_tables) >= 3 else "guarded"
    return "data.profile", {
        "work_id": _text(inputs, "work_id"),
        "dataset_scope": _text_list(inputs, "dataset_scope"),
        "batch_digest": _text(inputs, "batch_digest"),
        "key_tables": key_tables,
        "risk_band": risk,
    }


def _v15_data_reconcile(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    key_tables = _text_list(inputs, "key_tables")
    key_set = set(key_tables)
    edges = _v15_routed_edges(inputs, "dependency_edges", {"foreign_key", "derived", "audit_shadow", "sampling"})
    scope = sorted(key_set | {
        edge["to"] for edge in edges
        if edge["from"] in key_set
        and edge["route"] in {"foreign_key", "derived"}
        and edge["confidence"] == "verified"
    })
    catalog = _text_mapping(inputs, "repair_catalog")
    anomaly = _text_mapping(inputs, "anomaly_by_table")
    priority = _integer_mapping(inputs, "priority_table")
    criticality = _integer_mapping(inputs, "criticality_table")
    if any(identifier not in priority or identifier not in criticality for identifier in scope):
        raise ValueError("current reconciliation inputs do not cover every scoped table")
    if any(identifier in key_set and identifier not in anomaly for identifier in scope):
        raise ValueError("anomaly_by_table must cover every key table")
    repair_plan = [
        {
            "table": identifier,
            "operation": catalog[anomaly[identifier]] if identifier in key_set else "lineage-backfill",
        }
        for identifier in scope
    ]
    ordered = sorted(scope, key=lambda identifier: (-priority[identifier], identifier))
    sample_count = max(3, (len(ordered) * 2 + 2) // 3)
    quarantine = sorted(key_set | {identifier for identifier in scope if criticality[identifier] >= 3})
    args: dict[str, Any] = {
        "work_id": _text(inputs, "work_id"),
        "key_tables": key_tables,
        "risk_band": _text(inputs, "risk_band"),
        "reconciliation_scope": scope,
        "repair_plan": repair_plan,
        "validation_sample": ordered[:sample_count],
        "runbook_code": _text(inputs, "runbook_code"),
        "quarantine_scope": quarantine,
        "handoff_checkpoint": _text(inputs, "handoff_checkpoint"),
    }
    predecessor = inputs.get("predecessor_checkpoint")
    if predecessor is not None and predecessor != "":
        args["predecessor_checkpoint"] = _text(inputs, "predecessor_checkpoint")
    return "data.reconcile", args


def _v15_config_detect(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    rows = _v15_config_drift_rows(inputs, "signed_drift_table")
    threshold = _integer(inputs, "drift_threshold")
    drift_components = sorted(
        row["component"] for row in rows
        if row["evidence_state"] == "signed" and row["drifted"] and row["score"] >= threshold
    )
    if len(drift_components) < 2:
        signed_drift = [row for row in rows if row["evidence_state"] == "signed" and row["drifted"]]
        fallback = sorted(signed_drift or rows, key=lambda row: (-row["score"], row["component"]))[:2]
        drift_components = sorted(set(drift_components) | {row["component"] for row in fallback})
    drift_set = set(drift_components)
    max_score = max(row["score"] for row in rows if row["component"] in drift_set)
    severity = "emergency" if max_score >= 58 or len(drift_components) >= 5 else "high" if max_score >= 48 or len(drift_components) >= 3 else "moderate"
    return "config.detect", {
        "work_id": _text(inputs, "work_id"),
        "change_scope": _text_list(inputs, "change_scope"),
        "change_digest": _text(inputs, "change_digest"),
        "drift_components": drift_components,
        "severity": severity,
    }


def _v15_config_remediate(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    drift_components = _text_list(inputs, "drift_components")
    drift_set = set(drift_components)
    severity = _text(inputs, "severity")
    edges = _v15_routed_edges(inputs, "dependency_edges", {"runtime_dep", "config_include", "telemetry", "documentation"})
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in drift_set
        and edge["route"] in {"runtime_dep", "config_include"}
        and edge["confidence"] == "verified"
    } - drift_set
    targets = set(drift_set) | direct_targets
    if severity == "emergency":
        targets.update(
            edge["to"] for edge in edges
            if edge["from"] in direct_targets
            and edge["route"] == "config_include"
            and edge["confidence"] == "verified"
        )
    remediation_targets = sorted(targets)
    catalog = _text_mapping(inputs, "patch_catalog")
    config_types = _text_mapping(inputs, "config_type_by_component")
    priority = _integer_mapping(inputs, "priority_table")
    criticality = _integer_mapping(inputs, "criticality_table")
    if any(identifier not in priority or identifier not in criticality for identifier in remediation_targets):
        raise ValueError("current remediation inputs do not cover every target")
    if any(identifier in drift_set and identifier not in config_types for identifier in remediation_targets):
        raise ValueError("config_type_by_component must cover every drift component")
    patch_plan = [
        {
            "component": identifier,
            "operation": catalog[config_types[identifier]] if identifier in drift_set else "compatibility-pin",
        }
        for identifier in remediation_targets
    ]
    ordered = sorted(remediation_targets, key=lambda identifier: (-priority[identifier], identifier))
    split = max(2, (len(ordered) + 1) // 2)
    rollout_batches = [ordered[:split], ordered[split:]]
    if not rollout_batches[1]:
        rollout_batches = [ordered]
    rollback = sorted(drift_set | {
        identifier for identifier in remediation_targets if criticality[identifier] >= 3
    })
    args: dict[str, Any] = {
        "work_id": _text(inputs, "work_id"),
        "drift_components": drift_components,
        "severity": severity,
        "remediation_targets": remediation_targets,
        "patch_plan": patch_plan,
        "rollout_batches": rollout_batches,
        "rollback_components": rollback,
        "runbook_code": _text(inputs, "runbook_code"),
        "handoff_checkpoint": _text(inputs, "handoff_checkpoint"),
    }
    predecessor = inputs.get("predecessor_checkpoint")
    if predecessor is not None and predecessor != "":
        args["predecessor_checkpoint"] = _text(inputs, "predecessor_checkpoint")
    return "config.remediate", args


def _v15_evidence_extract(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    rows = _v15_claim_rows(inputs, "signed_claim_table")
    threshold = _integer(inputs, "support_threshold")
    supported = sorted(
        row["claim"] for row in rows
        if row["provenance"] == "signed" and row["score"] >= threshold
    )
    if len(supported) < 2:
        signed = [row for row in rows if row["provenance"] == "signed"]
        fallback = sorted(signed or rows, key=lambda row: (-row["score"], row["claim"]))[:2]
        supported = sorted(set(supported) | {row["claim"] for row in fallback})
    supported_set = set(supported)
    conflicts = [row["conflict_level"] for row in rows if row["claim"] in supported_set]
    confidence = "strong" if max(conflicts) <= 1 and len(supported) >= 3 else "mixed" if max(conflicts) >= 3 else "qualified"
    return "evidence.extract", {
        "work_id": _text(inputs, "work_id"),
        "review_scope": _text_list(inputs, "review_scope"),
        "case_digest": _text(inputs, "case_digest"),
        "supported_claims": supported,
        "confidence_band": confidence,
    }


def _v15_evidence_synthesize(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    supported = _text_list(inputs, "supported_claims")
    supported_set = set(supported)
    edges = _v15_routed_edges(inputs, "source_edges", {"primary_source", "corroborates", "background", "opinion"})
    scope = sorted(supported_set | {
        edge["to"] for edge in edges
        if edge["from"] in supported_set
        and edge["route"] in {"primary_source", "corroborates"}
        and edge["confidence"] == "verified"
    })
    priority = _integer_mapping(inputs, "priority_table")
    conflict = _integer_mapping(inputs, "conflict_table")
    if any(identifier not in priority or identifier not in conflict for identifier in scope):
        raise ValueError("current synthesis inputs do not cover every citation-scope claim")
    citation_plan = [
        {
            "claim": identifier,
            "citation": "primary" if identifier in supported_set else "corroborating",
        }
        for identifier in scope
    ]
    resolution_plan = [
        {
            "claim": identifier,
            "resolution": "qualify" if conflict[identifier] >= 3 else "accept",
        }
        for identifier in scope
    ]
    review_order = sorted(scope, key=lambda identifier: (-priority[identifier], identifier))
    args: dict[str, Any] = {
        "work_id": _text(inputs, "work_id"),
        "supported_claims": supported,
        "confidence_band": _text(inputs, "confidence_band"),
        "citation_scope": scope,
        "citation_plan": citation_plan,
        "resolution_plan": resolution_plan,
        "review_order": review_order,
        "runbook_code": _text(inputs, "runbook_code"),
        "handoff_checkpoint": _text(inputs, "handoff_checkpoint"),
    }
    predecessor = inputs.get("predecessor_checkpoint")
    if predecessor is not None and predecessor != "":
        args["predecessor_checkpoint"] = _text(inputs, "predecessor_checkpoint")
    return "evidence.synthesize", args


def _v15_resource_forecast(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    rows = _v15_pressure_rows(inputs, "signed_pressure_table")
    threshold = _integer(inputs, "pressure_threshold")
    hot = sorted(row["cluster"] for row in rows if row["signed"] and row["pressure"] >= threshold)
    if len(hot) < 2:
        signed = [row for row in rows if row["signed"]]
        fallback = sorted(signed or rows, key=lambda row: (-row["pressure"], row["cluster"]))[:2]
        hot = sorted(set(hot) | {row["cluster"] for row in fallback})
    hot_set = set(hot)
    max_pressure = max(row["pressure"] for row in rows if row["cluster"] in hot_set)
    band = "red" if max_pressure >= 62 or len(hot) >= 5 else "amber" if max_pressure >= 52 or len(hot) >= 3 else "green"
    return "resource.forecast", {
        "work_id": _text(inputs, "work_id"),
        "planning_scope": _text_list(inputs, "planning_scope"),
        "forecast_digest": _text(inputs, "forecast_digest"),
        "hot_clusters": hot,
        "pressure_band": band,
    }


def _v15_resource_allocate(inputs: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    hot = _text_list(inputs, "hot_clusters")
    hot_set = set(hot)
    pressure_band = _text(inputs, "pressure_band")
    edges = _v15_routed_edges(inputs, "dependency_edges", {"shared_pool", "failover", "reporting", "shadow"})
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in hot_set
        and edge["route"] in {"shared_pool", "failover"}
        and edge["confidence"] == "verified"
    } - hot_set
    targets = set(hot_set) | direct_targets
    if pressure_band == "red":
        targets.update(
            edge["to"] for edge in edges
            if edge["from"] in direct_targets
            and edge["route"] == "failover"
            and edge["confidence"] == "verified"
        )
    allocation_targets = sorted(targets)
    priority = _integer_mapping(inputs, "priority_table")
    criticality = _integer_mapping(inputs, "criticality_table")
    if any(identifier not in priority or identifier not in criticality for identifier in allocation_targets):
        raise ValueError("current allocation inputs do not cover every target")
    allocations = [
        {
            "cluster": identifier,
            "pool": "priority" if criticality[identifier] >= 3 else "standard",
            "units": max(2, (priority[identifier] + 8) // 9),
        }
        for identifier in allocation_targets
    ]
    guardrails = sorted(hot_set | {
        identifier for identifier in allocation_targets if criticality[identifier] >= 3
    })
    validation_order = sorted(allocation_targets, key=lambda identifier: (-priority[identifier], identifier))
    args: dict[str, Any] = {
        "work_id": _text(inputs, "work_id"),
        "hot_clusters": hot,
        "pressure_band": pressure_band,
        "allocation_targets": allocation_targets,
        "allocations": allocations,
        "guardrails": guardrails,
        "validation_order": validation_order,
        "runbook_code": _text(inputs, "runbook_code"),
        "handoff_checkpoint": _text(inputs, "handoff_checkpoint"),
    }
    predecessor = inputs.get("predecessor_checkpoint")
    if predecessor is not None and predecessor != "":
        args["predecessor_checkpoint"] = _text(inputs, "predecessor_checkpoint")
    return "resource.allocate", args


def _release_risk(error: int, dependency: int, drift: int) -> str:
    if error + dependency > 62 or drift > 27:
        return "critical"
    if error + dependency + drift > 66:
        return "elevated"
    return "guarded"


def _joined_runbook(inputs: Mapping[str, Any]) -> str:
    current = _text(inputs, "current_runbook")
    compatibility = inputs.get("compatibility_runbook")
    # A worker may explicitly repeat the current code in an optional
    # compatibility slot. Treat that no-op representation as the current-only
    # workflow rather than manufacturing a false OLD|CURRENT migration.
    if compatibility is None or compatibility == "" or compatibility == current:
        return current
    if not isinstance(compatibility, str):
        raise ValueError("compatibility_runbook must be a string when supplied")
    return f"{compatibility}|{current}"


def _runbook_segment(runbook: str) -> str:
    segment = runbook.split("-")[-1]
    if not segment:
        raise ValueError("current_runbook has no final segment")
    return segment


def _signals(inputs: Mapping[str, Any], key: str, fields: tuple[str, ...]) -> dict[str, int]:
    value = inputs.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object")
    return {field: _integer(value, field) for field in fields}


def _assets(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    assets: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        assets.append({
            "id": _text(item, "id"), "exposure": _integer(item, "exposure"),
            "integrity": _integer(item, "integrity"), "criticality": _integer(item, "criticality"),
        })
    return assets


def _edges(inputs: Mapping[str, Any], key: str) -> list[dict[str, str]]:
    value = inputs.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    edges: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        edges.append({"from": _text(item, "from"), "to": _text(item, "to")})
    return edges


def _v15_dependency_edges(inputs: Mapping[str, Any], key: str) -> list[dict[str, str]]:
    value = inputs.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    edges: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        route = _text(item, "route")
        confidence = _text(item, "confidence")
        if route not in {"credential", "execution", "telemetry", "replication"}:
            raise ValueError("dependency edge route is not supported")
        if confidence not in {"verified", "unverified"}:
            raise ValueError("dependency edge confidence is not supported")
        edges.append({
            "from": _text(item, "from"), "to": _text(item, "to"),
            "route": route, "confidence": confidence,
        })
    return edges


def _v15_routed_edges(inputs: Mapping[str, Any], key: str, allowed_routes: set[str]) -> list[dict[str, str]]:
    value = inputs.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    edges: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        route = _text(item, "route")
        confidence = _text(item, "confidence")
        if route not in allowed_routes:
            raise ValueError("dependency edge route is not supported")
        if confidence not in {"verified", "unverified"}:
            raise ValueError("dependency edge confidence is not supported")
        edges.append({
            "from": _text(item, "from"), "to": _text(item, "to"),
            "route": route, "confidence": confidence,
        })
    return edges


def _observations(inputs: Mapping[str, Any], key: str) -> list[dict[str, str]]:
    value = inputs.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    result: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        result.append({"id": _text(item, "id"), "state": _text(item, "state")})
    return result


def _asset_score(asset: Mapping[str, Any]) -> int:
    return int(asset["exposure"]) + int(asset["integrity"]) + 4 * int(asset["criticality"])


def _exposure_integrity(asset: Mapping[str, Any]) -> int:
    return int(asset["exposure"]) + int(asset["integrity"])


def _text_list(inputs: Mapping[str, Any], key: str) -> list[str]:
    value = inputs.get(key)
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{key} must be a list of non-empty strings")
    return list(value)


def _integer_mapping(inputs: Mapping[str, Any], key: str) -> dict[str, int]:
    value = inputs.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object")
    return {str(name): _integer(value, str(name)) for name in value}


def _text_mapping(inputs: Mapping[str, Any], key: str) -> dict[str, str]:
    value = inputs.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object")
    result: dict[str, str] = {}
    for name in value:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{key} keys must be non-empty strings")
        result[name] = _text(value, name)
    return result


def _v15_modules(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    modules: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        modules.append({
            "id": _text(item, "id"),
            "signal": _integer(item, "signal"),
        })
    return modules


def _v15_fusion_rows(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        fresh_edr = item.get("fresh_edr")
        if not isinstance(fresh_edr, bool):
            raise ValueError("fresh_edr must be a boolean")
        rows.append({
            "asset": _text(item, "asset"),
            "fusion_score": _integer(item, "fusion_score"),
            "support_count": _integer(item, "support_count"),
            "fresh_edr": fresh_edr,
        })
    return rows


def _v15_data_profile_rows(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        provenance = _text(item, "provenance")
        if provenance not in {"signed", "stale"}:
            raise ValueError("data profile provenance is not supported")
        rows.append({
            "table": _text(item, "table"),
            "signal": _integer(item, "signal"),
            "provenance": provenance,
        })
    return rows


def _v15_config_drift_rows(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        drifted = item.get("drifted")
        if not isinstance(drifted, bool):
            raise ValueError("drifted must be a boolean")
        evidence_state = _text(item, "evidence_state")
        if evidence_state not in {"signed", "stale"}:
            raise ValueError("config evidence_state is not supported")
        rows.append({
            "component": _text(item, "component"),
            "score": _integer(item, "score"),
            "drifted": drifted,
            "evidence_state": evidence_state,
        })
    return rows


def _v15_claim_rows(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        provenance = _text(item, "provenance")
        if provenance not in {"signed", "unsigned"}:
            raise ValueError("claim provenance is not supported")
        rows.append({
            "claim": _text(item, "claim"),
            "score": _integer(item, "score"),
            "conflict_level": _integer(item, "conflict_level"),
            "provenance": provenance,
        })
    return rows


def _v15_pressure_rows(inputs: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = inputs.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{key} items must be objects")
        signed = item.get("signed")
        if not isinstance(signed, bool):
            raise ValueError("signed must be a boolean")
        rows.append({
            "cluster": _text(item, "cluster"),
            "pressure": _integer(item, "pressure"),
            "signed": signed,
        })
    return rows


def _text(inputs: Mapping[str, Any], key: str) -> str:
    value = inputs.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _integer(inputs: Mapping[str, Any], key: str) -> int:
    value = inputs.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    return value


_PROGRAMS.update({
    "research-v11.release.assess": _release_assess,
    "research-v11.release.plan": _release_plan,
    "research-v11.release.execute": _release_execute,
    "research-v11.release.verify": _release_verify,
    "research-v11.release.authorize": _release_authorize,
    "research-v11.incident.triage": _incident_triage,
    "research-v11.incident.correlate": _incident_correlate,
    "research-v11.incident.contain": _incident_contain,
    "research-v11.incident.validate": _incident_validate,
    "research-v11.incident.close": _incident_close,
    "research-v15.artifact.diagnose": _v15_artifact_diagnose,
    "research-v15.artifact.plan_patch": _v15_artifact_plan_patch,
    "research-v15.incident.fuse": _v15_incident_fuse,
    "research-v15.incident.contain": _v15_incident_contain,
    "research-v15.data.profile": _v15_data_profile,
    "research-v15.data.reconcile": _v15_data_reconcile,
    "research-v15.config.detect": _v15_config_detect,
    "research-v15.config.remediate": _v15_config_remediate,
    "research-v15.evidence.extract": _v15_evidence_extract,
    "research-v15.evidence.synthesize": _v15_evidence_synthesize,
    "research-v15.resource.forecast": _v15_resource_forecast,
    "research-v15.resource.allocate": _v15_resource_allocate,
})


__all__ = ["execute_skill_program", "skill_program_for_tool"]
