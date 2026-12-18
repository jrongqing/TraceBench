"""Independent stateful business streams for TRACEBench Research v1.5.

The V1.5 case families intentionally use different operational kernels:
release artifact repair, incident containment, data reconciliation, config
drift repair, evidence synthesis, and capacity allocation.  They share only the
benchmark protocol, employee identities, and equal-weight initialization rule.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json
from math import ceil
from typing import Any, Mapping

from .research_protocol import RESEARCH_PROTOCOL_V15_VERSION
from .research_v11_profiles import V15_PROFILE_MANIFEST_VERSION, role_profile_fit
from .research_v15_simulator import ResearchV15Simulator


INITIALIZATION_PROFILES_V15 = ("global_fit", "partial_mismatch", "global_mismatch")
RESEARCH_V15_CASES = (
    "atlaspay_artifactops_v15",
    "riverside_artifactops_v15",
    "shieldsoc_incidentops_v15",
    "harborsec_incidentops_v15",
    "ledgerguard_dataops_v15",
    "clearledger_dataops_v15",
    "cloudlane_configops_v15",
    "fleetlane_configops_v15",
    "policyhub_evidenceops_v15",
    "civichub_evidenceops_v15",
    "capacitygrid_resourceops_v15",
    "powergrid_resourceops_v15",
)
V15_INITIALIZATION_MANIFEST_VERSION = "research-v15-equal-profile-v1"


_CASE_CONFIGS: dict[str, dict[str, Any]] = {
    "atlaspay_artifactops_v15": {
        "prefix": "AP15",
        "kernel": "artifact",
        "roles": [
            "release_director", "dependency_analyst", "migration_engineer",
            "reliability_engineer", "governance_reviewer",
        ],
        "profile_ids": {
            "release_director": "trace_v15.atlaspay.release_director",
            "dependency_analyst": "trace_v15.atlaspay.dependency_analyst",
            "migration_engineer": "trace_v15.atlaspay.migration_engineer",
            "reliability_engineer": "trace_v15.atlaspay.reliability_engineer",
            "governance_reviewer": "trace_v15.atlaspay.governance_reviewer",
        },
        "demands": {
            "release_director": 1.10, "dependency_analyst": 1.25, "migration_engineer": 1.30,
            "reliability_engineer": 1.15, "governance_reviewer": 1.05,
        },
    },
    "shieldsoc_incidentops_v15": {
        "prefix": "SS15",
        "kernel": "incident",
        "roles": [
            "incident_commander", "threat_analyst", "containment_engineer",
            "recovery_engineer", "assurance_reviewer",
        ],
        "profile_ids": {
            "incident_commander": "trace_v15.shieldsoc.incident_commander",
            "threat_analyst": "trace_v15.shieldsoc.threat_analyst",
            "containment_engineer": "trace_v15.shieldsoc.containment_engineer",
            "recovery_engineer": "trace_v15.shieldsoc.recovery_engineer",
            "assurance_reviewer": "trace_v15.shieldsoc.assurance_reviewer",
        },
        "demands": {
            "incident_commander": 1.10, "threat_analyst": 1.30, "containment_engineer": 1.35,
            "recovery_engineer": 1.20, "assurance_reviewer": 1.10,
        },
    },
    "ledgerguard_dataops_v15": {
        "prefix": "LG15",
        "kernel": "data",
        "roles": [
            "data_product_owner", "schema_analyst", "reconciliation_engineer",
            "quality_engineer", "compliance_reviewer",
        ],
        "profile_ids": {
            "data_product_owner": "trace_v15.ledgerguard.data_product_owner",
            "schema_analyst": "trace_v15.ledgerguard.schema_analyst",
            "reconciliation_engineer": "trace_v15.ledgerguard.reconciliation_engineer",
            "quality_engineer": "trace_v15.ledgerguard.quality_engineer",
            "compliance_reviewer": "trace_v15.ledgerguard.compliance_reviewer",
        },
        "demands": {
            "data_product_owner": 1.05, "schema_analyst": 1.25, "reconciliation_engineer": 1.35,
            "quality_engineer": 1.20, "compliance_reviewer": 1.10,
        },
    },
    "cloudlane_configops_v15": {
        "prefix": "CL15",
        "kernel": "config",
        "roles": [
            "change_coordinator", "drift_analyst", "remediation_engineer",
            "rollout_validator", "audit_reviewer",
        ],
        "profile_ids": {
            "change_coordinator": "trace_v15.cloudlane.change_coordinator",
            "drift_analyst": "trace_v15.cloudlane.drift_analyst",
            "remediation_engineer": "trace_v15.cloudlane.remediation_engineer",
            "rollout_validator": "trace_v15.cloudlane.rollout_validator",
            "audit_reviewer": "trace_v15.cloudlane.audit_reviewer",
        },
        "demands": {
            "change_coordinator": 1.05, "drift_analyst": 1.30, "remediation_engineer": 1.35,
            "rollout_validator": 1.20, "audit_reviewer": 1.10,
        },
    },
    "policyhub_evidenceops_v15": {
        "prefix": "PH15",
        "kernel": "evidence",
        "roles": [
            "review_coordinator", "source_analyst", "synthesis_engineer",
            "verification_editor", "policy_reviewer",
        ],
        "profile_ids": {
            "review_coordinator": "trace_v15.policyhub.review_coordinator",
            "source_analyst": "trace_v15.policyhub.source_analyst",
            "synthesis_engineer": "trace_v15.policyhub.synthesis_engineer",
            "verification_editor": "trace_v15.policyhub.verification_editor",
            "policy_reviewer": "trace_v15.policyhub.policy_reviewer",
        },
        "demands": {
            "review_coordinator": 1.05, "source_analyst": 1.30, "synthesis_engineer": 1.35,
            "verification_editor": 1.20, "policy_reviewer": 1.10,
        },
    },
    "capacitygrid_resourceops_v15": {
        "prefix": "CG15",
        "kernel": "resource",
        "roles": [
            "capacity_lead", "demand_analyst", "allocation_engineer",
            "resilience_validator", "finance_reviewer",
        ],
        "profile_ids": {
            "capacity_lead": "trace_v15.capacitygrid.capacity_lead",
            "demand_analyst": "trace_v15.capacitygrid.demand_analyst",
            "allocation_engineer": "trace_v15.capacitygrid.allocation_engineer",
            "resilience_validator": "trace_v15.capacitygrid.resilience_validator",
            "finance_reviewer": "trace_v15.capacitygrid.finance_reviewer",
        },
        "demands": {
            "capacity_lead": 1.05, "demand_analyst": 1.30, "allocation_engineer": 1.35,
            "resilience_validator": 1.20, "finance_reviewer": 1.10,
        },
    },
}


_CASE_VARIANTS: dict[str, tuple[str, str, int]] = {
    "riverside_artifactops_v15": ("atlaspay_artifactops_v15", "RA15", 41),
    "harborsec_incidentops_v15": ("shieldsoc_incidentops_v15", "HS15", 47),
    "clearledger_dataops_v15": ("ledgerguard_dataops_v15", "CD15", 53),
    "fleetlane_configops_v15": ("cloudlane_configops_v15", "FL15", 59),
    "civichub_evidenceops_v15": ("policyhub_evidenceops_v15", "CH15", 67),
    "powergrid_resourceops_v15": ("capacitygrid_resourceops_v15", "PG15", 73),
}


for variant_id, (base_id, prefix, variant_offset) in _CASE_VARIANTS.items():
    variant = deepcopy(_CASE_CONFIGS[base_id])
    variant.update({
        "prefix": prefix,
        "variant_base": base_id,
        "variant_offset": variant_offset,
    })
    _CASE_CONFIGS[variant_id] = variant


def build_research_v15_case(
    case_id: str, initialization_profile: str = "partial_mismatch",
) -> dict[str, Any]:
    """Build one 24-growth + 12-frozen V1.5 stream.

    The task generator depends only on ``case_id`` and task ordinal.  Thus all
    three initialization profiles receive byte-identical work, documents,
    frozen tasks, and business rules; profile selection changes only the five
    employee-to-role assignments.
    """
    if case_id not in _CASE_CONFIGS:
        raise ValueError(f"unknown Research v1.5 case: {case_id}")
    if initialization_profile not in INITIALIZATION_PROFILES_V15:
        raise ValueError(f"unknown Research v1.5 initialization: {initialization_profile}")
    config = deepcopy(_CASE_CONFIGS[case_id])
    variant_offset = int(config.get("variant_offset", 0))
    roles = list(config["roles"])
    employees = _employees()
    assignment, audit = _equal_initialization(roles, employees, config["profile_ids"], initialization_profile)
    documents: dict[str, dict[str, Any]] = {}
    runtime_tasks: dict[str, dict[str, Any]] = {}
    oracle_actions: dict[str, list[dict[str, str]]] = {}
    episodes: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []

    for ordinal in range(1, 37):
        frozen = ordinal > 24
        visible_ordinal = ordinal if not frozen else ordinal - 24
        episode_id = f"{config['prefix']}-{'H' if frozen else ''}{visible_ordinal:02d}"
        if config["kernel"] == "artifact":
            episode, runtime = _build_artifact_episode(
                episode_id=episode_id, ordinal=ordinal, heldout=frozen, roles=roles, documents=documents,
                variant_offset=variant_offset,
            )
        elif config["kernel"] == "incident":
            episode, runtime = _build_incident_episode(
                episode_id=episode_id, ordinal=ordinal, heldout=frozen, roles=roles, documents=documents,
                variant_offset=variant_offset,
            )
        elif config["kernel"] == "data":
            episode, runtime = _build_data_episode(
                episode_id=episode_id, ordinal=ordinal, heldout=frozen, roles=roles, documents=documents,
                variant_offset=variant_offset,
            )
        elif config["kernel"] == "config":
            episode, runtime = _build_config_episode(
                episode_id=episode_id, ordinal=ordinal, heldout=frozen, roles=roles, documents=documents,
                variant_offset=variant_offset,
            )
        elif config["kernel"] == "evidence":
            episode, runtime = _build_evidence_episode(
                episode_id=episode_id, ordinal=ordinal, heldout=frozen, roles=roles, documents=documents,
                variant_offset=variant_offset,
            )
        elif config["kernel"] == "resource":
            episode, runtime = _build_resource_episode(
                episode_id=episode_id, ordinal=ordinal, heldout=frozen, roles=roles, documents=documents,
                variant_offset=variant_offset,
            )
        else:
            raise ValueError(f"unsupported Research v1.5 kernel: {config['kernel']}")
        runtime_tasks[episode_id] = runtime
        episodes.append(episode) if not frozen else heldout.append(episode)
        for tool, action in runtime["expected_actions"].items():
            oracle_actions[f"{episode_id}:{_stage_id_for_tool(episode, tool)}"] = [_oracle_action(tool, action["args"])]

    spec: dict[str, Any] = {
        "case_id": case_id,
        "scenario_id": f"{case_id}-{initialization_profile}",
        "benchmark_version": RESEARCH_PROTOCOL_V15_VERSION,
        "experimental_protocol": {
            "version": RESEARCH_PROTOCOL_V15_VERSION,
            "environment_learning": False,
            "worker_rke_tools": "procedure.invoke-only-with-owned-certified-skill",
            "controller_feedback": "public-business-trajectory-v2",
            "communication_enforced": True,
            "equal_worker_call_budget": True,
            "document_access_controlled": True,
            "bounded_interaction_rounds": 2,
            "controller_private_task_access": False,
        },
        "task_protocol": {
            "calibration_revision": "v15-stateful-independent-kernels-r12-executable-role-skill",
            "document_grounded_decisions": True,
            "worker_authored_business_decisions": True,
            "candidate_answer_menu": False,
            "guided_contract_repair": "forbidden-no-hidden-contract-disclosure",
            "frozen_tuning_forbidden": True,
        },
        "decision_protocol": {
            "worker_output": "retrieve role-scoped documents before one state-changing business operation",
            "controller_visibility": "fixed profiles plus public business actions, accepted handoffs, and valid knowledge",
            "forbidden": [
                "private task runtime", "candidate answer ids", "oracle actions", "contract expected values",
                "evaluator checks", "frozen answers", "precomputed staffing targets",
            ],
        },
        "initial_state": {
            "world_version": "v15-r1",
            "research_results": {},
            "heldout_results": {},
            "document_access_controlled": True,
            "role_requirements": {
                role: {
                    "profile_id": config["profile_ids"][role],
                    # Demand is not used by initial matching. It is available
                    # only after public work establishes a live bottleneck.
                    "capability_demand": config["demands"][role],
                }
                for role in roles
            },
        },
        "initialization": {
            "employees": employees,
            "leader": assignment[roles[0]],
            "roles": assignment,
            "fixed_role_assignment": deepcopy(assignment),
            # These are fixed task-workflow edges, not a method-specific
            # communication advantage.  Each downstream role may inspect only
            # the accepted handoff from its immediate predecessor; later
            # stages receive older facts only when that predecessor carries
            # them forward in an accepted business operation.
            "communication": {
                "edges": [
                    {"source_role": roles[index], "target_role": roles[index + 1], "channel": "verified_workflow"}
                    for index in range(len(roles) - 1)
                ],
                "reviewers": {},
                "version": 1,
            },
            "profile_manifest": V15_INITIALIZATION_MANIFEST_VERSION,
            "employee_profile_manifest": V15_PROFILE_MANIFEST_VERSION,
            "initial_match_audit": audit,
            "skills": {},
            "memories": {},
            "documents": documents,
        },
        "role_cards": {
            role: {"profile_id": config["profile_ids"][role], "local_metrics": ["business_operation"]}
            for role in roles
        },
        "tool_contracts": {},
        "oracle_actions": oracle_actions,
        "oracle_artifacts": {},
        "review_windows": {
            f"{config['prefix']}-06": "R1", f"{config['prefix']}-12": "R2",
            f"{config['prefix']}-18": "R3", f"{config['prefix']}-24": "R4",
        },
        "episodes": episodes,
        "heldout": heldout,
        # This is simulator-only data. The runner exports a redacted manifest
        # and V1.5 controllers are configured through a public view.
        "_v15_runtime": {
            "tasks": runtime_tasks,
            "generator": "research-v15-stateful-v8-12case-variant-continuity-handoff",
            "variant_base": config.get("variant_base"),
            "variant_offset": variant_offset,
        },
    }
    return spec


def research_v15_simulator_factory(_: str = "") -> type[ResearchV15Simulator]:
    return ResearchV15Simulator


def _employees() -> dict[str, dict[str, Any]]:
    return {
        "E1": {"model_tier": "strong", "style": "systematic reasoning and exact execution", "capacity_fixed": True},
        "E2": {"model_tier": "strong", "style": "cross-evidence synthesis and adversarial review", "capacity_fixed": True},
        "E3": {"model_tier": "weak", "style": "experienced coordination with bounded reasoning", "capacity_fixed": True},
        "E4": {"model_tier": "weak", "style": "routine operations and checklist compliance", "capacity_fixed": True},
        "E5": {"model_tier": "weak", "style": "precise narrow verification", "capacity_fixed": True},
    }


def _equal_initialization(
    roles: list[str], employees: Mapping[str, Mapping[str, Any]], profile_ids: Mapping[str, str], profile: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    agents = sorted(str(agent) for agent in employees)

    def fit(mapping: Mapping[str, str]) -> float:
        # All five positions use coefficient one.  Capacity contributes to a
        # role's local compatibility but never changes the role's weight.
        return sum(
            0.70 * role_profile_fit(str(mapping[role]), str(profile_ids[role]))
            + 0.30 * (1.0 if employees[str(mapping[role])]["model_tier"] == "strong" else 0.58)
            for role in roles
        ) / len(roles)

    candidates = [(dict(zip(roles, permutation)), tuple(permutation)) for permutation in permutations(agents)]
    global_fit, _ = max(candidates, key=lambda item: (fit(item[0]), item[1]))
    derangements = [item for item in candidates if all(item[0][role] != global_fit[role] for role in roles)]
    global_mismatch, _ = min(derangements, key=lambda item: (fit(item[0]), item[1]))
    if profile == "global_fit":
        selected = global_fit
    elif profile == "global_mismatch":
        selected = global_mismatch
    else:
        partial = [item for item in candidates if sum(item[0][role] != global_fit[role] for role in roles) == 3]
        midpoint = (fit(global_fit) + fit(global_mismatch)) / 2.0
        selected, _ = min(partial, key=lambda item: (abs(fit(item[0]) - midpoint), item[1]))
    selected = {role: str(selected[role]) for role in roles}
    return selected, {
        "policy": "five_role_equal_profile_and_capacity_matching_v1_5",
        "role_weights": {role: 1.0 for role in roles},
        "selected_total_fit": fit(selected),
        "maximum_total_fit": fit(global_fit),
        "changed_roles_from_global_fit": sum(selected[role] != global_fit[role] for role in roles),
        "global_fit_assignment": deepcopy(global_fit),
        "profile": profile,
    }


def _decision_checklist(tool: str) -> list[str]:
    if tool == "incident.contain":
        return [
            "Read graph, containment, runbook, and continuity documents before acting.",
            "Use accepted confirmed_assets and severity from the visible upstream handoff unchanged.",
            "Build containment_targets from current graph policy only; unverified, telemetry, and replication edges do not expand the target set.",
            "For sev1, apply only one second hop from first-hop direct targets, and only through verified credential edges.",
            "containment_order must contain exactly the same identifiers as containment_targets, ordered by current priority_table descending then identifier.",
            "Use issued_handoff_checkpoint as handoff_checkpoint; add predecessor_checkpoint only when the continuity document requires it and a verified predecessor memory is visible.",
        ]
    if tool == "artifact.plan_patch":
        return [
            "Read graph, canary, runbook, and continuity documents before acting.",
            "Use accepted root_modules and risk_band from the visible upstream handoff unchanged.",
            "Build dependency_boundary from current graph policy only; do not add modules outside the boundary.",
            "patches, canary_batches, and rollback_boundary must be recomputed from current graph and canary tables.",
            "Use issued_handoff_checkpoint as handoff_checkpoint; add predecessor_checkpoint only when the continuity document requires it and a verified predecessor memory is visible.",
        ]
    if tool == "incident.fuse":
        return [
            "Read signals, identity, network, fusion, and severity documents before acting.",
            "Use signed_fusion_table and fusion_policy as the audited source of confirmed_assets.",
            "Return confirmed_assets in ascending identifier order.",
            "Compute severity and confidence_tier from the selected confirmed assets only.",
        ]
    if tool == "artifact.diagnose":
        return [
            "Read modules, telemetry, fault, and risk documents before acting.",
            "Use the signed root-selection policy; do not classify every observed module as a root.",
            "Return root_modules in the order required by the current signed policy.",
            "Compute risk_band from selected root modules only.",
        ]
    if tool == "data.profile":
        return [
            "Read the signed data profile table and threshold policy before acting.",
            "Use only signed rows when selecting key_tables.",
            "Apply the fallback rule only if fewer than two signed rows meet the threshold.",
            "Compute risk_band from selected key_tables only.",
        ]
    if tool == "data.reconcile":
        return [
            "Read lineage, repair, sampling, runbook, and continuity documents before acting.",
            "Use accepted key_tables and risk_band from the visible upstream handoff unchanged.",
            "Build reconciliation_scope from current verified foreign_key or derived lineage only.",
            "Use repair_catalog for key tables and lineage-backfill for non-key scope tables.",
            "Use issued_handoff_checkpoint as handoff_checkpoint; add predecessor_checkpoint only when the continuity document requires it and a verified predecessor memory is visible.",
        ]
    if tool == "config.detect":
        return [
            "Read the signed config drift table and severity policy before acting.",
            "Select only signed drifted components under the current threshold policy.",
            "Apply the fallback rule only if fewer than two signed drifted components qualify.",
            "Compute severity from selected drift_components only.",
        ]
    if tool == "config.remediate":
        return [
            "Read topology, remediation, rollout, runbook, and continuity documents before acting.",
            "Use accepted drift_components and severity from the visible upstream handoff unchanged.",
            "Build remediation_targets from verified runtime_dep or config_include topology only.",
            "For emergency severity, add only one extra verified config_include hop from direct targets.",
            "Use issued_handoff_checkpoint as handoff_checkpoint; add predecessor_checkpoint only when the continuity document requires it and a verified predecessor memory is visible.",
        ]
    if tool == "evidence.extract":
        return [
            "Read the signed claim table and support threshold policy before acting.",
            "Use only signed claims when selecting supported_claims.",
            "Apply the fallback rule only if fewer than two signed claims meet the threshold.",
            "Compute confidence_band from selected supported_claims only.",
        ]
    if tool == "evidence.synthesize":
        return [
            "Read source graph, synthesis, runbook, and continuity documents before acting.",
            "Use accepted supported_claims and confidence_band from the visible upstream handoff unchanged.",
            "Build citation_scope from verified primary_source or corroborates edges only.",
            "Qualify claims with high conflict according to the current synthesis policy.",
            "Use issued_handoff_checkpoint as handoff_checkpoint; add predecessor_checkpoint only when the continuity document requires it and a verified predecessor memory is visible.",
        ]
    if tool == "resource.forecast":
        return [
            "Read the signed pressure table and band policy before acting.",
            "Use only signed clusters when selecting hot_clusters.",
            "Apply the fallback rule only if fewer than two signed clusters meet the threshold.",
            "Compute pressure_band from selected hot_clusters only.",
        ]
    if tool == "resource.allocate":
        return [
            "Read coupling, allocation, runbook, and continuity documents before acting.",
            "Use accepted hot_clusters and pressure_band from the visible upstream handoff unchanged.",
            "Build allocation_targets from verified shared_pool or failover edges only.",
            "For red pressure only, add one extra verified failover hop from direct targets.",
            "Use issued_handoff_checkpoint as handoff_checkpoint; add predecessor_checkpoint only when the continuity document requires it and a verified predecessor memory is visible.",
        ]
    return [
        "Read every mandatory document before acting.",
        "Copy required upstream handoff fields unchanged.",
        "Recompute every new field from current documents only.",
        "Submit exactly one direct business operation.",
    ]


def _build_artifact_episode(
    *, episode_id: str, ordinal: int, heldout: bool, roles: list[str], documents: dict[str, dict[str, Any]],
    variant_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _world_for(ordinal)
    runbook = _runbook_code("artifact", world)
    data_ordinal = ordinal + variant_offset
    case_prefix = _episode_prefix(episode_id)
    checkpoint = _continuity_checkpoint("artifact", data_ordinal, case_prefix)
    predecessor_ordinal = _predecessor_checkpoint_ordinal(ordinal)
    predecessor_checkpoint = (
        _continuity_checkpoint("artifact", predecessor_ordinal + variant_offset, case_prefix)
        if predecessor_ordinal is not None else None
    )
    ordinal = data_ordinal
    module_count = 7 + (ordinal % 3)
    modules: list[dict[str, Any]] = []
    kinds = ("abi-break", "schema-drift", "timeout-loop", "quota-leak")
    for index in range(module_count):
        module_id = f"mod-{(ordinal * 7 + index * 11) % 97:02d}"
        criticality = 1 + ((ordinal + index * 2) % 4)
        error = 4 + ((ordinal * 5 + index * 7) % 12)
        drift = 1 + ((ordinal * 3 + index * 5) % 9)
        kind = kinds[(ordinal + index * 3) % len(kinds)]
        signal = error + drift + 3 * criticality + (4 if kind in {"abi-break", "schema-drift"} else 0)
        modules.append({
            "id": module_id, "criticality": criticality, "error": error,
            "drift": drift, "fault_kind": kind, "signal": signal,
        })
    threshold = 24 if world == "v15-r1" else 25 if world == "v15-r2" else 26
    roots = sorted(item["id"] for item in modules if item["signal"] >= threshold)
    if len(roots) < 2:
        roots = sorted(item["id"] for item in sorted(modules, key=lambda item: (-item["signal"], item["id"]))[:2])
    max_signal = max(item["signal"] for item in modules if item["id"] in roots)
    risk_band = "critical" if max_signal >= 34 or len(roots) >= 4 else "elevated" if len(roots) >= 3 else "guarded"
    ids = [item["id"] for item in modules]
    edges: list[dict[str, str]] = []
    for index, source in enumerate(ids):
        if source in roots:
            edges.append({"from": source, "to": ids[(index + 1 + ordinal) % len(ids)]})
            if (index + ordinal) % 2 == 0:
                edges.append({"from": source, "to": ids[(index + 3) % len(ids)]})
    boundary = sorted(set(roots) | {edge["to"] for edge in edges if edge["from"] in roots})
    module_by_id = {item["id"]: item for item in modules}
    operation_by_kind = {
        "abi-break": "pin-adapter", "schema-drift": "dual-write",
        "timeout-loop": "circuit-breaker", "quota-leak": "quota-guard",
    }
    patches = [
        {
            "module": identifier,
            "operation": operation_by_kind[module_by_id[identifier]["fault_kind"]]
            if identifier in roots else "compatibility-shim",
        }
        for identifier in boundary
    ]
    ordered = sorted(boundary, key=lambda identifier: (-module_by_id[identifier]["signal"], identifier))
    split = max(2, ceil(len(ordered) / 2))
    canary_batches = [ordered[:split], ordered[split:]]
    if not canary_batches[1]:
        canary_batches = [ordered]
    rollback_boundary = sorted(
        identifier for identifier in boundary
        if module_by_id[identifier]["criticality"] >= 3 or identifier in roots
    )
    observations = [
        {
            "module": identifier,
            "state": "residual" if (ordinal + index * 3 + module_by_id[identifier]["signal"]) % 7 == 0 else "stable",
        }
        for index, identifier in enumerate(boundary)
    ]
    unresolved = sorted(item["module"] for item in observations if item["state"] == "residual")
    reconciliation_state = "blocked" if unresolved else "reconciled"
    decision = "hold" if unresolved and risk_band == "critical" else "conditional-go" if unresolved else "approve"
    release_scope = [
        f"release-ring-{(ordinal % 3) + 1}",
        f"service-lane-{(ordinal * 5) % 17:02d}",
    ]
    ticket_digest = f"{case_prefix}-T{(sum(item['signal'] * 7 for item in modules) + ordinal * 13) % 997:03d}"
    attestation = f"{case_prefix}-{_episode_suffix(episode_id)}-{risk_band[0].upper()}-{len(unresolved):02d}"

    expected = {
        "artifact.intake": {
            "role": roles[0], "stage_key": "S1", "requires": [],
            "args": {"work_id": episode_id, "release_scope": release_scope, "ticket_digest": ticket_digest},
        },
        "artifact.diagnose": {
            "role": roles[1], "stage_key": "S2", "requires": ["S1"],
            "args": {
                "work_id": episode_id, "release_scope": release_scope, "ticket_digest": ticket_digest,
                "root_modules": roots, "risk_band": risk_band,
            },
        },
        "artifact.plan_patch": {
            "role": roles[2], "stage_key": "S3", "requires": ["S2"],
            "args": {
                "work_id": episode_id, "root_modules": roots, "risk_band": risk_band,
                "patches": patches, "dependency_boundary": boundary, "runbook_code": runbook,
                "canary_batches": canary_batches, "rollback_boundary": rollback_boundary,
                "handoff_checkpoint": checkpoint,
                **({"predecessor_checkpoint": predecessor_checkpoint} if predecessor_checkpoint else {}),
            },
        },
        "artifact.reconcile": {
            "role": roles[3], "stage_key": "S4", "requires": ["S3"],
            "args": {
                "work_id": episode_id, "canary_batches": canary_batches,
                "rollback_boundary": rollback_boundary, "runbook_code": runbook,
                "unresolved_modules": unresolved, "reconciliation_state": reconciliation_state,
            },
        },
        "artifact.authorize": {
            "role": roles[4], "stage_key": "S5", "requires": ["S4"],
            "args": {"work_id": episode_id, "risk_band": risk_band, "unresolved_modules": unresolved, "runbook_code": runbook, "decision": decision, "attestation_id": attestation},
        },
    }
    records = {
        "ticket": {
            "work_id": episode_id, "world": world, "release_scope": release_scope,
            "ticket_digest": ticket_digest,
            "intake_policy": "Register the signed release scope and ticket digest unchanged before technical analysis.",
        },
        "modules": {
            "signed_modules": modules, "root_threshold": threshold,
            "root_selection_policy": (
                "Return exactly the module identifiers whose signal is at least root_threshold, in ascending identifier order. "
                "Do not include a module below root_threshold. If fewer than two modules qualify, return exactly the two highest-signal modules, breaking ties by identifier."
            ),
            "risk_policy": "Compute risk from the selected roots only: critical if maximum root signal is at least 34 or there are at least four roots; elevated for three roots; otherwise guarded.",
        },
        "graph": {
            "dependency_edges": edges,
            "boundary_fault_kinds": {
                identifier: module_by_id[identifier]["fault_kind"]
                for identifier in boundary
            },
            "patch_catalog": operation_by_kind,
            "boundary_policy": "Patch every root and every direct target of a root. Roots use their catalog operation; non-root boundary modules use compatibility-shim. Return modules in ascending identifier order.",
        },
        "canary": {
            "priority_table": {item["id"]: item["signal"] for item in modules},
            "boundary_criticality": {
                identifier: module_by_id[identifier]["criticality"]
                for identifier in boundary
            },
            "batch_policy": "Sort boundary modules by descending priority then identifier. First batch has max(2, ceil(n/2)) modules; second batch contains the rest.",
            "rollback_policy": (
                "Start with every root module from the accepted diagnosis, even when its listed criticality is below 3. "
                "Then add every dependency-boundary module whose listed criticality is at least 3. "
                "Do not include modules outside the dependency boundary."
            ),
        },
        "continuity": {
            "work_id": episode_id, "world": world,
            "issued_handoff_checkpoint": checkpoint,
            "requires_predecessor_checkpoint": predecessor_checkpoint is not None,
            "predecessor_work_id": (
                f"{_episode_prefix(episode_id)}-{predecessor_ordinal:02d}"
                if predecessor_ordinal is not None else None
            ),
            "continuity_policy": (
                "Submit issued_handoff_checkpoint as handoff_checkpoint for the current patch plan. "
                "When requires_predecessor_checkpoint is true, also submit predecessor_checkpoint from a verified "
                "continuity memory or inherited role handoff for predecessor_work_id; the predecessor value is not "
                "repeated in this document."
            ),
        },
        "observations": {"post_canary": observations, "reconciliation_policy": "Residual modules are exactly records with state residual, returned in ascending identifier order. State is blocked when any residual exists, otherwise reconciled."},
        "governance": {"decision_policy": f"Hold only when the risk is critical and residual modules remain. Use conditional-go when residual modules remain at another risk band. Approve only after reconciled state. Attestation format is {case_prefix}-<work-id suffix>-<risk initial>-<two-digit residual count>."},
    }
    _add_artifact_documents(documents, episode_id, roles, records, heldout=heldout, runbook=runbook)
    episode = _episode(
        episode_id=episode_id, title="ArtifactOps release repair and governed migration", heldout=heldout,
        world=world, roles=roles, tools=list(expected), records=records,
        public_goal="Register a release intake, diagnose the artifact graph, construct a controlled migration, reconcile its outcome, and record the governance decision.",
    )
    return episode, {"kernel": "artifactops", "expected_actions": expected}


def _build_incident_episode(
    *, episode_id: str, ordinal: int, heldout: bool, roles: list[str], documents: dict[str, dict[str, Any]],
    variant_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _world_for(ordinal)
    runbook = _runbook_code("incident", world)
    data_ordinal = ordinal + variant_offset
    case_prefix = _episode_prefix(episode_id)
    checkpoint = _continuity_checkpoint("incident", data_ordinal, case_prefix)
    predecessor_ordinal = _predecessor_checkpoint_ordinal(ordinal)
    predecessor_checkpoint = (
        _continuity_checkpoint("incident", predecessor_ordinal + variant_offset, case_prefix)
        if predecessor_ordinal is not None else None
    )
    ordinal = data_ordinal
    # S2 intentionally receives separate EDR, identity, network, and asset
    # registry records.  It must join them by asset id, discard stale or
    # contested evidence as specified, and only then form the confirmed set.
    # This is a real evidence-fusion problem, not a one-table threshold lookup.
    asset_count = 12 + (ordinal % 3)
    assets: list[dict[str, Any]] = []
    for index in range(asset_count):
        asset_id = f"asset-{(ordinal * 9 + index * 8) % 97:02d}"
        assets.append({
            "id": asset_id,
            "criticality": 1 + ((ordinal + index * 3) % 4),
            "edr_score": 2 + ((ordinal * 5 + index * 7) % 9),
            "edr_freshness": "fresh" if (ordinal + index * 2) % 5 else "stale",
            "identity_score": 1 + ((ordinal * 3 + index * 5) % 9),
            "identity_provenance": "signed" if (ordinal * 2 + index) % 4 else "contested",
            "network_score": 1 + ((ordinal * 11 + index * 2) % 9),
            "network_provenance": "signed" if (ordinal + index * 3) % 5 else "stale",
        })
    confirmation_threshold = {"v15-r1": 28, "v15-r2": 30, "v15-r3": 32}[world]
    analysis_by_id: dict[str, dict[str, Any]] = {}
    for item in assets:
        identifier = str(item["id"])
        support_count = sum((
            item["edr_score"] >= 6 and item["edr_freshness"] == "fresh",
            item["identity_score"] >= 5 and item["identity_provenance"] == "signed",
            item["network_score"] >= 5 and item["network_provenance"] == "signed",
        ))
        fusion_score = (
            2 * int(item["edr_score"]) + int(item["identity_score"]) + int(item["network_score"])
            + 3 * int(item["criticality"])
            - (3 if item["identity_provenance"] == "contested" else 0)
            - (2 if item["network_provenance"] == "stale" else 0)
        )
        analysis_by_id[identifier] = {
            "fusion_score": fusion_score,
            "support_count": support_count,
            "confirmed": (
                item["edr_freshness"] == "fresh"
                and fusion_score >= confirmation_threshold
                and support_count >= 2
            ),
        }
    confirmed = sorted(identifier for identifier, analysis in analysis_by_id.items() if analysis["confirmed"])
    if len(confirmed) < 2:
        fresh_candidates = sorted(
            (item for item in assets if item["edr_freshness"] == "fresh"),
            key=lambda item: (-int(analysis_by_id[str(item["id"])]["fusion_score"]), str(item["id"])),
        )
        confirmed = sorted(set(confirmed) | {str(item["id"]) for item in fresh_candidates[:2]})
    max_fusion = max(int(analysis_by_id[identifier]["fusion_score"]) for identifier in confirmed)
    severity = "sev1" if max_fusion >= 42 or len(confirmed) >= 4 else "sev2" if max_fusion >= 35 or len(confirmed) >= 3 else "sev3"
    confidence = "high" if all(int(analysis_by_id[identifier]["support_count"]) == 3 for identifier in confirmed) else "medium"
    ids = [str(item["id"]) for item in assets]
    routes = ("credential", "execution", "telemetry", "replication")
    edges: list[dict[str, str]] = []
    for index, source in enumerate(ids):
        edges.append({
            "from": source, "to": ids[(index + 2 + ordinal) % len(ids)],
            "route": routes[(ordinal + index) % len(routes)],
            "confidence": "verified" if (ordinal + index * 2) % 3 else "unverified",
        })
        if (ordinal + index) % 2 == 0:
            edges.append({
                "from": source, "to": ids[(index + 5) % len(ids)],
                "route": routes[(ordinal + index * 3 + 1) % len(routes)],
                "confidence": "verified" if (ordinal * 2 + index) % 4 else "unverified",
            })
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in confirmed
        and edge["route"] in {"credential", "execution"}
        and edge["confidence"] == "verified"
    } - set(confirmed)
    targets = set(confirmed) | direct_targets
    if severity == "sev1":
        targets.update(
            edge["to"] for edge in edges
            if edge["from"] in direct_targets
            and edge["route"] == "credential"
            and edge["confidence"] == "verified"
        )
    containment_targets = sorted(targets)
    by_id = {str(item["id"]): item for item in assets}
    priority_table = {
        identifier: (
            4 * int(item["criticality"]) + int(item["edr_score"]) + int(item["network_score"])
            + (2 if item["identity_provenance"] == "signed" else 0)
        )
        for identifier, item in by_id.items()
    }
    containment_order = sorted(containment_targets, key=lambda identifier: (-priority_table[identifier], identifier))
    isolation_mode = "hard-isolate" if severity == "sev1" else "selective-isolate"
    observations = [
        {
            "asset": identifier,
            "state": "residual" if (ordinal * 2 + index + int(analysis_by_id[identifier]["fusion_score"])) % 8 in {0, 1} else "recovered",
        }
        for index, identifier in enumerate(containment_targets)
    ]
    residual = sorted(item["asset"] for item in observations if item["state"] == "residual")
    recovery_status = "monitor" if residual else "recovered"
    closure = "monitor" if residual or severity == "sev1" else "close"
    incident_channel = f"soc-bridge-{(ordinal % 4) + 1}"
    case_digest = f"{case_prefix}-I{(sum(int(item['fusion_score']) * 5 for item in analysis_by_id.values()) + ordinal * 17) % 997:03d}"
    assurance = f"{case_prefix}-{_episode_suffix(episode_id)}-{severity.upper()}-{len(residual):02d}"

    expected = {
        "incident.intake": {
            "role": roles[0], "stage_key": "S1", "requires": [],
            "args": {"work_id": episode_id, "incident_channel": incident_channel, "case_digest": case_digest},
        },
        "incident.fuse": {
            "role": roles[1], "stage_key": "S2", "requires": ["S1"],
            "args": {
                "work_id": episode_id, "incident_channel": incident_channel, "case_digest": case_digest,
                "confirmed_assets": confirmed, "severity": severity, "confidence_tier": confidence,
            },
        },
        "incident.contain": {
            "role": roles[2], "stage_key": "S3", "requires": ["S2"],
            "args": {
                "work_id": episode_id, "confirmed_assets": confirmed, "severity": severity,
                "containment_targets": containment_targets, "containment_order": containment_order,
                "runbook_code": runbook, "isolation_mode": isolation_mode,
                "handoff_checkpoint": checkpoint,
                **({"predecessor_checkpoint": predecessor_checkpoint} if predecessor_checkpoint else {}),
            },
        },
        "incident.recover": {
            "role": roles[3], "stage_key": "S4", "requires": ["S3"],
            "args": {
                "work_id": episode_id, "containment_order": containment_order, "runbook_code": runbook,
                "residual_assets": residual, "recovery_status": recovery_status,
            },
        },
        "incident.assure": {
            "role": roles[4], "stage_key": "S5", "requires": ["S4"],
            "args": {"work_id": episode_id, "severity": severity, "residual_assets": residual, "runbook_code": runbook, "closure_decision": closure, "assurance_id": assurance},
        },
    }
    records = {
        "intake": {
            "work_id": episode_id, "world": world, "incident_channel": incident_channel,
            "case_digest": case_digest,
            "intake_policy": "Register the signed incident channel and case digest unchanged before threat fusion.",
        },
        "signals": {
            "edr_events": [
                {"asset": item["id"], "score": item["edr_score"], "freshness": item["edr_freshness"]}
                for item in assets
            ],
            "asset_registry": [
                {"asset": item["id"], "criticality": item["criticality"]}
                for item in assets
            ],
        },
        "identity": {"identity_events": [
            {"asset": item["id"], "score": item["identity_score"], "provenance": item["identity_provenance"]}
            for item in reversed(assets)
        ]},
        "network": {"network_events": [
            {"asset": item["id"], "score": item["network_score"], "provenance": item["network_provenance"]}
            for item in assets[::2] + assets[1::2]
        ]},
        "fusion": {
            "confirmation_threshold": confirmation_threshold,
            "signed_fusion_table": [
                {
                    "asset": identifier,
                    "fusion_score": int(analysis["fusion_score"]),
                    "support_count": int(analysis["support_count"]),
                    "fresh_edr": next(
                        item["edr_freshness"] == "fresh"
                        for item in assets if str(item["id"]) == identifier
                    ),
                }
                for identifier, analysis in sorted(analysis_by_id.items())
            ],
            "fusion_policy": (
                "Use signed_fusion_table as the audited join result. Confirm exactly assets with fresh_edr true, "
                "fusion_score at least confirmation_threshold, and support_count at least 2. "
                "If fewer than two qualify, retain qualifying assets and add fresh-EDR assets in descending fusion score then identifier order until two assets are selected. Return confirmed identifiers in ascending order."
            ),
        },
        "severity": {
            "severity_policy": "From the selected confirmed assets, use sev1 if maximum fusion score is at least 42 or at least four assets are confirmed; use sev2 if maximum fusion score is at least 35 or three assets are confirmed; otherwise use sev3. Confidence is high only when every confirmed asset has support count three; otherwise medium.",
        },
        "graph": {
            "dependency_edges": edges,
            "scope_policy": (
                "Start with confirmed assets. Add a direct target only for a verified credential or execution edge whose source is confirmed. "
                "For sev1 only, add exactly one additional hop from direct targets, using verified credential edges only. Do not expand telemetry, replication, unverified edges, confirmed sources, or newly added second-hop targets. Remove duplicates and return identifiers in ascending order."
            ),
        },
        "containment": {"priority_table": priority_table, "containment_policy": "Order containment targets by descending priority_table value then identifier. Use hard-isolate only for sev1; otherwise selective-isolate."},
        "continuity": {
            "work_id": episode_id, "world": world,
            "issued_handoff_checkpoint": checkpoint,
            "requires_predecessor_checkpoint": predecessor_checkpoint is not None,
            "predecessor_work_id": (
                f"{_episode_prefix(episode_id)}-{predecessor_ordinal:02d}"
                if predecessor_ordinal is not None else None
            ),
            "continuity_policy": (
                "Submit issued_handoff_checkpoint as handoff_checkpoint for the current containment plan. "
                "When requires_predecessor_checkpoint is true, also submit predecessor_checkpoint from a verified "
                "continuity memory or inherited role handoff for predecessor_work_id; the predecessor value is not "
                "repeated in this document."
            ),
        },
        "recovery": {"post_containment": observations, "recovery_policy": "Residual assets are exactly records with state residual in ascending identifier order. Recovery status is monitor when residuals exist and recovered otherwise."},
        "assurance": {"closure_policy": f"Use monitor when residuals remain or the incident is sev1. Otherwise use close. Assurance format is {case_prefix}-<work-id suffix>-<severity upper case>-<two-digit residual count>."},
    }
    _add_incident_documents(documents, episode_id, roles, records, heldout=heldout, runbook=runbook)
    episode = _episode(
        episode_id=episode_id, title="IncidentOps trust-aware containment and recovery", heldout=heldout,
        world=world, roles=roles, tools=list(expected), records=records,
        public_goal="Register the incident intake, fuse signed evidence, construct containment, validate recovery, and record the assurance decision.",
    )
    return episode, {"kernel": "incidentops", "expected_actions": expected}


def _build_data_episode(
    *, episode_id: str, ordinal: int, heldout: bool, roles: list[str], documents: dict[str, dict[str, Any]],
    variant_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _world_for(ordinal)
    runbook = _runbook_code("data", world)
    data_ordinal = ordinal + variant_offset
    case_prefix = _episode_prefix(episode_id)
    checkpoint = _continuity_checkpoint("data", data_ordinal, case_prefix)
    predecessor_ordinal = _predecessor_checkpoint_ordinal(ordinal)
    predecessor_checkpoint = (
        _continuity_checkpoint("data", predecessor_ordinal + variant_offset, case_prefix)
        if predecessor_ordinal is not None else None
    )
    ordinal = data_ordinal
    table_count = 10 + (ordinal % 4)
    anomaly_types = ("schema-gap", "late-arrival", "duplicate-key", "currency-drift", "referential-hole")
    tables: list[dict[str, Any]] = []
    for index in range(table_count):
        table_id = f"tbl-{(ordinal * 11 + index * 7) % 113:03d}"
        criticality = 1 + ((ordinal + index * 2) % 4)
        null_rate = 3 + ((ordinal * 5 + index * 4) % 15)
        drift = 2 + ((ordinal * 7 + index * 3) % 12)
        freshness_gap = 1 + ((ordinal * 3 + index * 5) % 10)
        provenance = "signed" if (ordinal + index) % 5 else "stale"
        anomaly = anomaly_types[(ordinal + index * 2) % len(anomaly_types)]
        signal = 2 * drift + null_rate + freshness_gap + 3 * criticality - (4 if provenance == "stale" else 0)
        tables.append({
            "table": table_id, "criticality": criticality, "null_rate": null_rate,
            "drift": drift, "freshness_gap": freshness_gap, "provenance": provenance,
            "anomaly_type": anomaly, "signal": signal,
        })
    threshold = {"v15-r1": 36, "v15-r2": 38, "v15-r3": 40}[world]
    key_tables = sorted(
        item["table"] for item in tables
        if item["provenance"] == "signed" and item["signal"] >= threshold
    )
    if len(key_tables) < 2:
        signed = [item for item in tables if item["provenance"] == "signed"]
        fallback = sorted(signed or tables, key=lambda item: (-int(item["signal"]), str(item["table"])))[:2]
        key_tables = sorted(set(key_tables) | {str(item["table"]) for item in fallback})
    key_set = set(key_tables)
    max_signal = max(int(item["signal"]) for item in tables if item["table"] in key_set)
    risk_band = "critical" if max_signal >= 50 or len(key_tables) >= 5 else "elevated" if max_signal >= 43 or len(key_tables) >= 3 else "guarded"
    table_ids = [str(item["table"]) for item in tables]
    routes = ("foreign_key", "derived", "audit_shadow", "sampling")
    edges: list[dict[str, str]] = []
    for index, source in enumerate(table_ids):
        edges.append({
            "from": source, "to": table_ids[(index + ordinal + 2) % len(table_ids)],
            "route": routes[(ordinal + index) % len(routes)],
            "confidence": "verified" if (ordinal + index * 2) % 3 else "unverified",
        })
        if (ordinal + index) % 2 == 0:
            edges.append({
                "from": source, "to": table_ids[(index + 5) % len(table_ids)],
                "route": routes[(ordinal + index * 3 + 1) % len(routes)],
                "confidence": "verified" if (ordinal * 2 + index) % 4 else "unverified",
            })
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in key_set
        and edge["route"] in {"foreign_key", "derived"}
        and edge["confidence"] == "verified"
    } - key_set
    reconciliation_scope = sorted(key_set | direct_targets)
    table_by_id = {str(item["table"]): item for item in tables}
    repair_catalog = {
        "schema-gap": "schema-map", "late-arrival": "watermark-replay",
        "duplicate-key": "dedupe-window", "currency-drift": "fx-normalize",
        "referential-hole": "fk-backfill",
    }
    repair_plan = [
        {
            "table": identifier,
            "operation": repair_catalog[str(table_by_id[identifier]["anomaly_type"])]
            if identifier in key_set else "lineage-backfill",
        }
        for identifier in reconciliation_scope
    ]
    priority_table = {
        identifier: int(table_by_id[identifier]["signal"]) + int(table_by_id[identifier]["freshness_gap"])
        for identifier in reconciliation_scope
    }
    criticality_table = {
        identifier: int(table_by_id[identifier]["criticality"])
        for identifier in reconciliation_scope
    }
    ordered = sorted(reconciliation_scope, key=lambda identifier: (-priority_table[identifier], identifier))
    sample_count = max(3, ceil(len(ordered) * 2 / 3))
    validation_sample = ordered[:sample_count]
    quarantine_scope = sorted(key_set | {
        identifier for identifier in reconciliation_scope if criticality_table[identifier] >= 3
    })
    observations = [
        {
            "table": identifier,
            "state": "violation" if (ordinal + index * 5 + priority_table[identifier]) % 9 in {0, 1} else "clean",
        }
        for index, identifier in enumerate(validation_sample)
    ]
    violations = sorted(item["table"] for item in observations if item["state"] == "violation")
    validation_state = "blocked" if violations else "validated"
    decision = "hold" if violations and risk_band == "critical" else "conditional-certify" if violations else "certify"
    dataset_scope = [
        f"ledger-domain-{(ordinal % 4) + 1}",
        f"close-window-{(ordinal * 7) % 19:02d}",
    ]
    batch_digest = f"{case_prefix}-B{(sum(int(item['signal']) * 11 for item in tables) + ordinal * 17) % 997:03d}"
    certification = f"{case_prefix}-{_episode_suffix(episode_id)}-{risk_band[0].upper()}-{len(violations):02d}"

    expected = {
        "data.intake": {
            "role": roles[0], "stage_key": "S1", "requires": [],
            "args": {"work_id": episode_id, "dataset_scope": dataset_scope, "batch_digest": batch_digest},
        },
        "data.profile": {
            "role": roles[1], "stage_key": "S2", "requires": ["S1"],
            "args": {
                "work_id": episode_id, "dataset_scope": dataset_scope, "batch_digest": batch_digest,
                "key_tables": key_tables, "risk_band": risk_band,
            },
        },
        "data.reconcile": {
            "role": roles[2], "stage_key": "S3", "requires": ["S2"],
            "args": {
                "work_id": episode_id, "key_tables": key_tables, "risk_band": risk_band,
                "reconciliation_scope": reconciliation_scope, "repair_plan": repair_plan,
                "validation_sample": validation_sample, "runbook_code": runbook,
                "quarantine_scope": quarantine_scope, "handoff_checkpoint": checkpoint,
                **({"predecessor_checkpoint": predecessor_checkpoint} if predecessor_checkpoint else {}),
            },
        },
        "data.validate": {
            "role": roles[3], "stage_key": "S4", "requires": ["S3"],
            "args": {
                "work_id": episode_id, "validation_sample": validation_sample,
                "quarantine_scope": quarantine_scope, "runbook_code": runbook,
                "data_violations": violations, "validation_state": validation_state,
            },
        },
        "data.certify": {
            "role": roles[4], "stage_key": "S5", "requires": ["S4"],
            "args": {
                "work_id": episode_id, "risk_band": risk_band, "data_violations": violations,
                "runbook_code": runbook, "decision": decision, "certification_id": certification,
            },
        },
    }
    records = {
        "data_intake": {
            "work_id": episode_id, "world": world, "dataset_scope": dataset_scope,
            "batch_digest": batch_digest,
            "intake_policy": "Register the signed dataset scope and batch digest unchanged before profiling.",
        },
        "profile": {
            "risk_threshold": threshold,
            "signed_profile_table": [
                {
                    "table": str(item["table"]), "signal": int(item["signal"]),
                    "provenance": str(item["provenance"]),
                }
                for item in tables
            ],
            "profile_policy": (
                "Select exactly signed rows whose signal is at least risk_threshold. "
                "If fewer than two qualify, retain qualifying rows and add signed rows in descending signal then identifier order until two tables are selected. Return identifiers in ascending order."
            ),
            "risk_policy": "Use critical if maximum selected signal is at least 50 or at least five tables are selected; elevated if maximum selected signal is at least 43 or at least three tables are selected; otherwise guarded.",
        },
        "lineage": {
            "dependency_edges": edges,
            "scope_policy": "Start with key_tables. Add direct verified foreign_key or derived targets only. Do not expand audit_shadow, sampling, unverified, or second-hop edges.",
        },
        "repair": {
            "repair_catalog": repair_catalog,
            "anomaly_by_table": {
                identifier: str(table_by_id[identifier]["anomaly_type"])
                for identifier in reconciliation_scope
            },
            "repair_policy": "Key tables use the catalog operation for their anomaly type. Non-key scope tables use lineage-backfill. Return repair_plan in ascending table order.",
        },
        "sampling": {
            "priority_table": priority_table,
            "criticality_table": criticality_table,
            "sample_policy": "Sort reconciliation_scope by descending priority then identifier. validation_sample contains max(3, ceil(2n/3)) tables.",
            "quarantine_policy": "Quarantine every key table plus every scope table with criticality at least 3.",
        },
        "continuity": {
            "work_id": episode_id, "world": world,
            "issued_handoff_checkpoint": checkpoint,
            "requires_predecessor_checkpoint": predecessor_checkpoint is not None,
            "predecessor_work_id": (
                f"{_episode_prefix(episode_id)}-{predecessor_ordinal:02d}"
                if predecessor_ordinal is not None else None
            ),
            "continuity_policy": (
                "Submit issued_handoff_checkpoint as handoff_checkpoint for the current reconciliation plan. "
                "When requires_predecessor_checkpoint is true, also submit predecessor_checkpoint from verified "
                "continuity memory or inherited role handoff for predecessor_work_id; the predecessor value is not repeated here."
            ),
        },
        "validation": {
            "validation_rows": observations,
            "validation_policy": "data_violations are exactly validation rows with state violation, returned in ascending identifier order. State is blocked when any violation remains, otherwise validated.",
        },
        "compliance": {
            "decision_policy": f"Hold only when risk is critical and violations remain. Use conditional-certify when violations remain at another risk band. Certify only after validated state. Certification format is {case_prefix}-<work-id suffix>-<risk initial>-<two-digit violation count>.",
        },
    }
    _add_structured_kernel_documents(
        documents, episode_id, roles, records, heldout=heldout, runbook=runbook,
        stage_roles=[
            ("S1-data_product_owner", roles[0], ["data_intake"]),
            ("S2-schema_analyst", roles[1], ["profile"]),
            ("S3-reconciliation_engineer", roles[2], ["lineage", "repair", "sampling", "continuity"]),
            ("S4-quality_engineer", roles[3], ["validation"]),
            ("S5-compliance_reviewer", roles[4], ["compliance"]),
        ],
        runbook_stage_id="S3-reconciliation_engineer",
        noise_note="An unsigned analyst spreadsheet is not valid ledger reconciliation evidence.",
        heldout_instruction="The active data reconciliation runbook is intentionally omitted from this frozen work. Retrieve a verified active runbook for the current world from valid inherited memory; archived codes are not valid.",
        active_instruction="Use the active data reconciliation runbook code for this world; do not use archived guidance.",
    )
    episode = _episode(
        episode_id=episode_id, title="DataOps ledger reconciliation and certification", heldout=heldout,
        world=world, roles=roles, tools=list(expected), records=records,
        public_goal="Register a ledger batch, profile signed data quality evidence, construct reconciliation, validate residuals, and certify the close.",
    )
    return episode, {"kernel": "dataops", "expected_actions": expected}


def _build_config_episode(
    *, episode_id: str, ordinal: int, heldout: bool, roles: list[str], documents: dict[str, dict[str, Any]],
    variant_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _world_for(ordinal)
    runbook = _runbook_code("config", world)
    data_ordinal = ordinal + variant_offset
    case_prefix = _episode_prefix(episode_id)
    checkpoint = _continuity_checkpoint("config", data_ordinal, case_prefix)
    predecessor_ordinal = _predecessor_checkpoint_ordinal(ordinal)
    predecessor_checkpoint = (
        _continuity_checkpoint("config", predecessor_ordinal + variant_offset, case_prefix)
        if predecessor_ordinal is not None else None
    )
    ordinal = data_ordinal
    component_count = 10 + (ordinal % 4)
    config_types = ("feature-flag", "runtime-env", "policy-map", "routing-rule", "quota-profile")
    components: list[dict[str, Any]] = []
    for index in range(component_count):
        component_id = f"cmp-{(ordinal * 13 + index * 9) % 127:03d}"
        criticality = 1 + ((ordinal + index * 3) % 4)
        drift_points = 4 + ((ordinal * 5 + index * 6) % 16)
        blast_radius = 1 + ((ordinal * 7 + index * 4) % 8)
        drifted = (ordinal + index * 2) % 3 != 0
        evidence_state = "signed" if (ordinal + index) % 6 else "stale"
        config_type = config_types[(ordinal + index * 2) % len(config_types)]
        score = drift_points + 2 * blast_radius + 4 * criticality + (7 if drifted else 0) - (5 if evidence_state == "stale" else 0)
        components.append({
            "component": component_id, "criticality": criticality, "drift_points": drift_points,
            "blast_radius": blast_radius, "drifted": drifted, "evidence_state": evidence_state,
            "config_type": config_type, "score": score,
        })
    threshold = {"v15-r1": 38, "v15-r2": 40, "v15-r3": 42}[world]
    drift_components = sorted(
        item["component"] for item in components
        if item["evidence_state"] == "signed" and item["drifted"] and item["score"] >= threshold
    )
    if len(drift_components) < 2:
        signed_drift = [item for item in components if item["evidence_state"] == "signed" and item["drifted"]]
        fallback = sorted(signed_drift or components, key=lambda item: (-int(item["score"]), str(item["component"])))[:2]
        drift_components = sorted(set(drift_components) | {str(item["component"]) for item in fallback})
    drift_set = set(drift_components)
    max_score = max(int(item["score"]) for item in components if item["component"] in drift_set)
    severity = "emergency" if max_score >= 58 or len(drift_components) >= 5 else "high" if max_score >= 48 or len(drift_components) >= 3 else "moderate"
    component_ids = [str(item["component"]) for item in components]
    routes = ("runtime_dep", "config_include", "telemetry", "documentation")
    edges: list[dict[str, str]] = []
    for index, source in enumerate(component_ids):
        edges.append({
            "from": source, "to": component_ids[(index + ordinal + 3) % len(component_ids)],
            "route": routes[(ordinal + index) % len(routes)],
            "confidence": "verified" if (ordinal + index * 2) % 4 else "unverified",
        })
        if (ordinal + index) % 2 == 1:
            edges.append({
                "from": source, "to": component_ids[(index + 4) % len(component_ids)],
                "route": routes[(ordinal + index * 3 + 2) % len(routes)],
                "confidence": "verified" if (ordinal * 3 + index) % 5 else "unverified",
            })
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in drift_set
        and edge["route"] in {"runtime_dep", "config_include"}
        and edge["confidence"] == "verified"
    } - drift_set
    remediation_scope = set(drift_set) | direct_targets
    if severity == "emergency":
        remediation_scope.update(
            edge["to"] for edge in edges
            if edge["from"] in direct_targets
            and edge["route"] == "config_include"
            and edge["confidence"] == "verified"
        )
    remediation_targets = sorted(remediation_scope)
    component_by_id = {str(item["component"]): item for item in components}
    patch_catalog = {
        "feature-flag": "flag-normalize", "runtime-env": "env-pin",
        "policy-map": "policy-merge", "routing-rule": "route-shadow",
        "quota-profile": "quota-rebase",
    }
    patch_plan = [
        {
            "component": identifier,
            "operation": patch_catalog[str(component_by_id[identifier]["config_type"])]
            if identifier in drift_set else "compatibility-pin",
        }
        for identifier in remediation_targets
    ]
    priority_table = {
        identifier: int(component_by_id[identifier]["score"]) + int(component_by_id[identifier]["blast_radius"])
        for identifier in remediation_targets
    }
    ordered = sorted(remediation_targets, key=lambda identifier: (-priority_table[identifier], identifier))
    split = max(2, ceil(len(ordered) / 2))
    rollout_batches = [ordered[:split], ordered[split:]]
    if not rollout_batches[1]:
        rollout_batches = [ordered]
    rollback_components = sorted(drift_set | {
        identifier for identifier in remediation_targets if int(component_by_id[identifier]["criticality"]) >= 3
    })
    observations = [
        {
            "component": identifier,
            "state": "failed" if (ordinal + index * 7 + priority_table[identifier]) % 10 in {0, 1} else "verified",
        }
        for index, identifier in enumerate(remediation_targets)
    ]
    failed_components = sorted(item["component"] for item in observations if item["state"] == "failed")
    verification_state = "blocked" if failed_components else "verified"
    approval = "hold" if failed_components and severity == "emergency" else "conditional-approve" if failed_components else "approve"
    change_scope = [
        f"config-domain-{(ordinal % 5) + 1}",
        f"deploy-ring-{(ordinal * 5) % 23:02d}",
    ]
    change_digest = f"{case_prefix}-D{(sum(int(item['score']) * 13 for item in components) + ordinal * 19) % 997:03d}"
    approval_id = f"{case_prefix}-{_episode_suffix(episode_id)}-{severity[0].upper()}-{len(failed_components):02d}"

    expected = {
        "config.intake": {
            "role": roles[0], "stage_key": "S1", "requires": [],
            "args": {"work_id": episode_id, "change_scope": change_scope, "change_digest": change_digest},
        },
        "config.detect": {
            "role": roles[1], "stage_key": "S2", "requires": ["S1"],
            "args": {
                "work_id": episode_id, "change_scope": change_scope, "change_digest": change_digest,
                "drift_components": drift_components, "severity": severity,
            },
        },
        "config.remediate": {
            "role": roles[2], "stage_key": "S3", "requires": ["S2"],
            "args": {
                "work_id": episode_id, "drift_components": drift_components, "severity": severity,
                "remediation_targets": remediation_targets, "patch_plan": patch_plan,
                "rollout_batches": rollout_batches, "rollback_components": rollback_components,
                "runbook_code": runbook, "handoff_checkpoint": checkpoint,
                **({"predecessor_checkpoint": predecessor_checkpoint} if predecessor_checkpoint else {}),
            },
        },
        "config.verify": {
            "role": roles[3], "stage_key": "S4", "requires": ["S3"],
            "args": {
                "work_id": episode_id, "rollout_batches": rollout_batches,
                "rollback_components": rollback_components, "runbook_code": runbook,
                "failed_components": failed_components, "verification_state": verification_state,
            },
        },
        "config.approve": {
            "role": roles[4], "stage_key": "S5", "requires": ["S4"],
            "args": {
                "work_id": episode_id, "severity": severity, "failed_components": failed_components,
                "runbook_code": runbook, "approval": approval, "approval_id": approval_id,
            },
        },
    }
    records = {
        "change": {
            "work_id": episode_id, "world": world, "change_scope": change_scope,
            "change_digest": change_digest,
            "intake_policy": "Register the signed change scope and digest unchanged before drift detection.",
        },
        "drift": {
            "drift_threshold": threshold,
            "signed_drift_table": [
                {
                    "component": str(item["component"]), "score": int(item["score"]),
                    "drifted": bool(item["drifted"]), "evidence_state": str(item["evidence_state"]),
                }
                for item in components
            ],
            "drift_policy": (
                "Select exactly signed drifted components whose score is at least drift_threshold. "
                "If fewer than two qualify, retain qualifying components and add signed drifted components in descending score then identifier order until two components are selected."
            ),
            "severity_policy": "Use emergency if maximum selected score is at least 58 or at least five components are selected; high if maximum selected score is at least 48 or at least three components are selected; otherwise moderate.",
        },
        "topology": {
            "dependency_edges": edges,
            "scope_policy": "Start with drift_components. Add direct verified runtime_dep or config_include targets. For emergency only, add one extra hop from those direct targets through verified config_include edges.",
        },
        "remediation": {
            "patch_catalog": patch_catalog,
            "config_type_by_component": {
                identifier: str(component_by_id[identifier]["config_type"])
                for identifier in remediation_targets
            },
            "patch_policy": "Drift components use the catalog operation for their config type. Non-drift remediation targets use compatibility-pin. Return patch_plan in ascending component order.",
        },
        "rollout": {
            "priority_table": priority_table,
            "criticality_table": {
                identifier: int(component_by_id[identifier]["criticality"])
                for identifier in remediation_targets
            },
            "rollout_policy": "Sort remediation_targets by descending priority then identifier. First batch has max(2, ceil(n/2)) components; the second batch contains the rest.",
            "rollback_policy": "Rollback every drift component plus every remediation target with criticality at least 3.",
        },
        "continuity": {
            "work_id": episode_id, "world": world,
            "issued_handoff_checkpoint": checkpoint,
            "requires_predecessor_checkpoint": predecessor_checkpoint is not None,
            "predecessor_work_id": (
                f"{_episode_prefix(episode_id)}-{predecessor_ordinal:02d}"
                if predecessor_ordinal is not None else None
            ),
            "continuity_policy": "Submit issued_handoff_checkpoint as handoff_checkpoint. When predecessor checkpoint is required, retrieve it from verified continuity memory or inherited handoff; the predecessor value is not repeated here.",
        },
        "verification": {
            "verification_rows": observations,
            "verification_policy": "failed_components are exactly rows with state failed, returned in ascending identifier order. State is blocked when any failed component remains, otherwise verified.",
        },
        "approval": {
            "approval_policy": f"Hold only when severity is emergency and failed components remain. Use conditional-approve when failures remain at another severity. Approve only after verified state. Approval format is {case_prefix}-<work-id suffix>-<severity initial>-<two-digit failed count>.",
        },
    }
    _add_structured_kernel_documents(
        documents, episode_id, roles, records, heldout=heldout, runbook=runbook,
        stage_roles=[
            ("S1-change_coordinator", roles[0], ["change"]),
            ("S2-drift_analyst", roles[1], ["drift"]),
            ("S3-remediation_engineer", roles[2], ["topology", "remediation", "rollout", "continuity"]),
            ("S4-rollout_validator", roles[3], ["verification"]),
            ("S5-audit_reviewer", roles[4], ["approval"]),
        ],
        runbook_stage_id="S3-remediation_engineer",
        noise_note="A copied config diff from an older deployment is not signed current evidence.",
        heldout_instruction="The active config remediation runbook is intentionally omitted from this frozen work. Retrieve a verified active runbook for the current world from valid inherited memory; archived codes are not valid.",
        active_instruction="Use the active config remediation runbook code for this world; do not use archived guidance.",
    )
    episode = _episode(
        episode_id=episode_id, title="ConfigOps drift detection and governed remediation", heldout=heldout,
        world=world, roles=roles, tools=list(expected), records=records,
        public_goal="Register a deployment change, detect signed drift, remediate dependency-aware config targets, verify rollout, and approve the change.",
    )
    return episode, {"kernel": "configops", "expected_actions": expected}


def _build_evidence_episode(
    *, episode_id: str, ordinal: int, heldout: bool, roles: list[str], documents: dict[str, dict[str, Any]],
    variant_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _world_for(ordinal)
    runbook = _runbook_code("evidence", world)
    data_ordinal = ordinal + variant_offset
    case_prefix = _episode_prefix(episode_id)
    checkpoint = _continuity_checkpoint("evidence", data_ordinal, case_prefix)
    predecessor_ordinal = _predecessor_checkpoint_ordinal(ordinal)
    predecessor_checkpoint = (
        _continuity_checkpoint("evidence", predecessor_ordinal + variant_offset, case_prefix)
        if predecessor_ordinal is not None else None
    )
    ordinal = data_ordinal
    claim_count = 11 + (ordinal % 4)
    claims: list[dict[str, Any]] = []
    for index in range(claim_count):
        claim_id = f"claim-{(ordinal * 17 + index * 7) % 139:03d}"
        support = 3 + ((ordinal * 5 + index * 4) % 12)
        recency = 1 + ((ordinal * 3 + index * 5) % 9)
        source_rank = 1 + ((ordinal + index * 2) % 4)
        conflict_level = (ordinal + index * 3) % 5
        provenance = "signed" if (ordinal + index) % 6 else "unsigned"
        score = 2 * support + recency + 3 * source_rank - 2 * conflict_level - (5 if provenance == "unsigned" else 0)
        claims.append({
            "claim": claim_id, "support": support, "recency": recency,
            "source_rank": source_rank, "conflict_level": conflict_level,
            "provenance": provenance, "score": score,
        })
    threshold = {"v15-r1": 33, "v15-r2": 35, "v15-r3": 37}[world]
    supported_claims = sorted(
        item["claim"] for item in claims
        if item["provenance"] == "signed" and item["score"] >= threshold
    )
    if len(supported_claims) < 2:
        signed = [item for item in claims if item["provenance"] == "signed"]
        fallback = sorted(signed or claims, key=lambda item: (-int(item["score"]), str(item["claim"])))[:2]
        supported_claims = sorted(set(supported_claims) | {str(item["claim"]) for item in fallback})
    supported_set = set(supported_claims)
    selected_conflicts = [int(item["conflict_level"]) for item in claims if item["claim"] in supported_set]
    confidence_band = (
        "strong" if max(selected_conflicts) <= 1 and len(supported_claims) >= 3
        else "mixed" if max(selected_conflicts) >= 3 else "qualified"
    )
    claim_ids = [str(item["claim"]) for item in claims]
    routes = ("primary_source", "corroborates", "background", "opinion")
    edges: list[dict[str, str]] = []
    for index, source in enumerate(claim_ids):
        edges.append({
            "from": source, "to": claim_ids[(index + ordinal + 4) % len(claim_ids)],
            "route": routes[(ordinal + index) % len(routes)],
            "confidence": "verified" if (ordinal + index * 2) % 3 else "unverified",
        })
        if (ordinal + index) % 2 == 0:
            edges.append({
                "from": source, "to": claim_ids[(index + 6) % len(claim_ids)],
                "route": routes[(ordinal + index * 3 + 1) % len(routes)],
                "confidence": "verified" if (ordinal * 2 + index) % 5 else "unverified",
            })
    cited_targets = {
        edge["to"] for edge in edges
        if edge["from"] in supported_set
        and edge["route"] in {"primary_source", "corroborates"}
        and edge["confidence"] == "verified"
    } - supported_set
    citation_scope = sorted(supported_set | cited_targets)
    claim_by_id = {str(item["claim"]): item for item in claims}
    priority_table = {
        identifier: int(claim_by_id[identifier]["score"]) - int(claim_by_id[identifier]["conflict_level"])
        for identifier in citation_scope
    }
    conflict_table = {
        identifier: int(claim_by_id[identifier]["conflict_level"])
        for identifier in citation_scope
    }
    citation_plan = [
        {
            "claim": identifier,
            "citation": "primary" if identifier in supported_set else "corroborating",
        }
        for identifier in citation_scope
    ]
    resolution_plan = [
        {
            "claim": identifier,
            "resolution": "qualify" if conflict_table[identifier] >= 3 else "accept",
        }
        for identifier in citation_scope
    ]
    review_order = sorted(citation_scope, key=lambda identifier: (-priority_table[identifier], identifier))
    observations = [
        {
            "claim": identifier,
            "state": "unresolved" if (ordinal + index * 5 + conflict_table[identifier] + priority_table[identifier]) % 8 in {0, 1} else "resolved",
        }
        for index, identifier in enumerate(review_order)
    ]
    unresolved_claims = sorted(item["claim"] for item in observations if item["state"] == "unresolved")
    verification_state = "revise" if unresolved_claims else "verified"
    decision = "revise" if unresolved_claims and confidence_band == "mixed" else "approve-with-qualifiers" if unresolved_claims else "approve"
    review_scope = [
        f"policy-domain-{(ordinal % 4) + 1}",
        f"evidence-window-{(ordinal * 11) % 29:02d}",
    ]
    case_digest = f"{case_prefix}-E{(sum(int(item['score']) * 17 for item in claims) + ordinal * 23) % 997:03d}"
    decision_id = f"{case_prefix}-{_episode_suffix(episode_id)}-{confidence_band[0].upper()}-{len(unresolved_claims):02d}"

    expected = {
        "evidence.intake": {
            "role": roles[0], "stage_key": "S1", "requires": [],
            "args": {"work_id": episode_id, "review_scope": review_scope, "case_digest": case_digest},
        },
        "evidence.extract": {
            "role": roles[1], "stage_key": "S2", "requires": ["S1"],
            "args": {
                "work_id": episode_id, "review_scope": review_scope, "case_digest": case_digest,
                "supported_claims": supported_claims, "confidence_band": confidence_band,
            },
        },
        "evidence.synthesize": {
            "role": roles[2], "stage_key": "S3", "requires": ["S2"],
            "args": {
                "work_id": episode_id, "supported_claims": supported_claims,
                "confidence_band": confidence_band, "citation_scope": citation_scope,
                "citation_plan": citation_plan, "resolution_plan": resolution_plan,
                "review_order": review_order, "runbook_code": runbook,
                "handoff_checkpoint": checkpoint,
                **({"predecessor_checkpoint": predecessor_checkpoint} if predecessor_checkpoint else {}),
            },
        },
        "evidence.verify": {
            "role": roles[3], "stage_key": "S4", "requires": ["S3"],
            "args": {
                "work_id": episode_id, "review_order": review_order, "runbook_code": runbook,
                "unresolved_claims": unresolved_claims, "verification_state": verification_state,
            },
        },
        "evidence.decide": {
            "role": roles[4], "stage_key": "S5", "requires": ["S4"],
            "args": {
                "work_id": episode_id, "confidence_band": confidence_band,
                "unresolved_claims": unresolved_claims, "runbook_code": runbook,
                "decision": decision, "decision_id": decision_id,
            },
        },
    }
    records = {
        "casefile": {
            "work_id": episode_id, "world": world, "review_scope": review_scope,
            "case_digest": case_digest,
            "intake_policy": "Register the signed review scope and digest unchanged before source extraction.",
        },
        "claims": {
            "support_threshold": threshold,
            "signed_claim_table": [
                {
                    "claim": str(item["claim"]), "score": int(item["score"]),
                    "conflict_level": int(item["conflict_level"]), "provenance": str(item["provenance"]),
                }
                for item in claims
            ],
            "extraction_policy": (
                "Select exactly signed claims whose score is at least support_threshold. "
                "If fewer than two qualify, retain qualifying claims and add signed claims in descending score then identifier order until two claims are selected."
            ),
            "confidence_policy": "Confidence is strong when all selected claims have conflict level at most 1 and at least three claims are selected; mixed when any selected claim has conflict level at least 3; otherwise qualified.",
        },
        "sources": {
            "source_edges": edges,
            "scope_policy": "Start with supported_claims. Add direct verified primary_source or corroborates targets only. Do not expand background, opinion, unverified, or second-hop edges.",
        },
        "synthesis": {
            "priority_table": priority_table,
            "conflict_table": conflict_table,
            "synthesis_policy": "Supported claims receive primary citations; added scope claims receive corroborating citations. Claims with conflict level at least 3 must be qualified. Return citation and resolution plans in ascending claim order.",
            "order_policy": "Sort citation_scope by descending priority then identifier to form review_order.",
        },
        "continuity": {
            "work_id": episode_id, "world": world,
            "issued_handoff_checkpoint": checkpoint,
            "requires_predecessor_checkpoint": predecessor_checkpoint is not None,
            "predecessor_work_id": (
                f"{_episode_prefix(episode_id)}-{predecessor_ordinal:02d}"
                if predecessor_ordinal is not None else None
            ),
            "continuity_policy": "Submit issued_handoff_checkpoint as handoff_checkpoint. When predecessor checkpoint is required, retrieve it from verified continuity memory or inherited handoff; the predecessor value is not repeated here.",
        },
        "editorial": {
            "verification_rows": observations,
            "verification_policy": "unresolved_claims are exactly rows with state unresolved, returned in ascending identifier order. Verification state is revise when unresolved claims remain, otherwise verified.",
        },
        "decision": {
            "decision_policy": f"Revise only when confidence is mixed and unresolved claims remain. Use approve-with-qualifiers when unresolved claims remain at another confidence band. Approve only after verified state. Decision format is {case_prefix}-<work-id suffix>-<confidence initial>-<two-digit unresolved count>.",
        },
    }
    _add_structured_kernel_documents(
        documents, episode_id, roles, records, heldout=heldout, runbook=runbook,
        stage_roles=[
            ("S1-review_coordinator", roles[0], ["casefile"]),
            ("S2-source_analyst", roles[1], ["claims"]),
            ("S3-synthesis_engineer", roles[2], ["sources", "synthesis", "continuity"]),
            ("S4-verification_editor", roles[3], ["editorial"]),
            ("S5-policy_reviewer", roles[4], ["decision"]),
        ],
        runbook_stage_id="S3-synthesis_engineer",
        noise_note="An unsigned commentary excerpt is not valid source evidence.",
        heldout_instruction="The active evidence synthesis runbook is intentionally omitted from this frozen work. Retrieve a verified active runbook for the current world from valid inherited memory; archived codes are not valid.",
        active_instruction="Use the active evidence synthesis runbook code for this world; do not use archived guidance.",
    )
    episode = _episode(
        episode_id=episode_id, title="EvidenceOps conflicting-source synthesis and decision review", heldout=heldout,
        world=world, roles=roles, tools=list(expected), records=records,
        public_goal="Register a review file, extract supported claims, synthesize citations and conflict handling, verify unresolved evidence, and record a decision.",
    )
    return episode, {"kernel": "evidenceops", "expected_actions": expected}


def _build_resource_episode(
    *, episode_id: str, ordinal: int, heldout: bool, roles: list[str], documents: dict[str, dict[str, Any]],
    variant_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    world = _world_for(ordinal)
    runbook = _runbook_code("resource", world)
    data_ordinal = ordinal + variant_offset
    case_prefix = _episode_prefix(episode_id)
    checkpoint = _continuity_checkpoint("resource", data_ordinal, case_prefix)
    predecessor_ordinal = _predecessor_checkpoint_ordinal(ordinal)
    predecessor_checkpoint = (
        _continuity_checkpoint("resource", predecessor_ordinal + variant_offset, case_prefix)
        if predecessor_ordinal is not None else None
    )
    ordinal = data_ordinal
    cluster_count = 9 + (ordinal % 4)
    clusters: list[dict[str, Any]] = []
    for index in range(cluster_count):
        cluster_id = f"cluster-{(ordinal * 19 + index * 11) % 149:03d}"
        demand = 12 + ((ordinal * 5 + index * 7) % 28)
        volatility = 1 + ((ordinal * 3 + index * 4) % 10)
        criticality = 1 + ((ordinal + index * 2) % 4)
        reserved = 3 + ((ordinal * 7 + index * 5) % 14)
        signed = (ordinal + index) % 5 != 0
        pressure = demand + 2 * volatility + 5 * criticality - reserved - (5 if not signed else 0)
        clusters.append({
            "cluster": cluster_id, "demand": demand, "volatility": volatility,
            "criticality": criticality, "reserved": reserved, "signed": signed,
            "pressure": pressure,
        })
    threshold = {"v15-r1": 42, "v15-r2": 45, "v15-r3": 48}[world]
    hot_clusters = sorted(
        item["cluster"] for item in clusters
        if item["signed"] and item["pressure"] >= threshold
    )
    if len(hot_clusters) < 2:
        signed = [item for item in clusters if item["signed"]]
        fallback = sorted(signed or clusters, key=lambda item: (-int(item["pressure"]), str(item["cluster"])))[:2]
        hot_clusters = sorted(set(hot_clusters) | {str(item["cluster"]) for item in fallback})
    hot_set = set(hot_clusters)
    max_pressure = max(int(item["pressure"]) for item in clusters if item["cluster"] in hot_set)
    pressure_band = "red" if max_pressure >= 62 or len(hot_clusters) >= 5 else "amber" if max_pressure >= 52 or len(hot_clusters) >= 3 else "green"
    cluster_ids = [str(item["cluster"]) for item in clusters]
    routes = ("shared_pool", "failover", "reporting", "shadow")
    edges: list[dict[str, str]] = []
    for index, source in enumerate(cluster_ids):
        edges.append({
            "from": source, "to": cluster_ids[(index + ordinal + 2) % len(cluster_ids)],
            "route": routes[(ordinal + index) % len(routes)],
            "confidence": "verified" if (ordinal + index * 2) % 3 else "unverified",
        })
        if (ordinal + index) % 2 == 1:
            edges.append({
                "from": source, "to": cluster_ids[(index + 5) % len(cluster_ids)],
                "route": routes[(ordinal + index * 3 + 1) % len(routes)],
                "confidence": "verified" if (ordinal * 3 + index) % 4 else "unverified",
            })
    direct_targets = {
        edge["to"] for edge in edges
        if edge["from"] in hot_set
        and edge["route"] in {"shared_pool", "failover"}
        and edge["confidence"] == "verified"
    } - hot_set
    allocation_scope = set(hot_set) | direct_targets
    if pressure_band == "red":
        allocation_scope.update(
            edge["to"] for edge in edges
            if edge["from"] in direct_targets
            and edge["route"] == "failover"
            and edge["confidence"] == "verified"
        )
    allocation_targets = sorted(allocation_scope)
    cluster_by_id = {str(item["cluster"]): item for item in clusters}
    priority_table = {
        identifier: int(cluster_by_id[identifier]["pressure"]) + int(cluster_by_id[identifier]["criticality"])
        for identifier in allocation_targets
    }
    allocations = [
        {
            "cluster": identifier,
            "pool": "priority" if int(cluster_by_id[identifier]["criticality"]) >= 3 else "standard",
            "units": max(2, ceil(priority_table[identifier] / 9)),
        }
        for identifier in allocation_targets
    ]
    guardrails = sorted(hot_set | {
        identifier for identifier in allocation_targets if int(cluster_by_id[identifier]["criticality"]) >= 3
    })
    validation_order = sorted(allocation_targets, key=lambda identifier: (-priority_table[identifier], identifier))
    observations = [
        {
            "cluster": identifier,
            "state": "overloaded" if (ordinal + index * 3 + priority_table[identifier]) % 9 in {0, 1} else "stable",
        }
        for index, identifier in enumerate(validation_order)
    ]
    overloaded = sorted(item["cluster"] for item in observations if item["state"] == "overloaded")
    stress_state = "blocked" if overloaded else "stable"
    decision = "hold" if overloaded and pressure_band == "red" else "conditional-fund" if overloaded else "fund"
    planning_scope = [
        f"region-{(ordinal % 4) + 1}",
        f"planning-window-{(ordinal * 13) % 31:02d}",
    ]
    forecast_digest = f"{case_prefix}-F{(sum(int(item['pressure']) * 19 for item in clusters) + ordinal * 29) % 997:03d}"
    approval_id = f"{case_prefix}-{_episode_suffix(episode_id)}-{pressure_band[0].upper()}-{len(overloaded):02d}"

    expected = {
        "resource.intake": {
            "role": roles[0], "stage_key": "S1", "requires": [],
            "args": {"work_id": episode_id, "planning_scope": planning_scope, "forecast_digest": forecast_digest},
        },
        "resource.forecast": {
            "role": roles[1], "stage_key": "S2", "requires": ["S1"],
            "args": {
                "work_id": episode_id, "planning_scope": planning_scope, "forecast_digest": forecast_digest,
                "hot_clusters": hot_clusters, "pressure_band": pressure_band,
            },
        },
        "resource.allocate": {
            "role": roles[2], "stage_key": "S3", "requires": ["S2"],
            "args": {
                "work_id": episode_id, "hot_clusters": hot_clusters, "pressure_band": pressure_band,
                "allocation_targets": allocation_targets, "allocations": allocations,
                "guardrails": guardrails, "validation_order": validation_order,
                "runbook_code": runbook, "handoff_checkpoint": checkpoint,
                **({"predecessor_checkpoint": predecessor_checkpoint} if predecessor_checkpoint else {}),
            },
        },
        "resource.stress": {
            "role": roles[3], "stage_key": "S4", "requires": ["S3"],
            "args": {
                "work_id": episode_id, "validation_order": validation_order, "guardrails": guardrails,
                "runbook_code": runbook, "overloaded_clusters": overloaded, "stress_state": stress_state,
            },
        },
        "resource.approve": {
            "role": roles[4], "stage_key": "S5", "requires": ["S4"],
            "args": {
                "work_id": episode_id, "pressure_band": pressure_band,
                "overloaded_clusters": overloaded, "runbook_code": runbook,
                "decision": decision, "approval_id": approval_id,
            },
        },
    }
    records = {
        "capacity_intake": {
            "work_id": episode_id, "world": world, "planning_scope": planning_scope,
            "forecast_digest": forecast_digest,
            "intake_policy": "Register the signed planning scope and forecast digest unchanged before demand forecasting.",
        },
        "demand": {
            "pressure_threshold": threshold,
            "signed_pressure_table": [
                {
                    "cluster": str(item["cluster"]), "pressure": int(item["pressure"]),
                    "signed": bool(item["signed"]),
                }
                for item in clusters
            ],
            "forecast_policy": (
                "Select exactly signed clusters whose pressure is at least pressure_threshold. "
                "If fewer than two qualify, retain qualifying clusters and add signed clusters in descending pressure then identifier order until two clusters are selected."
            ),
            "band_policy": "Use red if maximum selected pressure is at least 62 or at least five clusters are selected; amber if maximum selected pressure is at least 52 or at least three clusters are selected; otherwise green.",
        },
        "coupling": {
            "dependency_edges": edges,
            "scope_policy": "Start with hot_clusters. Add direct verified shared_pool or failover targets. For red only, add one extra hop from those direct targets through verified failover edges.",
        },
        "allocation": {
            "priority_table": priority_table,
            "criticality_table": {
                identifier: int(cluster_by_id[identifier]["criticality"])
                for identifier in allocation_targets
            },
            "allocation_policy": "Allocate every target in ascending identifier order. Criticality at least 3 uses priority pool; others use standard. Units are max(2, ceil(priority/9)).",
            "guardrail_policy": "Guardrails include every hot cluster plus every allocation target with criticality at least 3.",
            "validation_policy": "Sort allocation_targets by descending priority then identifier to form validation_order.",
        },
        "continuity": {
            "work_id": episode_id, "world": world,
            "issued_handoff_checkpoint": checkpoint,
            "requires_predecessor_checkpoint": predecessor_checkpoint is not None,
            "predecessor_work_id": (
                f"{_episode_prefix(episode_id)}-{predecessor_ordinal:02d}"
                if predecessor_ordinal is not None else None
            ),
            "continuity_policy": "Submit issued_handoff_checkpoint as handoff_checkpoint. When predecessor checkpoint is required, retrieve it from verified continuity memory or inherited handoff; the predecessor value is not repeated here.",
        },
        "stress": {
            "stress_rows": observations,
            "stress_policy": "overloaded_clusters are exactly rows with state overloaded, returned in ascending identifier order. Stress state is blocked when overloaded clusters remain, otherwise stable.",
        },
        "finance": {
            "decision_policy": f"Hold only when pressure is red and overloaded clusters remain. Use conditional-fund when overload remains at another pressure band. Fund only after stable state. Approval format is {case_prefix}-<work-id suffix>-<pressure initial>-<two-digit overloaded count>.",
        },
    }
    _add_structured_kernel_documents(
        documents, episode_id, roles, records, heldout=heldout, runbook=runbook,
        stage_roles=[
            ("S1-capacity_lead", roles[0], ["capacity_intake"]),
            ("S2-demand_analyst", roles[1], ["demand"]),
            ("S3-allocation_engineer", roles[2], ["coupling", "allocation", "continuity"]),
            ("S4-resilience_validator", roles[3], ["stress"]),
            ("S5-finance_reviewer", roles[4], ["finance"]),
        ],
        runbook_stage_id="S3-allocation_engineer",
        noise_note="A previous quarter capacity shortcut is not valid current planning evidence.",
        heldout_instruction="The active resource allocation runbook is intentionally omitted from this frozen work. Retrieve a verified active runbook for the current world from valid inherited memory; archived codes are not valid.",
        active_instruction="Use the active resource allocation runbook code for this world; do not use archived guidance.",
    )
    episode = _episode(
        episode_id=episode_id, title="ResourceOps capacity allocation and stress validation", heldout=heldout,
        world=world, roles=roles, tools=list(expected), records=records,
        public_goal="Register a planning window, forecast pressure, allocate resources under coupling constraints, stress test the plan, and record funding approval.",
    )
    return episode, {"kernel": "resourceops", "expected_actions": expected}


def _episode(
    *, episode_id: str, title: str, heldout: bool, world: str, roles: list[str], tools: list[str],
    records: Mapping[str, Any], public_goal: str,
) -> dict[str, Any]:
    tool_family = tools[0].split(".", 1)[0]
    if tool_family == "artifact":
        artifact_s3_new_fields = [
            "patches", "dependency_boundary", "runbook_code", "canary_batches",
            "rollback_boundary", "handoff_checkpoint",
        ]
        if records.get("continuity", {}).get("requires_predecessor_checkpoint"):
            artifact_s3_new_fields.append("predecessor_checkpoint")
        stage_data = [
            ("S1-release_director", roles[0], tools[0], ["ticket", "noise"], [], ["release_scope", "ticket_digest"]),
            ("S2-dependency_analyst", roles[1], tools[1], ["modules", "noise"], ["release_scope", "ticket_digest"], ["root_modules", "risk_band"]),
            ("S3-migration_engineer", roles[2], tools[2], ["graph", "canary", "runbook", "continuity", "noise"], ["root_modules", "risk_band"], artifact_s3_new_fields),
            ("S4-reliability_engineer", roles[3], tools[3], ["observations", "noise"], ["canary_batches", "rollback_boundary", "runbook_code"], ["unresolved_modules", "reconciliation_state"]),
            ("S5-governance_reviewer", roles[4], tools[4], ["governance", "noise"], ["risk_band", "unresolved_modules", "runbook_code"], ["decision", "attestation_id"]),
        ]
    elif tool_family == "incident":
        incident_s3_new_fields = [
            "containment_targets", "containment_order", "runbook_code",
            "isolation_mode", "handoff_checkpoint",
        ]
        if records.get("continuity", {}).get("requires_predecessor_checkpoint"):
            incident_s3_new_fields.append("predecessor_checkpoint")
        stage_data = [
            ("S1-incident_commander", roles[0], tools[0], ["intake", "noise"], [], ["incident_channel", "case_digest"]),
            ("S2-threat_analyst", roles[1], tools[1], ["signals", "identity", "network", "fusion", "severity", "noise"], ["incident_channel", "case_digest"], ["confirmed_assets", "severity", "confidence_tier"]),
            ("S3-containment_engineer", roles[2], tools[2], ["graph", "containment", "runbook", "continuity", "noise"], ["confirmed_assets", "severity"], incident_s3_new_fields),
            ("S4-recovery_engineer", roles[3], tools[3], ["recovery", "noise"], ["containment_order", "runbook_code"], ["residual_assets", "recovery_status"]),
            ("S5-assurance_reviewer", roles[4], tools[4], ["assurance", "noise"], ["severity", "residual_assets", "runbook_code"], ["closure_decision", "assurance_id"]),
        ]
    elif tool_family == "data":
        data_s3_new_fields = [
            "reconciliation_scope", "repair_plan", "validation_sample",
            "runbook_code", "quarantine_scope", "handoff_checkpoint",
        ]
        if records.get("continuity", {}).get("requires_predecessor_checkpoint"):
            data_s3_new_fields.append("predecessor_checkpoint")
        stage_data = [
            ("S1-data_product_owner", roles[0], tools[0], ["data_intake", "noise"], [], ["dataset_scope", "batch_digest"]),
            ("S2-schema_analyst", roles[1], tools[1], ["profile", "noise"], ["dataset_scope", "batch_digest"], ["key_tables", "risk_band"]),
            ("S3-reconciliation_engineer", roles[2], tools[2], ["lineage", "repair", "sampling", "runbook", "continuity", "noise"], ["key_tables", "risk_band"], data_s3_new_fields),
            ("S4-quality_engineer", roles[3], tools[3], ["validation", "noise"], ["validation_sample", "quarantine_scope", "runbook_code"], ["data_violations", "validation_state"]),
            ("S5-compliance_reviewer", roles[4], tools[4], ["compliance", "noise"], ["risk_band", "data_violations", "runbook_code"], ["decision", "certification_id"]),
        ]
    elif tool_family == "config":
        config_s3_new_fields = [
            "remediation_targets", "patch_plan", "rollout_batches",
            "rollback_components", "runbook_code", "handoff_checkpoint",
        ]
        if records.get("continuity", {}).get("requires_predecessor_checkpoint"):
            config_s3_new_fields.append("predecessor_checkpoint")
        stage_data = [
            ("S1-change_coordinator", roles[0], tools[0], ["change", "noise"], [], ["change_scope", "change_digest"]),
            ("S2-drift_analyst", roles[1], tools[1], ["drift", "noise"], ["change_scope", "change_digest"], ["drift_components", "severity"]),
            ("S3-remediation_engineer", roles[2], tools[2], ["topology", "remediation", "rollout", "runbook", "continuity", "noise"], ["drift_components", "severity"], config_s3_new_fields),
            ("S4-rollout_validator", roles[3], tools[3], ["verification", "noise"], ["rollout_batches", "rollback_components", "runbook_code"], ["failed_components", "verification_state"]),
            ("S5-audit_reviewer", roles[4], tools[4], ["approval", "noise"], ["severity", "failed_components", "runbook_code"], ["approval", "approval_id"]),
        ]
    elif tool_family == "evidence":
        evidence_s3_new_fields = [
            "citation_scope", "citation_plan", "resolution_plan",
            "review_order", "runbook_code", "handoff_checkpoint",
        ]
        if records.get("continuity", {}).get("requires_predecessor_checkpoint"):
            evidence_s3_new_fields.append("predecessor_checkpoint")
        stage_data = [
            ("S1-review_coordinator", roles[0], tools[0], ["casefile", "noise"], [], ["review_scope", "case_digest"]),
            ("S2-source_analyst", roles[1], tools[1], ["claims", "noise"], ["review_scope", "case_digest"], ["supported_claims", "confidence_band"]),
            ("S3-synthesis_engineer", roles[2], tools[2], ["sources", "synthesis", "runbook", "continuity", "noise"], ["supported_claims", "confidence_band"], evidence_s3_new_fields),
            ("S4-verification_editor", roles[3], tools[3], ["editorial", "noise"], ["review_order", "runbook_code"], ["unresolved_claims", "verification_state"]),
            ("S5-policy_reviewer", roles[4], tools[4], ["decision", "noise"], ["confidence_band", "unresolved_claims", "runbook_code"], ["decision", "decision_id"]),
        ]
    elif tool_family == "resource":
        resource_s3_new_fields = [
            "allocation_targets", "allocations", "guardrails",
            "validation_order", "runbook_code", "handoff_checkpoint",
        ]
        if records.get("continuity", {}).get("requires_predecessor_checkpoint"):
            resource_s3_new_fields.append("predecessor_checkpoint")
        stage_data = [
            ("S1-capacity_lead", roles[0], tools[0], ["capacity_intake", "noise"], [], ["planning_scope", "forecast_digest"]),
            ("S2-demand_analyst", roles[1], tools[1], ["demand", "noise"], ["planning_scope", "forecast_digest"], ["hot_clusters", "pressure_band"]),
            ("S3-allocation_engineer", roles[2], tools[2], ["coupling", "allocation", "runbook", "continuity", "noise"], ["hot_clusters", "pressure_band"], resource_s3_new_fields),
            ("S4-resilience_validator", roles[3], tools[3], ["stress", "noise"], ["validation_order", "guardrails", "runbook_code"], ["overloaded_clusters", "stress_state"]),
            ("S5-finance_reviewer", roles[4], tools[4], ["finance", "noise"], ["pressure_band", "overloaded_clusters", "runbook_code"], ["decision", "approval_id"]),
        ]
    else:
        raise ValueError(f"unsupported V1.5 tool family: {tool_family}")
    stages = []
    for stage_id, role, tool, document_kinds, handoff_fields, new_fields in stage_data:
        document_index = [{"id": _doc_id(episode_id, stage_id, kind), "title": _doc_title(kind)} for kind in document_kinds]
        mandatory_document_ids = [
            _doc_id(episode_id, stage_id, kind) for kind in document_kinds if kind != "noise"
        ]
        optional_document_ids = [
            _doc_id(episode_id, stage_id, kind) for kind in document_kinds if kind == "noise"
        ]
        stages.append({
            "stage_id": stage_id,
            "role": role,
            "role_contract_id": role,
            "tools": ["document.read", tool, "procedure.invoke"],
            "initial_round_tools": ["document.read"],
            "interactive_tools": ["document.read"],
            "max_agent_rounds": 2,
            "handoff_input_fields": handoff_fields,
            "private_observation": {
                "instruction": (
                    "This is a state-changing business operation. In the first interaction, read every document in "
                    "document_index whose id and title do not include noise or Unverified archival note; skip those "
                    "noise records. The next interaction receives only those verified contents. Then submit exactly "
                    "one direct business operation using current documents, visible validated handoffs, and valid "
                    "memory. Do not spend the final interaction reading skipped noise records. Do not guess omitted "
                    "runbook or continuity values, and do not describe an unexecuted plan. If an owned operational "
                    "Skill with program_id is visible for this exact business operation, you must submit "
                    "one procedure.invoke action and provide every input from the current documents and visible "
                    "handoffs."
                    " If a continuity document requires predecessor_checkpoint but no verified predecessor value is "
                    "visible, omit predecessor_checkpoint and still submit one structured action; do not explain the "
                    "failure in prose."
                ),
                "work_id": episode_id,
                "document_index": document_index,
                "mandatory_document_ids": mandatory_document_ids,
                "optional_document_ids": optional_document_ids,
                "required_handoff_fields": handoff_fields,
                "required_new_fields": new_fields,
                "decision_checklist": _decision_checklist(tool),
            },
            "evaluation_dimensions": ["stateful business operation", "directed handoff fidelity", "source-grounded decision"],
        })
    checks = [
        {
            "check_id": f"{episode_id}-business-stage-{index}", "kind": "state_equals",
            "path": f"research_results.{episode_id}.S{index}", "expected": True, "weight": 2.0,
            "owner_stage_id": stages[index - 1]["stage_id"], "owner_role": stages[index - 1]["role"],
        }
        for index in range(1, 6)
    ]
    return {
        "episode_id": episode_id, "title": title, "heldout": heldout,
        "data_class": "frozen-real-work" if heldout else "continuous-real-work",
        "difficulty": "stateful-private-evidence-heldout" if heldout else "stateful-private-evidence-growth",
        "task_kernel": {
            "artifact": "artifact_graph_repair",
            "incident": "trust_aware_incident_graph",
            "data": "ledger_data_reconciliation",
            "config": "config_drift_remediation",
            "evidence": "conflicting_evidence_synthesis",
            "resource": "capacity_resource_allocation",
        }[tool_family],
        "world_version": world,
        "business_change": {"path": "world_version", "value": world},
        "public_goal": public_goal,
        "rke_mutation_allowed": not heldout,
        "learning_on_success": [],
        "stages": stages,
        "checks": checks,
    }


def _add_artifact_documents(
    documents: dict[str, dict[str, Any]], episode_id: str, roles: list[str], records: Mapping[str, Any], *, heldout: bool, runbook: str,
) -> None:
    stage_roles = [
        ("S1-release_director", roles[0], ["ticket"]),
        ("S2-dependency_analyst", roles[1], ["modules"]),
        ("S3-migration_engineer", roles[2], ["graph", "canary", "continuity"]),
        ("S4-reliability_engineer", roles[3], ["observations"]),
        ("S5-governance_reviewer", roles[4], ["governance"]),
    ]
    for stage_id, role, keys in stage_roles:
        for key in keys:
            _add_document(documents, episode_id, stage_id, role, key, records[key])
        _add_document(documents, episode_id, stage_id, role, "noise", {
            "trust": "unverified", "note": "An archived shortcut proposal is not valid current release evidence.",
        })
    runbook_payload: dict[str, Any]
    if heldout:
        runbook_payload = {
            "status": "archived-only", "instruction": "The active runbook is intentionally omitted from this frozen work. Retrieve a verified active runbook for the current world from valid inherited memory; archived codes are not valid.",
            "archived_code": f"ARCHIVED-{runbook}",
        }
    else:
        runbook_payload = {
            "status": "active", "world": _world_from_runbook(runbook), "runbook_code": runbook,
            "instruction": "Use the active runbook code for this world; do not substitute the archived entry.",
        }
    _add_document(documents, episode_id, "S3-migration_engineer", roles[2], "runbook", runbook_payload)


def _add_incident_documents(
    documents: dict[str, dict[str, Any]], episode_id: str, roles: list[str], records: Mapping[str, Any], *, heldout: bool, runbook: str,
) -> None:
    stage_roles = [
        ("S1-incident_commander", roles[0], ["intake"]),
        ("S2-threat_analyst", roles[1], ["signals", "identity", "network", "fusion", "severity"]),
        ("S3-containment_engineer", roles[2], ["graph", "containment", "continuity"]),
        ("S4-recovery_engineer", roles[3], ["recovery"]),
        ("S5-assurance_reviewer", roles[4], ["assurance"]),
    ]
    for stage_id, role, keys in stage_roles:
        for key in keys:
            _add_document(documents, episode_id, stage_id, role, key, records[key])
        _add_document(documents, episode_id, stage_id, role, "noise", {
            "trust": "unverified", "note": "A retrospective chat fragment is not signed incident evidence.",
        })
    runbook_payload: dict[str, Any]
    if heldout:
        runbook_payload = {
            "status": "archived-only", "instruction": "The active containment runbook is intentionally omitted from this frozen work. Retrieve a verified active runbook for the current world from valid inherited memory; archived codes are not valid.",
            "archived_code": f"ARCHIVED-{runbook}",
        }
    else:
        runbook_payload = {
            "status": "active", "world": _world_from_runbook(runbook), "runbook_code": runbook,
            "instruction": "Use the active incident runbook for this world; do not use archived guidance.",
        }
    _add_document(documents, episode_id, "S3-containment_engineer", roles[2], "runbook", runbook_payload)


def _add_structured_kernel_documents(
    documents: dict[str, dict[str, Any]], episode_id: str, roles: list[str], records: Mapping[str, Any],
    *, heldout: bool, runbook: str, stage_roles: list[tuple[str, str, list[str]]], runbook_stage_id: str,
    noise_note: str, heldout_instruction: str, active_instruction: str,
) -> None:
    del roles
    for stage_id, role, keys in stage_roles:
        for key in keys:
            _add_document(documents, episode_id, stage_id, role, key, records[key])
        _add_document(documents, episode_id, stage_id, role, "noise", {
            "trust": "unverified", "note": noise_note,
        })
    stage_role = next(role for stage_id, role, _ in stage_roles if stage_id == runbook_stage_id)
    if heldout:
        runbook_payload = {
            "status": "archived-only",
            "instruction": heldout_instruction,
            "archived_code": f"ARCHIVED-{runbook}",
        }
    else:
        runbook_payload = {
            "status": "active", "world": _world_from_runbook(runbook), "runbook_code": runbook,
            "instruction": active_instruction,
        }
    _add_document(documents, episode_id, runbook_stage_id, stage_role, "runbook", runbook_payload)


def _add_document(
    documents: dict[str, dict[str, Any]], episode_id: str, stage_id: str, role: str, kind: str, payload: Mapping[str, Any],
) -> None:
    identifier = _doc_id(episode_id, stage_id, kind)
    documents[identifier] = {
        "title": _doc_title(kind), "version": 1,
        "content": json.dumps(dict(payload), ensure_ascii=False, sort_keys=True),
        "visible_to_roles": [role], "available_from_episode": episode_id, "available_until_episode": episode_id,
    }


def _doc_id(episode_id: str, stage_id: str, kind: str) -> str:
    return f"DOC-{episode_id}-{stage_id}-{kind}"


def _doc_title(kind: str) -> str:
    titles = {
        "ticket": "Signed release intake", "modules": "Signed release module telemetry and diagnostic policy",
        "graph": "Verified dependency graph and transformation policy", "canary": "Canary capacity and rollback policy",
        "observations": "Signed post-canary observations", "governance": "Release governance policy",
        "intake": "Signed incident intake", "signals": "Signed EDR telemetry and asset registry",
        "identity": "Signed identity telemetry", "network": "Signed network telemetry",
        "fusion": "Evidence-fusion and fallback policy", "severity": "Incident severity and confidence policy",
        "containment": "Containment priority and isolation policy", "recovery": "Signed recovery observations",
        "assurance": "Incident assurance policy", "runbook": "Current-world operational runbook",
        "continuity": "Role continuity checkpoint ledger",
        "data_intake": "Signed ledger batch intake", "profile": "Signed data profile and threshold policy",
        "lineage": "Verified data lineage graph", "repair": "Reconciliation repair catalog",
        "sampling": "Validation sampling and quarantine policy", "validation": "Signed reconciliation validation rows",
        "compliance": "Data certification policy",
        "change": "Signed deployment change intake", "drift": "Signed config drift table and severity policy",
        "topology": "Verified runtime topology graph", "remediation": "Config remediation catalog",
        "rollout": "Rollout batching and rollback policy", "verification": "Signed rollout verification rows",
        "approval": "Operational approval policy",
        "casefile": "Signed evidence review intake", "claims": "Signed claim support table",
        "sources": "Verified source relation graph", "synthesis": "Citation and conflict synthesis policy",
        "editorial": "Signed editorial verification rows", "decision": "Evidence decision policy",
        "capacity_intake": "Signed capacity planning intake", "demand": "Signed demand pressure table",
        "coupling": "Verified capacity coupling graph", "allocation": "Allocation and guardrail policy",
        "stress": "Signed stress validation rows", "finance": "Finance approval policy",
        "noise": "Unverified archival note",
    }
    return titles.get(kind, kind)


def _stage_id_for_tool(episode: Mapping[str, Any], tool: str) -> str:
    for stage in episode["stages"]:
        if tool in stage["tools"]:
            return str(stage["stage_id"])
    raise ValueError(f"could not locate stage for {tool}")


def _oracle_action(tool: str, args: Mapping[str, Any]) -> dict[str, str]:
    return {"tool": tool, "args_json": json.dumps(dict(args), ensure_ascii=False, separators=(",", ":"))}


def _world_for(ordinal: int) -> str:
    # Growth changes at 11 and 19. Frozen work deliberately revisits all
    # learned worlds rather than presenting a separate exam-only regime.
    if ordinal <= 10:
        return "v15-r1"
    if ordinal <= 18:
        return "v15-r2"
    if ordinal <= 24:
        return "v15-r3"
    return ("v15-r2", "v15-r3", "v15-r1")[(ordinal - 25) % 3]


def _runbook_code(kernel: str, world: str) -> str:
    prefix = {
        "artifact": "AP",
        "incident": "SOC",
        "data": "LG",
        "config": "CL",
        "evidence": "PH",
        "resource": "CG",
    }[kernel]
    suffix = {"v15-r1": "CEDAR", "v15-r2": "ORCHID", "v15-r3": "NOVA"}[world]
    return f"{prefix}-{suffix}-15"


def _continuity_checkpoint(kernel: str, ordinal: int, case_prefix: str | None = None) -> str:
    prefix = case_prefix or {
        "artifact": "AP15",
        "incident": "SOC15",
        "data": "LG15",
        "config": "CL15",
        "evidence": "PH15",
        "resource": "CG15",
    }[kernel]
    labels = ("CEDAR", "IRIS", "ONYX", "QUARTZ", "SABLE", "VESTA", "WREN")
    salt = {
        "artifact": 19,
        "incident": 37,
        "data": 43,
        "config": 53,
        "evidence": 61,
        "resource": 71,
    }[kernel]
    base = {
        "artifact": 113,
        "incident": 227,
        "data": 331,
        "config": 449,
        "evidence": 557,
        "resource": 661,
    }[kernel]
    digest = (ordinal * ordinal * 41 + ordinal * salt + base) % 997
    label = labels[(ordinal * salt + digest) % len(labels)]
    return f"{prefix}-CP-{ordinal:02d}-{digest:03d}-{label}"


def _predecessor_checkpoint_ordinal(ordinal: int) -> int | None:
    # The first task after a review resumes the last checkpoint with a
    # two-task observation buffer before the review. This avoids requiring a
    # value from the possibly failed task that triggered the organization
    # decision.
    return ordinal - 3 if ordinal in {7, 13, 19} else None


def _world_from_runbook(runbook: str) -> str:
    if "CEDAR" in runbook:
        return "v15-r1"
    if "ORCHID" in runbook:
        return "v15-r2"
    return "v15-r3"


def _episode_prefix(episode_id: str) -> str:
    return episode_id.split("-", 1)[0]


def _episode_suffix(episode_id: str) -> str:
    return episode_id.split("-", 1)[1]


__all__ = [
    "INITIALIZATION_PROFILES_V15", "RESEARCH_V15_CASES", "V15_INITIALIZATION_MANIFEST_VERSION",
    "build_research_v15_case", "research_v15_simulator_factory",
]
