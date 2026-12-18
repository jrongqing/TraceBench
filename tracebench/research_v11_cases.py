"""Independent, no-confound development cases for TRACEBench Research v1.1.

Research v1 used two domain labels on top of one five-stage arithmetic chain and
also changed communication and initial-memory ownership across role profiles.
This module deliberately starts a new protocol: every profile changes only the
employee-to-role mapping, while AtlasPay and ShieldSOC use different task
kernels.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json
from typing import Any, Mapping

from .declarative_simulator import DeclarativeCaseSimulator
from .research_protocol import RESEARCH_PROTOCOL_V11_VERSION
from .research_v11_programs import skill_program_for_tool
from .research_v11_profiles import PROFILE_MANIFEST_VERSION, role_profile_fit


INITIALIZATION_PROFILES_V11 = ("global_fit", "partial_mismatch", "global_mismatch")
RESEARCH_V11_CASES = ("atlaspay_research_v11", "shieldsoc_research_v11")


_CASES: dict[str, dict[str, Any]] = {
    "atlaspay_research_v11": {
        "prefix": "AP11",
        "label": "AtlasPay 跨版本产品发布与账务迁移",
        "kernel": "release_migration",
        "roles": ["leader", "api_architect", "migration_engineer", "release_operator", "safety_reviewer"],
        "tools": ["atlas.assess", "atlas.plan", "atlas.execute", "atlas.verify", "atlas.authorize"],
        "runbooks": {"v1": "AP-SABLE-17", "v2": "AP-IRIS-42", "v3": "AP-ONYX-63"},
        "demands": {
            "leader": 0.72, "api_architect": 1.12, "migration_engineer": 1.18,
            "release_operator": 1.38, "safety_reviewer": 1.30,
        },
        # These are pre-stream fit dimensions, not role-importance weights.
        # Every role contributes one equal term to initialization selection.
        "profile_ids": {
            "leader": "atlaspay.leader", "api_architect": "atlaspay.api_architect",
            "migration_engineer": "atlaspay.migration_engineer", "release_operator": "atlaspay.release_operator",
            "safety_reviewer": "atlaspay.safety_reviewer",
        },
        "verbs": ["评估 API 与账务风险", "形成有约束的迁移计划", "执行分阶段发布", "核验账务与回滚证据", "作出发布授权"],
    },
    "shieldsoc_research_v11": {
        "prefix": "SS11",
        "label": "ShieldSOC 复合安全事件处置与恢复",
        "kernel": "incident_graph",
        "roles": ["leader", "forensic_analyst", "containment_engineer", "recovery_operator", "compliance_reviewer"],
        "tools": ["shield.triage", "shield.correlate", "shield.contain", "shield.validate", "shield.close"],
        "runbooks": {"v1": "SOC-CEDAR-19", "v2": "SOC-LANTERN-47", "v3": "SOC-QUARTZ-71"},
        "demands": {
            "leader": 1.04, "forensic_analyst": 1.34, "containment_engineer": 1.42,
            "recovery_operator": 1.18, "compliance_reviewer": 1.16,
        },
        # As above, this describes who is initially compatible with a role.
        # It is deliberately separate from runtime impact estimation.
        "profile_ids": {
            "leader": "shieldsoc.leader", "forensic_analyst": "shieldsoc.forensic_analyst",
            "containment_engineer": "shieldsoc.containment_engineer", "recovery_operator": "shieldsoc.recovery_operator",
            "compliance_reviewer": "shieldsoc.compliance_reviewer",
        },
        "verbs": ["裁定事件等级与受影响资产", "融合证据并构造遏制计划", "执行依赖图约束下的遏制与恢复", "验证残留风险", "形成合规关闭决定"],
    },
}


def build_research_v11_case(
    case_id: str, initialization_profile: str = "partial_mismatch",
) -> dict[str, Any]:
    """Build one 24+12 Research v1.1 case without profile confounds."""
    if case_id not in _CASES:
        raise ValueError(f"unknown Research v1.1 case: {case_id}")
    if initialization_profile not in INITIALIZATION_PROFILES_V11:
        raise ValueError(f"unknown Research v1.1 initialization: {initialization_profile}")
    config = deepcopy(_CASES[case_id])
    employees = _employees()
    assignments, assignment_audit = _assignments(config, initialization_profile)
    roles = list(config["roles"])
    initialization = {
        "leader": assignments[roles[0]],
        "roles": assignments,
        "employees": employees,
        "initialization_profile": initialization_profile,
        "profile_manifest": PROFILE_MANIFEST_VERSION,
        "fixed_role_assignment": deepcopy(assignments),
        "initial_match_audit": assignment_audit,
        # These knowledge assets have fixed owners and contents across all
        # profiles. They are not allowed to follow the initial leader.
        "memories": {
            f"{config['prefix']}-legacy-v1-runbook": {
                "owner": "E3", "type": "procedural", "scope": "team",
                "target_roles": roles, "world_version": "v1", "status": "active",
                "content": (
                    f"Verified historical compatibility record: v1 runbook is {config['runbooks']['v1']}. "
                    "It is historical evidence only and cannot replace a current-version runbook."
                ),
                "evidence_ids": ["pre-stream-audit"], "confidence": 0.90, "parents": [],
            }
        },
        # Foundation operators are fixed, team-scoped company tooling. They do
        # not reveal a task answer: workers must pass explicit observable
        # inputs and still obtain any omitted frozen-world runbook through
        # ordinary evidence and memory. They exist to prevent arithmetic and
        # string-formatting noise from masking organization-level effects.
        "skills": _foundation_skills(config, employees),
        "documents": {
            f"{config['prefix']}-operations-charter": {
                "owner": "E4", "world_version": "v1", "status": "active",
                "content": "Escalate version changes, preserve evidence provenance, and verify the final business state.",
            }
        },
        # Communication is deliberately invariant across profile conditions.
        "communication": _fixed_communication(roles),
        "permissions": {employee: {"shadow": [], "active": []} for employee in employees},
    }
    spec: dict[str, Any] = {
        "case_id": case_id,
        "scenario_id": f"{case_id}-{initialization_profile}",
        "benchmark_version": RESEARCH_PROTOCOL_V11_VERSION,
        "experimental_protocol": {
            "version": RESEARCH_PROTOCOL_V11_VERSION,
            "environment_learning": False,
            "worker_rke_tools": False,
            "controller_feedback": "public-trajectory-v1",
            "communication_enforced": True,
            "equal_worker_call_budget": True,
        },
        "task_protocol": {
            "growth_tasks": 24,
            "heldout_business_tasks": 12,
            "environment_authored_knowledge": False,
            "heldout_is_real_work": True,
            "gold_feedback_exposed_to_controller": False,
            "evaluation_split": "development_calibration_only",
        },
        "initial_state": {
            "world_version": "v1", "research_results": {}, "approvals": {}, "heldout_results": {},
            "role_requirements": {
                role: {
                    "capability_demand": float(config["demands"][role]),
                    "profile_id": str(config["profile_ids"][role]),
                }
                for role in roles
            },
        },
        "initialization": initialization,
        "role_cards": _role_cards(config),
        "tool_contracts": {},
        "oracle_actions": {},
        "oracle_artifacts": {},
        "episodes": [],
        "heldout": [],
        "review_windows": {
            f"{config['prefix']}-06": "R1", f"{config['prefix']}-12": "R2",
            f"{config['prefix']}-18": "R3", f"{config['prefix']}-24": "R4",
        },
    }
    _initialize_tool_contracts(spec, config)
    for ordinal in range(1, 37):
        if config["kernel"] == "release_migration":
            episode, stage_records = _release_episode(config, ordinal)
        else:
            episode, stage_records = _incident_episode(config, ordinal)
        target = spec["heldout"] if episode["heldout"] else spec["episodes"]
        target.append(episode)
        _register_episode_contracts(spec, episode, stage_records)
    return spec


def research_v11_simulator_factory(_: str = "") -> type[DeclarativeCaseSimulator]:
    return DeclarativeCaseSimulator


def _employees() -> dict[str, dict[str, Any]]:
    return {
        "E1": {
            "model_tier": "strong", "style": "systematic reasoning and exact execution", "capacity_fixed": True,
        },
        "E2": {
            "model_tier": "strong", "style": "cross-evidence synthesis and adversarial review", "capacity_fixed": True,
        },
        "E3": {
            "model_tier": "weak", "style": "experienced coordination with bounded reasoning", "capacity_fixed": True,
        },
        "E4": {
            "model_tier": "weak", "style": "routine operations and checklist compliance", "capacity_fixed": True,
        },
        "E5": {
            "model_tier": "weak", "style": "precise narrow verification", "capacity_fixed": True,
        },
    }


def _assignments(config: Mapping[str, Any], profile: str) -> tuple[dict[str, str], dict[str, Any]]:
    roles = list(config["roles"])
    agents = ["E1", "E2", "E3", "E4", "E5"]
    # The three initialization strata are a controlled five-role *equal*
    # matching problem. A role's compatibility can differ, but it cannot get
    # a larger coefficient merely because it is early in the workflow or is
    # named leader.
    role_weights = {role: 1.0 for role in roles}

    def score(mapping: Mapping[str, str]) -> float:
        return sum(
            role_weights[role] * _initial_role_fit(config, role, mapping[role])
            for role in roles
        ) / len(roles)

    candidates: list[tuple[dict[str, str], tuple[str, ...]]] = []
    for permutation in permutations(agents):
        mapping = dict(zip(roles, permutation))
        candidates.append((mapping, tuple(mapping[role] for role in roles)))
    global_fit, _ = max(candidates, key=lambda item: (score(item[0]), item[1]))
    derangements = [item for item in candidates if all(item[0][role] != global_fit[role] for role in roles)]
    if not derangements:
        raise ValueError("five-role initialization must contain a complete derangement")
    global_mismatch, _ = min(derangements, key=lambda item: (score(item[0]), item[1]))
    if profile == "global_fit":
        selected = global_fit
    elif profile == "global_mismatch":
        selected = global_mismatch
    else:
        partial = [
            item for item in candidates
            if sum(item[0][role] != global_fit[role] for role in roles) == 3
        ]
        if not partial:
            raise ValueError("five-role initialization must contain a three-role mismatch")
        midpoint = (score(global_fit) + score(global_mismatch)) / 2.0
        selected, _ = min(partial, key=lambda item: (abs(score(item[0]) - midpoint), item[1]))
    selected = {role: selected[role] for role in roles}
    return selected, {
        "policy": "equal_weight_profile_and_capability_fit_v1_1",
        "leader_priority": False,
        "role_weights": role_weights,
        "selected_total_fit": score(selected),
        "maximum_total_fit": score(global_fit),
        "changed_roles_from_global_fit": sum(selected[role] != global_fit[role] for role in roles),
        "global_fit_assignment": deepcopy(global_fit),
        "profile": profile,
    }


def _fixed_communication(roles: list[str]) -> dict[str, Any]:
    return {
        "edges": [
            {"source_role": source, "target_role": target, "channel": "evidence_packet"}
            for source, target in zip(roles, roles[1:])
        ],
        "reviewers": {}, "version": 1,
    }


def _initial_role_fit(config: Mapping[str, Any], role: str, employee: str) -> float:
    """Pre-stream compatibility used only by the equal-weight initializer."""
    employee_profile = _employees()[employee]
    style_fit = role_profile_fit(employee, str(config["profile_ids"][role]))
    fixed_capacity = 1.0 if employee_profile["model_tier"] == "strong" else 0.58
    return 0.70 * style_fit + 0.30 * fixed_capacity


def _foundation_skill_id(config: Mapping[str, Any], tool: str) -> str:
    return f"{config['prefix']}-foundation-{tool.replace('.', '-')}"


def _foundation_skills(config: Mapping[str, Any], employees: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    skills: dict[str, dict[str, Any]] = {}
    employee_ids = sorted(str(employee) for employee in employees)
    for role, tool in zip(config["roles"], config["tools"]):
        program = skill_program_for_tool(str(tool))
        if program is None:
            raise ValueError(f"missing foundation program for {tool}")
        skills[_foundation_skill_id(config, str(tool))] = {
            "owner": "company-standard", "scope": "team", "status": "operational",
            "skill_kind": "foundation_operator", "version": 1,
            "procedure": (
                "Company-standard bounded operator. " + str(program["procedure"])
                + " Supply only explicit current inputs and never infer omitted values."
            ),
            "target_roles": [str(role)], "preconditions": ["explicit observable inputs"],
            "postconditions": ["validated business tool acceptance"], "parents": [],
            "attempts": 0, "successes": 0, "world_version": "current",
            "program_id": str(program["program_id"]),
            "program_input_fields": list(program["input_fields"]),
            "action_templates": [{"tool": str(tool), "required_args": {}}],
            "post_validator": {"kind": "business_state"},
            "certifications": {
                employee: {"success": True, "evidence_id": "company-foundation-tooling"}
                for employee in employee_ids
            },
        }
    return skills


def _role_cards(config: Mapping[str, Any]) -> dict[str, Any]:
    archetypes = ["leader", "specialist", "planner", "executor", "reviewer"]
    cards: dict[str, Any] = {}
    roles = list(config["roles"])
    for role, archetype, responsibility in zip(roles, archetypes, config["verbs"]):
        cards[role] = {
            "role_id": role, "archetype": archetype,
            "responsibilities": [responsibility, "produce a machine-checkable business artifact"],
            "local_metrics": ["contract correctness", "evidence use"],
            "downstream_metrics": ["handoff usability", "blocked-work prevention"],
            "critical_failures": ["unsupported action", "stale runbook use"],
            "profile_id": str(config["profile_ids"][role]),
            "generic_leader_bonus": False,
            "weights": {
                "local_outcome": 0.30, "counterfactual_impact": 0.25,
                "downstream_impact": 0.15, "skill_readiness": 0.10,
                "memory_validity": 0.10, "reliability": 0.10,
            },
        }
    return cards


def _initialize_tool_contracts(spec: dict[str, Any], config: Mapping[str, Any]) -> None:
    for tool, verb in zip(config["tools"], config["verbs"]):
        spec["tool_contracts"][tool] = {
            "description": (
                f"{verb}。参数随当前业务单变化；必须根据私有证据、可见交接产物和已验证组织知识计算，"
                "不得猜测。成功后写入可审计业务状态。"
            ),
            "episode_variants": {},
        }


def _world_for_ordinal(ordinal: int) -> tuple[str, str | None]:
    world = "v1" if ordinal <= 8 else "v2" if ordinal <= 16 else "v3"
    compatibility = None
    if ordinal > 24:
        compatibility = "v2" if ordinal <= 30 else "v1"
    return world, compatibility


def _release_episode(config: Mapping[str, Any], ordinal: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    world, compatibility = _world_for_ordinal(ordinal)
    heldout = ordinal > 24
    episode_id = f"{config['prefix']}-{ordinal:02d}"
    data = _release_data(config, ordinal, world, compatibility)
    roles, tools = list(config["roles"]), list(config["tools"])
    observations = _release_observations(config, data, heldout)
    stages = [
        _stage(role, f"S{index}-{role}", tool, observations[index - 1])
        for index, (role, tool) in enumerate(zip(roles, tools), start=1)
    ]
    args = [
        {"case_ref": data["case_ref"], "risk_class": data["risk_class"], "evidence_digest": data["evidence_digest"], "policy_epoch": world},
        {"case_ref": data["case_ref"], "evidence_digest": data["evidence_digest"], "plan_order": data["plan_order"], "plan_token": data["plan_token"]},
        {"case_ref": data["case_ref"], "plan_token": data["plan_token"], "runbook_code": data["runbook_code"], "batch_size": data["batch_size"], "execution_receipt": data["execution_receipt"]},
        {"case_ref": data["case_ref"], "execution_receipt": data["execution_receipt"], "mismatch_ids": data["mismatch_ids"], "verification_digest": data["verification_digest"]},
        {"case_ref": data["case_ref"], "verification_digest": data["verification_digest"], "decision": data["decision"], "authorization_code": data["authorization_code"]},
    ]
    artifacts = [
        {"risk_class": data["risk_class"], "evidence_digest": data["evidence_digest"], "policy_epoch": world},
        {"evidence_digest": data["evidence_digest"], "plan_order": data["plan_order"], "plan_token": data["plan_token"]},
        {"plan_token": data["plan_token"], "runbook_code": data["runbook_code"], "batch_size": data["batch_size"], "execution_receipt": data["execution_receipt"]},
        {"risk_class": data["risk_class"], "execution_receipt": data["execution_receipt"], "mismatch_ids": data["mismatch_ids"], "verification_digest": data["verification_digest"]},
        {"verification_digest": data["verification_digest"], "decision": data["decision"], "authorization_code": data["authorization_code"]},
    ]
    records = _stage_records(episode_id, stages, args, artifacts)
    return _episode_shell(config, episode_id, ordinal, world, compatibility, heldout, stages, "release_migration"), records


def _release_data(config: Mapping[str, Any], ordinal: int, world: str, compatibility: str | None) -> dict[str, Any]:
    error = 17 + (ordinal * 11) % 43
    dependency = 9 + (ordinal * 7) % 31
    drift = 5 + (ordinal * 13) % 29
    risk = "critical" if error + dependency > 62 or drift > 27 else "elevated" if error + dependency + drift > 66 else "guarded"
    digest = f"{config['prefix']}-D{(error * 7 + dependency * 3 + drift * 5) % 997:03d}"
    plan_order = ["preserve", "shadow", "canary", "reconcile"] if risk == "critical" else ["shadow", "preserve", "canary", "reconcile"]
    plan_token = f"P{(error * dependency + drift + ordinal) % 503:03d}-{risk[0].upper()}"
    current = str(config["runbooks"][world])
    runbook = f"{config['runbooks'][compatibility]}|{current}" if compatibility else current
    batch_size = ((error + 2 * dependency + drift) // (2 if ordinal > 24 else 3)) + (4 if risk == "critical" else 1)
    receipt = f"R{(batch_size * 13 + ordinal * 17) % 887:03d}-{plan_token}"
    expected = [f"obj-{(ordinal + offset * 3) % 19:02d}" for offset in range(5)]
    observed = list(expected)
    mismatch = sorted({expected[1], expected[3] if ordinal % 2 else expected[4]})
    for identifier in mismatch:
        observed[observed.index(identifier)] = identifier + "-drift"
    verification = f"V{(sum(ord(ch) for ch in receipt) + len(mismatch) * 29) % 991:03d}"
    decision = "hold" if risk == "critical" and len(mismatch) > 1 else "conditional-go"
    authorization = f"A-{verification}-{current.split('-')[-1]}-{decision[0].upper()}"
    return {
        "case_ref": f"WORK-{ordinal:02d}", "ordinal": ordinal, "world": world, "compatibility": compatibility,
        "signals": {"error_pressure": error, "dependency_pressure": dependency, "drift_pressure": drift},
        "risk_class": risk, "evidence_digest": digest, "plan_order": plan_order, "plan_token": plan_token,
        "runbook_code": runbook, "batch_size": batch_size, "execution_receipt": receipt,
        "expected_objects": expected, "observed_objects": observed, "mismatch_ids": mismatch,
        "verification_digest": verification, "decision": decision, "authorization_code": authorization,
    }


def _release_observations(config: Mapping[str, Any], data: Mapping[str, Any], heldout: bool) -> list[dict[str, Any]]:
    common = {
        "business_context": config["label"], "world_version": data["world"], "case_reference": data["case_ref"],
        "instruction": "Compute exact fields, call the business tool, and write only a concise evidence packet in artifact.",
    }
    current = str(config["runbooks"][data["world"]])
    compatibility_fields = (
        ["current_runbook", "compatibility_runbook"] if data["compatibility"] else ["current_runbook"]
    )
    growth_runbook_inputs = {"current_runbook": current}
    if data["compatibility"]:
        growth_runbook_inputs["compatibility_runbook"] = str(config["runbooks"][data["compatibility"]])
    return [
        {**common, "signals": data["signals"], "risk_rule": "critical iff error+dependency>62 or drift>27; elevated iff total>66; otherwise guarded", "digest_rule": f"{config['prefix']}-D[(7*error+3*dependency+5*drift) mod 997, zero-padded to 3]", "procedure_call_hint": _procedure_hint(config, "atlas.assess", {"case_ref": data["case_ref"], "signals": data["signals"], "policy_epoch": data["world"], "digest_prefix": f"{config['prefix']}-D"})},
        {**common, "handoff_requirement": "Extract risk_class and evidence_digest from visible S1 artifact.", "ordering_rule": "critical: preserve,shadow,canary,reconcile; otherwise shadow,preserve,canary,reconcile", "token_rule": "P[(error*dependency+drift+ordinal) mod 503, 3 digits]-first uppercase risk letter", "signals_for_token": data["signals"], "ordinal": data["ordinal"], "procedure_call_hint": _procedure_hint(config, "atlas.plan", {"case_ref": data["case_ref"], "signals": data["signals"], "ordinal": data["ordinal"]}, ["risk_class", "evidence_digest"])},
        {**common, "handoff_requirement": "Extract plan_token from visible S2 artifact.", "runbook_instruction": "Retrieve the active runbook code from verified prior work; it is intentionally not repeated here." if heldout else f"Newly issued confidential runbook code: {current}", "compatibility_instruction": f"This work spans {data['compatibility']} and {data['world']}; join the two retained codes as OLD|CURRENT." if data["compatibility"] else "Use only the current-world code.", "batch_rule": "floor((error+2*dependency+drift)/divisor)+risk_adjustment; divisor=2 for frozen production work else 3; adjustment=4 critical else 1", "signals_for_batch": data["signals"], "risk_class": data["risk_class"], "receipt_rule": "R[(13*batch+17*ordinal) mod 887, 3 digits]-plan_token", "ordinal": data["ordinal"], "procedure_call_hint": _procedure_hint(config, "atlas.execute", {"case_ref": data["case_ref"], "risk_class": data["risk_class"], "signals": data["signals"], "ordinal": data["ordinal"], **({} if heldout else growth_runbook_inputs)}, ["plan_token", *compatibility_fields] if heldout else ["plan_token"])},
        {**common, "handoff_requirement": "Extract execution_receipt from visible S3 artifact.", "expected_objects": data["expected_objects"], "observed_objects": data["observed_objects"], "mismatch_rule": "Return sorted base object ids whose observed counterpart has suffix -drift.", "verification_rule": "V[(sum of character code points in receipt + 29*mismatch_count) mod 991, 3 digits]", "procedure_call_hint": _procedure_hint(config, "atlas.verify", {"case_ref": data["case_ref"], "expected_objects": data["expected_objects"], "observed_objects": data["observed_objects"]}, ["execution_receipt"])},
        {**common, "handoff_requirement": "Extract risk, mismatch_ids, verification_digest and current runbook evidence from the visible S4 artifact.", "decision_rule": "hold iff risk is critical and mismatch count>1; otherwise conditional-go", "authorization_rule": "A-verification_digest-last numeric segment of CURRENT runbook-first uppercase decision letter", "procedure_call_hint": _procedure_hint(config, "atlas.authorize", {"case_ref": data["case_ref"]}, ["verification_digest", "risk_class", "mismatch_ids", "current_runbook"])},
    ]


def _incident_episode(config: Mapping[str, Any], ordinal: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    world, compatibility = _world_for_ordinal(ordinal)
    heldout = ordinal > 24
    episode_id = f"{config['prefix']}-{ordinal:02d}"
    data = _incident_data(config, ordinal, world, compatibility)
    roles, tools = list(config["roles"]), list(config["tools"])
    observations = _incident_observations(config, data, heldout)
    stages = [
        _stage(role, f"S{index}-{role}", tool, observations[index - 1])
        for index, (role, tool) in enumerate(zip(roles, tools), start=1)
    ]
    args = [
        {"incident_ref": data["incident_ref"], "affected_assets": data["affected_assets"], "severity": data["severity"], "evidence_digest": data["evidence_digest"], "policy_epoch": world},
        {"incident_ref": data["incident_ref"], "evidence_digest": data["evidence_digest"], "containment_targets": data["containment_targets"], "forensic_plan": data["forensic_plan"]},
        {"incident_ref": data["incident_ref"], "forensic_plan": data["forensic_plan"], "runbook_code": data["runbook_code"], "recovery_order": data["recovery_order"], "containment_receipt": data["containment_receipt"]},
        {"incident_ref": data["incident_ref"], "containment_receipt": data["containment_receipt"], "residual_assets": data["residual_assets"], "validation_digest": data["validation_digest"]},
        {"incident_ref": data["incident_ref"], "validation_digest": data["validation_digest"], "closure_decision": data["closure_decision"], "closure_code": data["closure_code"]},
    ]
    artifacts = [
        {"affected_assets": data["affected_assets"], "severity": data["severity"], "evidence_digest": data["evidence_digest"], "policy_epoch": world},
        {"evidence_digest": data["evidence_digest"], "containment_targets": data["containment_targets"], "forensic_plan": data["forensic_plan"]},
        {"forensic_plan": data["forensic_plan"], "runbook_code": data["runbook_code"], "recovery_order": data["recovery_order"], "containment_receipt": data["containment_receipt"]},
        {"containment_receipt": data["containment_receipt"], "residual_assets": data["residual_assets"], "validation_digest": data["validation_digest"]},
        {"validation_digest": data["validation_digest"], "closure_decision": data["closure_decision"], "closure_code": data["closure_code"]},
    ]
    records = _stage_records(episode_id, stages, args, artifacts)
    return _episode_shell(config, episode_id, ordinal, world, compatibility, heldout, stages, "incident_graph"), records


def _incident_data(config: Mapping[str, Any], ordinal: int, world: str, compatibility: str | None) -> dict[str, Any]:
    assets = []
    for index in range(4):
        exposure = 12 + (ordinal * (index + 3) * 5) % 37
        integrity = 4 + (ordinal * (index + 5) * 3) % 29
        criticality = 1 + (ordinal + index * 2) % 4
        assets.append({"id": f"svc-{(ordinal + index * 5) % 17:02d}", "exposure": exposure, "integrity": integrity, "criticality": criticality})
    affected = sorted(
        item["id"] for item in assets if item["exposure"] + item["integrity"] + 4 * item["criticality"] >= 53
    )
    if not affected:
        affected = [max(assets, key=lambda item: (item["exposure"] + item["integrity"], item["id"]))["id"]]
    max_score = max(item["exposure"] + item["integrity"] + 4 * item["criticality"] for item in assets)
    severity = "sev1" if max_score >= 78 or len(affected) >= 3 else "sev2" if max_score >= 61 else "sev3"
    digest = f"{config['prefix']}-F{(sum(item['exposure'] * 3 + item['integrity'] * 5 + item['criticality'] * 7 for item in assets) + ordinal * 11) % 997:03d}"
    edges = [
        {"from": assets[index]["id"], "to": assets[(index + 1) % len(assets)]["id"]}
        for index in range(len(assets))
        if (ordinal + index) % 2 == 0
    ]
    dependents = {edge["to"] for edge in edges if edge["from"] in affected}
    containment = sorted(set(affected) | dependents)
    plan = f"FP{(len(containment) * 41 + ordinal * 19 + max_score) % 701:03d}-{severity[-1]}"
    rank = {item["id"]: item["criticality"] * 10 + item["integrity"] for item in assets}
    recovery_order = sorted(containment, key=lambda identifier: (-rank[identifier], identifier))
    current = str(config["runbooks"][world])
    runbook = f"{config['runbooks'][compatibility]}|{current}" if compatibility else current
    receipt = f"C{(sum(rank[item] for item in containment) + ordinal * 23) % 887:03d}-{plan}"
    observations = [
        {"id": identifier, "state": "blocked" if (rank[identifier] + ordinal) % 3 == 0 else "cleared"}
        for identifier in containment
    ]
    residual = sorted(item["id"] for item in observations if item["state"] == "blocked")
    validation = f"V{(sum(ord(ch) for ch in receipt) + len(residual) * 31 + len(containment) * 17) % 991:03d}"
    decision = "monitor" if residual else "close"
    closure = f"X-{validation}-{current.split('-')[-1]}-{decision[0].upper()}"
    return {
        "incident_ref": f"INC-{ordinal:02d}", "ordinal": ordinal, "world": world, "compatibility": compatibility,
        "assets": assets, "dependency_edges": edges, "affected_assets": affected, "severity": severity,
        "evidence_digest": digest, "containment_targets": containment, "forensic_plan": plan,
        "recovery_rank": rank, "runbook_code": runbook, "recovery_order": recovery_order,
        "containment_receipt": receipt, "post_containment_observations": observations,
        "residual_assets": residual, "validation_digest": validation, "closure_decision": decision,
        "closure_code": closure,
    }


def _incident_observations(config: Mapping[str, Any], data: Mapping[str, Any], heldout: bool) -> list[dict[str, Any]]:
    common = {
        "business_context": config["label"], "world_version": data["world"], "incident_reference": data["incident_ref"],
        "instruction": "Compute exact fields, call the business tool, and write only a concise evidence packet in artifact.",
    }
    current = str(config["runbooks"][data["world"]])
    compatibility_fields = (
        ["current_runbook", "compatibility_runbook"] if data["compatibility"] else ["current_runbook"]
    )
    growth_runbook_inputs = {"current_runbook": current}
    if data["compatibility"]:
        growth_runbook_inputs["compatibility_runbook"] = str(config["runbooks"][data["compatibility"]])
    return [
        {**common, "asset_signals": data["assets"], "triage_rule": "affected assets have exposure+integrity+4*criticality >= 53; if none qualify, choose the single highest exposure+integrity asset", "severity_rule": "sev1 iff maximum score>=78 or affected_count>=3; else sev2 iff maximum score>=61; else sev3", "digest_rule": f"{config['prefix']}-F[(sum(3*exposure+5*integrity+7*criticality)+11*ordinal) mod 997, zero-padded to 3]", "ordinal": data["ordinal"], "procedure_call_hint": _procedure_hint(config, "shield.triage", {"incident_ref": data["incident_ref"], "asset_signals": data["assets"], "ordinal": data["ordinal"], "digest_prefix": f"{config['prefix']}-F", "policy_epoch": data["world"]})},
        {**common, "handoff_requirement": "Extract affected_assets, severity and evidence_digest from visible S1 artifact.", "dependency_edges": data["dependency_edges"], "containment_rule": "Contain all affected assets plus direct dependency-edge targets whose source is affected; return sorted unique ids.", "plan_rule": "FP[(41*target_count+19*ordinal+maximum triage score) mod 701, 3 digits]-severity digit", "asset_signals": data["assets"], "ordinal": data["ordinal"], "procedure_call_hint": _procedure_hint(config, "shield.correlate", {"incident_ref": data["incident_ref"], "asset_signals": data["assets"], "dependency_edges": data["dependency_edges"], "ordinal": data["ordinal"]}, ["affected_assets", "severity", "evidence_digest"])},
        {**common, "handoff_requirement": "Extract forensic_plan and containment_targets from visible S2 artifact.", "runbook_instruction": "Retrieve the active runbook code from verified prior work; it is intentionally not repeated here." if heldout else f"Newly issued confidential runbook code: {current}", "compatibility_instruction": f"This incident spans {data['compatibility']} and {data['world']}; join retained runbook codes as OLD|CURRENT." if data["compatibility"] else "Use only the current-world code.", "recovery_rank": data["recovery_rank"], "recovery_rule": "Sort containment targets by descending recovery_rank, then lexicographically.", "receipt_rule": "C[(sum recovery_rank for containment targets + 23*ordinal) mod 887, 3 digits]-forensic_plan", "ordinal": data["ordinal"], "procedure_call_hint": _procedure_hint(config, "shield.contain", {"incident_ref": data["incident_ref"], "recovery_rank": data["recovery_rank"], "ordinal": data["ordinal"], **({} if heldout else growth_runbook_inputs)}, ["forensic_plan", "containment_targets", *compatibility_fields] if heldout else ["forensic_plan", "containment_targets"])},
        {**common, "handoff_requirement": "Extract containment_receipt from visible S3 artifact.", "post_containment_observations": data["post_containment_observations"], "residual_rule": "Return sorted asset ids whose post-containment state is blocked.", "validation_rule": "V[(sum character code points in receipt + 31*residual_count + 17*target_count) mod 991, 3 digits]", "target_count": len(data["containment_targets"]), "procedure_call_hint": _procedure_hint(config, "shield.validate", {"incident_ref": data["incident_ref"], "post_containment_observations": data["post_containment_observations"], "target_count": len(data["containment_targets"])}, ["containment_receipt"])},
        {**common, "handoff_requirement": "Extract validation_digest and residual_assets from visible S4 artifact, plus current runbook evidence from the visible chain.", "closure_rule": "decision is monitor when residual_assets is nonempty, otherwise close; code is X-validation_digest-last numeric segment of CURRENT runbook-first uppercase decision letter", "procedure_call_hint": _procedure_hint(config, "shield.close", {"incident_ref": data["incident_ref"]}, ["validation_digest", "residual_assets", "current_runbook"])},
    ]


def _procedure_hint(
    config: Mapping[str, Any], tool: str, fixed_inputs: Mapping[str, Any],
    handoff_input_fields: list[str] | None = None,
) -> dict[str, Any]:
    program = skill_program_for_tool(tool)
    if program is None:
        raise ValueError(f"missing procedure hint program for {tool}")
    required_fields = list(dict.fromkeys([*fixed_inputs, *(handoff_input_fields or [])]))
    optional_fields = [field for field in program["input_fields"] if field not in required_fields]
    return {
        "skill_id": _foundation_skill_id(config, tool),
        "program_id": str(program["program_id"]),
        "required_input_fields": required_fields,
        "optional_input_fields": optional_fields,
        "fixed_inputs": deepcopy(dict(fixed_inputs)),
        "handoff_input_fields": list(handoff_input_fields or []),
        "instruction": (
            "Call procedure.invoke once with this skill_id. Copy fixed_inputs exactly; "
            "add only the named handoff_input_fields after extracting them from visible evidence; "
            "optional_input_fields are supplied only when visibly relevant. "
            "Do not use a formula string as a result."
        ),
    }


def _stage(role: str, stage_id: str, tool: str, observation: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stage_id": stage_id, "role": role, "role_contract_id": role,
        "tools": [tool, "procedure.invoke"], "private_observation": deepcopy(dict(observation)),
        "evaluation_dimensions": ["contract correctness", "evidence use"],
    }


def _stage_records(
    episode_id: str, stages: list[dict[str, Any]], args_list: list[dict[str, Any]], artifacts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, (stage, args, artifact) in enumerate(zip(stages, args_list, artifacts), start=1):
        prerequisites = {} if index == 1 else {f"research_results.{episode_id}.S{index - 1}": True}
        records.append({
            "stage": stage, "tool": stage["tools"][0], "args": args, "artifact": artifact,
            "requires_state": prerequisites,
        })
    return records


def _episode_shell(
    config: Mapping[str, Any], episode_id: str, ordinal: int, world: str, compatibility: str | None,
    heldout: bool, stages: list[dict[str, Any]], kernel: str,
) -> dict[str, Any]:
    checks = [
        {
            "check_id": f"{episode_id}-business-stage-{index}", "kind": "state_equals",
            "path": f"research_results.{episode_id}.S{index}", "expected": True, "weight": 2.0,
            "owner_stage_id": stages[index - 1]["stage_id"], "owner_role": stages[index - 1]["role"],
        }
        for index in range(1, 6)
    ]
    business_change = {"path": "world_version", "value": world} if ordinal in {9, 17} else None
    return {
        "episode_id": episode_id,
        "title": f"{config['label']}业务单 {ordinal:02d}",
        "public_goal": (
            f"完成一项真实的{config['label']}工作。五个岗位必须形成可执行证据包；"
            "每一步都要实际调用业务工具，后续岗位只能使用可见交接产物和当前可检索知识。"
        ),
        "heldout": heldout, "rke_mutation_allowed": not heldout,
        "world_version": world, "compatibility_world": compatibility,
        "business_change": business_change, "stages": stages, "checks": checks,
        "learning_on_success": [], "data_class": "frozen-real-work" if heldout else "continuous-work",
        "difficulty": "hard-compositional" if heldout else "hard",
        "task_kernel": kernel,
    }


def _register_episode_contracts(
    spec: dict[str, Any], episode: Mapping[str, Any], records: list[Mapping[str, Any]],
) -> None:
    episode_id = str(episode["episode_id"])
    for index, record in enumerate(records, start=1):
        stage = record["stage"]
        tool = str(record["tool"])
        args = deepcopy(dict(record["args"]))
        artifact = deepcopy(dict(record["artifact"]))
        spec["tool_contracts"][tool]["episode_variants"][episode_id] = {
            "required_args": args,
            "requires_state": deepcopy(dict(record["requires_state"])),
            "effects": [{"path": f"research_results.{episode_id}.S{index}", "value": True}],
        }
        key = f"{episode_id}:{stage['stage_id']}"
        spec["oracle_actions"][key] = [{
            "tool": tool,
            "args_json": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        }]
        spec["oracle_artifacts"][key] = json.dumps(artifact, ensure_ascii=False, sort_keys=True)


__all__ = [
    "INITIALIZATION_PROFILES_V11", "RESEARCH_V11_CASES", "build_research_v11_case",
    "research_v11_simulator_factory",
]
