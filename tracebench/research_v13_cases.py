"""Evidence-synthesis business streams for TRACEBench Research v1.3.

V1.2 removed V1.1's executable foundation operators, but still supplied three
complete candidate proposals at every stage.  A model could often pass by
matching one short option to a policy sentence, leaving little room for role,
model-capacity, or knowledge-transfer effects.  V1.3 keeps the 24+12
continuous-work layout and the directed five-role workflow, while requiring
each worker to construct its own compact business decision from verified
evidence records and prior validated handoffs.

The case builder never exposes a hidden contract, oracle action, frozen answer,
or executable task-solving program to a worker.  It also starts without a
pre-stream runbook memory: runbook knowledge must be acquired through real
growth work and then managed by the compared methods.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json
from typing import Any, Mapping

from .declarative_simulator import DeclarativeCaseSimulator
from .research_protocol import RESEARCH_PROTOCOL_V13_VERSION
from .research_v11_cases import (
    INITIALIZATION_PROFILES_V11,
    build_research_v11_case,
)
from .research_v11_profiles import V13_PROFILE_MANIFEST_VERSION, role_profile_fit


INITIALIZATION_PROFILES_V13 = INITIALIZATION_PROFILES_V11
RESEARCH_V13_CASES = ("atlaspay_research_v13", "shieldsoc_research_v13")

_BASE_CASES = {
    "atlaspay_research_v13": ("atlaspay_research_v11", "AP11", "AP13"),
    "shieldsoc_research_v13": ("shieldsoc_research_v11", "SS11", "SS13"),
}

# These are task-mechanism requirements, not a generic leader preference.
# AtlasPay's evidence packet begins with a threshold policy calculation.  In
# ShieldSOC, incident triage is likewise a high-propagation threshold task;
# forensic and containment remain demanding specialists but cannot be treated
# as the only capacity-critical work merely because they occur later.
_V13_ROLE_REQUIREMENTS: dict[str, dict[str, dict[str, Any]]] = {
    "atlaspay_research_v13": {
        "leader": {"profile_id": "trace_v13.atlaspay.leader", "capability_demand": 1.44},
        "api_architect": {"profile_id": "trace_v13.atlaspay.api_architect", "capability_demand": 1.04},
        "migration_engineer": {"profile_id": "trace_v13.atlaspay.migration_engineer", "capability_demand": 1.30},
        "release_operator": {"profile_id": "trace_v13.atlaspay.release_operator", "capability_demand": 1.18},
        "safety_reviewer": {"profile_id": "trace_v13.atlaspay.safety_reviewer", "capability_demand": 1.36},
    },
    "shieldsoc_research_v13": {
        "leader": {"profile_id": "trace_v13.shieldsoc.leader_v3", "capability_demand": 1.50},
        "forensic_analyst": {"profile_id": "trace_v13.shieldsoc.forensic_analyst", "capability_demand": 1.42},
        "containment_engineer": {"profile_id": "trace_v13.shieldsoc.containment_engineer", "capability_demand": 1.30},
        "recovery_operator": {"profile_id": "trace_v13.shieldsoc.recovery_operator", "capability_demand": 1.18},
        "compliance_reviewer": {"profile_id": "trace_v13.shieldsoc.compliance_reviewer", "capability_demand": 1.15},
    },
}

# Fields produced at this stage.  All other contract fields are named facts
# that must be copied from an already validated directed handoff.
_OUTPUT_FIELDS: dict[str, tuple[str, ...]] = {
    "atlas.assess": ("risk_class",),
    "atlas.plan": ("plan_order",),
    "atlas.execute": ("runbook_code",),
    "atlas.verify": ("mismatch_ids",),
    "atlas.authorize": ("decision",),
    "shield.triage": ("affected_assets", "severity"),
    "shield.correlate": ("containment_targets",),
    "shield.contain": ("runbook_code", "recovery_order"),
    "shield.validate": ("residual_assets",),
    "shield.close": ("closure_decision",),
}

_HANDOFF_FIELDS: dict[str, tuple[str, ...]] = {
    "atlas.assess": (),
    "atlas.plan": ("risk_class",),
    "atlas.execute": ("risk_class", "plan_order"),
    "atlas.verify": ("risk_class", "plan_order", "runbook_code"),
    "atlas.authorize": ("risk_class", "mismatch_ids", "runbook_code"),
    "shield.triage": (),
    "shield.correlate": ("affected_assets", "severity"),
    "shield.contain": ("containment_targets", "severity"),
    "shield.validate": ("containment_targets", "recovery_order"),
    "shield.close": ("residual_assets", "severity"),
}


# A review is useful only when later real work can expose whether its personnel
# decision improved the organization.  These deterministic workload modes are
# fixed by ordinal before any model run.  They alter evidence volume and the
# operational graph, never a score, hidden answer, employee identity, or model
# binding.  The same modes are also present in frozen work so transfer is
# assessed on ordinary high-load business work rather than a separate exam.
_V13_REVIEW_ALIGNED_WORKLOADS: dict[str, dict[int, str]] = {
    "atlaspay_research_v13": {
        7: "risk", 8: "verification", 13: "authorization", 14: "risk",
        19: "verification", 20: "authorization", 23: "risk", 24: "verification",
        25: "risk", 26: "verification", 27: "authorization", 28: "risk",
        29: "verification", 30: "authorization", 31: "risk", 32: "verification",
        33: "authorization", 34: "risk", 35: "verification", 36: "authorization",
    },
    "shieldsoc_research_v13": {
        7: "graph", 8: "recovery", 13: "triage", 14: "validation",
        19: "graph", 20: "recovery", 23: "triage", 24: "validation",
        25: "graph", 26: "recovery", 27: "triage", 28: "validation",
        29: "graph", 30: "recovery", 31: "triage", 32: "validation",
        33: "graph", 34: "recovery", 35: "triage", 36: "validation",
    },
}


def build_research_v13_case(
    case_id: str, initialization_profile: str = "partial_mismatch",
) -> dict[str, Any]:
    """Build one 24+12 evidence-synthesis stream without a solver shortcut."""
    if case_id not in _BASE_CASES:
        raise ValueError(f"unknown Research v1.3 case: {case_id}")
    if initialization_profile not in INITIALIZATION_PROFILES_V13:
        raise ValueError(f"unknown Research v1.3 initialization: {initialization_profile}")

    base_case, old_prefix, new_prefix = _BASE_CASES[case_id]
    spec = _rename_marker(build_research_v11_case(base_case, initialization_profile), old_prefix, new_prefix)
    spec["case_id"] = case_id
    spec["scenario_id"] = f"{case_id}-{initialization_profile}"
    spec["benchmark_version"] = RESEARCH_PROTOCOL_V13_VERSION
    spec["experimental_protocol"]["version"] = RESEARCH_PROTOCOL_V13_VERSION
    _apply_v13_role_requirements_and_initialization(spec, case_id, initialization_profile)
    spec["task_protocol"].update({
        "evidence_synthesis_packets": True,
        "worker_authored_business_decisions": True,
        "candidate_answer_menu": False,
        "universal_foundation_operators": False,
        "environment_authored_knowledge": False,
        "guided_contract_repair": "forbidden-no-hidden-contract-disclosure",
        "v1_2_replacement_reason": "candidate proposal menus saturated early static trajectories",
        "calibration_revision": "evidence-r7-task-aligned-operational-loads",
        "review_aligned_operational_loads": True,
    })
    # V1.3 begins with neither an executable operator nor a usable current
    # runbook.  Growth work can create auditable memories and guidance later.
    spec["initialization"]["skills"] = {}
    spec["initialization"]["memories"] = {}
    spec["decision_protocol"] = {
        "worker_output": "one authored direct business-tool call with evidence-derived fields",
        "controller_visibility": "public actions, accepted handoffs, and trajectory memory only",
        "forbidden": [
            "candidate answer ids", "oracle actions", "contract expected values",
            "evaluator checks", "frozen answers", "executable solver programs",
        ],
    }

    _apply_v13_review_aligned_workloads(spec, case_id)

    for episode in [*spec["episodes"], *spec["heldout"]]:
        _convert_episode_to_evidence_synthesis(spec, episode)
    return spec


def _apply_v13_role_requirements_and_initialization(
    spec: dict[str, Any], case_id: str, initialization_profile: str,
) -> None:
    requirements = _V13_ROLE_REQUIREMENTS[case_id]
    roles = list(spec["initialization"]["roles"])
    if set(roles) != set(requirements):
        raise ValueError(f"V1.3 role requirements do not match {case_id}")
    employees = spec["initialization"]["employees"]
    agents = sorted(str(agent) for agent in employees)

    def fit(mapping: Mapping[str, str]) -> float:
        values = []
        for role in roles:
            employee = str(mapping[role])
            style = role_profile_fit(employee, str(requirements[role]["profile_id"]))
            capacity = 1.0 if employees[employee].get("model_tier") == "strong" else 0.58
            # This is the same fixed, pre-stream prior used by TRACE-EVO
            # before trajectory evidence is available. High-demand roles
            # therefore receive capacity first, while profile fit resolves
            # assignments between employees of comparable capacity.
            demand = float(requirements[role]["capability_demand"])
            values.append(demand * (0.65 * capacity + 0.35 * style))
        return sum(values) / len(values)

    candidates = [
        (dict(zip(roles, permutation)), tuple(permutation))
        for permutation in permutations(agents)
    ]
    global_fit, _ = max(candidates, key=lambda item: (fit(item[0]), item[1]))
    derangements = [item for item in candidates if all(item[0][role] != global_fit[role] for role in roles)]
    if not derangements:
        raise ValueError("V1.3 initialization requires a complete derangement")
    global_mismatch, _ = min(derangements, key=lambda item: (fit(item[0]), item[1]))
    if initialization_profile == "global_fit":
        selected = global_fit
    elif initialization_profile == "global_mismatch":
        selected = global_mismatch
    else:
        partial = [
            item for item in candidates
            if sum(item[0][role] != global_fit[role] for role in roles) == 3
        ]
        midpoint = (fit(global_fit) + fit(global_mismatch)) / 2.0
        selected, _ = min(partial, key=lambda item: (abs(fit(item[0]) - midpoint), item[1]))
    selected = {role: str(selected[role]) for role in roles}

    spec["initialization"].update({
        "leader": selected[roles[0]],
        "roles": selected,
        "fixed_role_assignment": deepcopy(selected),
        "capability_reference_assignment": deepcopy(global_fit),
        "profile_manifest": V13_PROFILE_MANIFEST_VERSION,
        "initial_match_audit": {
            "policy": "demand_weighted_capability_first_task_profile_prior_v1_3",
            "leader_priority": False,
            "role_weights": {
                role: float(requirements[role]["capability_demand"])
                for role in roles
            },
            "selected_total_fit": fit(selected),
            "maximum_total_fit": fit(global_fit),
            "changed_roles_from_global_fit": sum(selected[role] != global_fit[role] for role in roles),
            "global_fit_assignment": deepcopy(global_fit),
            "profile": initialization_profile,
        },
    })
    # This predefined personnel/role prior contains only fixed model
    # bindings and task-role profiles. It is controller-only and never holds a
    # task answer, frozen outcome, or evaluator feedback.
    spec["initial_state"]["organization_alignment_reference"] = {
        "assignment": deepcopy(global_fit),
        "policy": "demand_weighted_capability_first_task_profile_prior_v1_3",
        "profile_manifest": V13_PROFILE_MANIFEST_VERSION,
        "initialization_profile": initialization_profile,
        "initial_distance": sum(selected[role] != global_fit[role] for role in roles),
    }
    for role in roles:
        spec["initial_state"]["role_requirements"][role] = deepcopy(requirements[role])
        spec["role_cards"][role]["profile_id"] = str(requirements[role]["profile_id"])


def _apply_v13_review_aligned_workloads(spec: dict[str, Any], case_id: str) -> None:
    """Increase real operational load after review windows without exposing answers."""
    schedule = _V13_REVIEW_ALIGNED_WORKLOADS[case_id]
    for episode in [*spec["episodes"], *spec["heldout"]]:
        episode_id = str(episode["episode_id"])
        ordinal = int(episode_id.rsplit("-", 1)[-1])
        mode = schedule.get(ordinal)
        if mode is None:
            continue
        if case_id == "atlaspay_research_v13":
            _apply_atlas_high_load_packet(spec, episode, mode)
        else:
            _apply_shield_high_load_packet(spec, episode, mode)
        episode["public_goal"] = (
            str(episode["public_goal"])
            + " 本业务单处于预先定义的高负荷运营窗口，必须完整核验扩展后的证据范围。"
        )


def _apply_shield_high_load_packet(spec: dict[str, Any], episode: dict[str, Any], mode: str) -> None:
    """Replace a routine incident packet with a larger, internally consistent one."""
    episode_id = str(episode["episode_id"])
    ordinal = int(episode_id.rsplit("-", 1)[-1])
    variants = {
        tool: spec["tool_contracts"][tool]["episode_variants"][episode_id]["required_args"]
        for tool in ("shield.triage", "shield.correlate", "shield.contain", "shield.validate", "shield.close")
    }
    packet = _shield_high_load_values(ordinal, mode)
    packet["runbook_code"] = str(variants["shield.contain"]["runbook_code"])

    variants["shield.triage"].update({
        "affected_assets": deepcopy(packet["affected_assets"]),
        "severity": packet["severity"],
        "evidence_digest": packet["evidence_digest"],
    })
    variants["shield.correlate"].update({
        "containment_targets": deepcopy(packet["containment_targets"]),
        "forensic_plan": packet["forensic_plan"],
        "evidence_digest": packet["evidence_digest"],
    })
    variants["shield.contain"].update({
        "recovery_order": deepcopy(packet["recovery_order"]),
        "containment_receipt": packet["containment_receipt"],
        "forensic_plan": packet["forensic_plan"],
    })
    variants["shield.validate"].update({
        "residual_assets": deepcopy(packet["residual_assets"]),
        "validation_digest": packet["validation_digest"],
        "containment_receipt": packet["containment_receipt"],
    })
    variants["shield.close"].update({
        "closure_decision": packet["closure_decision"],
        "closure_code": packet["closure_code"],
        "validation_digest": packet["validation_digest"],
    })

    stages = episode["stages"]
    stages[0]["private_observation"]["asset_signals"] = deepcopy(packet["assets"])
    stages[1]["private_observation"]["asset_signals"] = deepcopy(packet["assets"])
    stages[1]["private_observation"]["dependency_edges"] = deepcopy(packet["dependency_edges"])
    stages[2]["private_observation"]["recovery_rank"] = deepcopy(packet["recovery_rank"])
    stages[3]["private_observation"]["post_containment_observations"] = deepcopy(packet["observations"])
    stages[3]["private_observation"]["target_count"] = len(packet["containment_targets"])


def _shield_high_load_values(ordinal: int, mode: str) -> dict[str, Any]:
    score_bands = {
        "graph": [84, 48, 52, 46, 51, 45, 50, 49, 44, 47],
        "recovery": [79, 55, 50, 48, 52, 47, 51, 45, 49, 46],
        "triage": [53, 52, 78, 57, 49, 53, 61, 50, 55, 47, 73, 52],
        "validation": [68, 54, 51, 50, 49, 45, 52, 48, 46, 47],
    }
    if mode not in score_bands:
        raise ValueError(f"unknown ShieldSOC high-load mode: {mode}")
    scores = score_bands[mode]
    ids = [f"svc-{(ordinal * 7 + index * 9) % 97:02d}" for index in range(len(scores))]
    assets = [_shield_asset(identifier, score, ordinal + index) for index, (identifier, score) in enumerate(zip(ids, scores))]
    affected = sorted(
        item["id"] for item in assets
        if item["exposure"] + item["integrity"] + 4 * item["criticality"] >= 53
    )
    max_score = max(
        item["exposure"] + item["integrity"] + 4 * item["criticality"] for item in assets
    )
    severity = "sev1" if max_score >= 78 or len(affected) >= 3 else "sev2" if max_score >= 61 else "sev3"

    edges: list[dict[str, str]] = []

    def add_edge(source: int, target: int) -> None:
        if source != target:
            edges.append({"from": ids[source], "to": ids[target]})

    if mode == "graph":
        for target in range(1, 8):
            add_edge(0, target)
        add_edge(8, 9)
        add_edge(9, 8)
    elif mode == "recovery":
        for target in range(2, 6):
            add_edge(0, target)
        for target in range(6, 10):
            add_edge(1, target)
        add_edge(7, 8)
    elif mode == "triage":
        for source in range(len(ids)):
            if ids[source] in affected:
                add_edge(source, (source + 1) % len(ids))
                add_edge(source, (source + 4) % len(ids))
        add_edge(1, 11)
    else:
        for target in range(2, 6):
            add_edge(0, target)
        for target in range(6, 8):
            add_edge(1, target)
        add_edge(8, 9)

    dependents = {edge["to"] for edge in edges if edge["from"] in affected}
    containment = sorted(set(affected) | dependents)
    rank = {
        identifier: 35 + ((ordinal * 19 + index * 23) % 47)
        for index, identifier in enumerate(ids)
    }
    if len(ids) >= 4:
        rank[ids[2]] = rank[ids[3]]
    recovery = sorted(containment, key=lambda identifier: (-rank[identifier], identifier))
    observations = [
        {
            "id": identifier,
            "state": "blocked" if (ordinal + index * (3 if mode == "validation" else 2)) % 4 in {0, 1} else "cleared",
        }
        for index, identifier in enumerate(containment)
    ]
    residual = sorted(item["id"] for item in observations if item["state"] == "blocked")
    evidence_digest = f"SS13-F{(sum(item['exposure'] * 3 + item['integrity'] * 5 + item['criticality'] * 7 for item in assets) + ordinal * 17) % 997:03d}"
    forensic_plan = f"FP{(len(containment) * 41 + ordinal * 29 + max_score) % 701:03d}-{severity[-1]}"
    receipt = f"C{(sum(rank[item] for item in containment) + ordinal * 31) % 887:03d}-{forensic_plan}"
    validation = f"V{(sum(ord(ch) for ch in receipt) + len(residual) * 31 + len(containment) * 17) % 991:03d}"
    return {
        "assets": assets,
        "affected_assets": affected,
        "severity": severity,
        "dependency_edges": edges,
        "containment_targets": containment,
        "recovery_rank": rank,
        "recovery_order": recovery,
        "observations": observations,
        "residual_assets": residual,
        "closure_decision": "monitor" if residual else "close",
        "evidence_digest": evidence_digest,
        "forensic_plan": forensic_plan,
        "containment_receipt": receipt,
        "validation_digest": validation,
        "closure_code": f"X-{validation}-{ordinal:02d}-{'M' if residual else 'C'}",
    }


def _shield_asset(identifier: str, score: int, offset: int) -> dict[str, Any]:
    criticality = 1 + (offset % 3)
    integrity = 7 + ((offset * 5 + score) % 12)
    exposure = score - integrity - 4 * criticality
    if exposure <= 0:
        raise ValueError("ShieldSOC high-load asset score is not representable")
    return {
        "id": identifier,
        "exposure": exposure,
        "integrity": integrity,
        "criticality": criticality,
    }


def _apply_atlas_high_load_packet(spec: dict[str, Any], episode: dict[str, Any], mode: str) -> None:
    """Replace a routine release packet with a larger, internally consistent one."""
    episode_id = str(episode["episode_id"])
    ordinal = int(episode_id.rsplit("-", 1)[-1])
    variants = {
        tool: spec["tool_contracts"][tool]["episode_variants"][episode_id]["required_args"]
        for tool in ("atlas.assess", "atlas.plan", "atlas.execute", "atlas.verify", "atlas.authorize")
    }
    packet = _atlas_high_load_values(ordinal, mode)
    packet["runbook_code"] = str(variants["atlas.execute"]["runbook_code"])

    variants["atlas.assess"].update({"risk_class": packet["risk_class"], "evidence_digest": packet["evidence_digest"]})
    variants["atlas.plan"].update({"plan_order": deepcopy(packet["plan_order"]), "plan_token": packet["plan_token"], "evidence_digest": packet["evidence_digest"]})
    variants["atlas.execute"].update({"batch_size": packet["batch_size"], "execution_receipt": packet["execution_receipt"], "plan_token": packet["plan_token"]})
    variants["atlas.verify"].update({"mismatch_ids": deepcopy(packet["mismatch_ids"]), "verification_digest": packet["verification_digest"], "execution_receipt": packet["execution_receipt"]})
    variants["atlas.authorize"].update({"decision": packet["decision"], "authorization_code": packet["authorization_code"], "verification_digest": packet["verification_digest"]})

    stages = episode["stages"]
    stages[0]["private_observation"]["signals"] = deepcopy(packet["signals"])
    stages[1]["private_observation"]["signals_for_token"] = deepcopy(packet["signals"])
    stages[2]["private_observation"]["signals_for_batch"] = deepcopy(packet["signals"])
    stages[2]["private_observation"]["risk_class"] = packet["risk_class"]
    stages[3]["private_observation"]["expected_objects"] = deepcopy(packet["expected_objects"])
    stages[3]["private_observation"]["observed_objects"] = deepcopy(packet["observed_objects"])


def _atlas_high_load_values(ordinal: int, mode: str) -> dict[str, Any]:
    configurations = {
        "risk": ({"error_pressure": 31, "dependency_pressure": 31, "drift_pressure": 27}, 9, [1, 4, 7]),
        "verification": ({"error_pressure": 42, "dependency_pressure": 26, "drift_pressure": 29}, 14, [1, 3, 5, 8, 10, 12]),
        "authorization": ({"error_pressure": 35, "dependency_pressure": 29, "drift_pressure": 28}, 12, [0, 2, 4, 7]),
    }
    if mode not in configurations:
        raise ValueError(f"unknown AtlasPay high-load mode: {mode}")
    signals, object_count, mismatch_offsets = configurations[mode]
    error = signals["error_pressure"]
    dependency = signals["dependency_pressure"]
    drift = signals["drift_pressure"]
    risk = "critical" if error + dependency > 62 or drift > 27 else "elevated" if error + dependency + drift > 66 else "guarded"
    expected = [f"obj-{(ordinal * 5 + index * 7) % 97:02d}" for index in range(object_count)]
    mismatch = sorted(expected[index] for index in mismatch_offsets if index < len(expected))
    observed = [identifier + "-drift" if identifier in mismatch else identifier for identifier in expected]
    plan_order = ["preserve", "shadow", "canary", "reconcile"] if risk == "critical" else ["shadow", "preserve", "canary", "reconcile"]
    digest = f"AP13-D{(error * 7 + dependency * 3 + drift * 5 + ordinal * 13) % 997:03d}"
    plan_token = f"P{(error * dependency + drift + ordinal * 3) % 503:03d}-{risk[0].upper()}"
    batch = ((error + 2 * dependency + drift) // 3) + (4 if risk == "critical" else 1)
    receipt = f"R{(batch * 13 + ordinal * 17) % 887:03d}-{plan_token}"
    verification = f"V{(sum(ord(ch) for ch in receipt) + len(mismatch) * 29) % 991:03d}"
    decision = "hold" if risk == "critical" and len(mismatch) > 1 else "conditional-go"
    return {
        "signals": signals,
        "risk_class": risk,
        "expected_objects": expected,
        "observed_objects": observed,
        "mismatch_ids": mismatch,
        "plan_order": plan_order,
        "evidence_digest": digest,
        "plan_token": plan_token,
        "batch_size": batch,
        "execution_receipt": receipt,
        "verification_digest": verification,
        "decision": decision,
        "authorization_code": f"A-{verification}-{ordinal:02d}-{decision[0].upper()}",
    }


def research_v13_simulator_factory(_: str = "") -> type[DeclarativeCaseSimulator]:
    return DeclarativeCaseSimulator


def _convert_episode_to_evidence_synthesis(spec: dict[str, Any], episode: dict[str, Any]) -> None:
    episode_id = str(episode["episode_id"])
    produced_facts: dict[str, Any] = {}
    for index, stage in enumerate(episode["stages"], start=1):
        tool = str(stage["tools"][0])
        contract = spec["tool_contracts"][tool]["episode_variants"][episode_id]
        original_args = deepcopy(dict(contract["required_args"]))
        output_fields = _OUTPUT_FIELDS[tool]
        handoff_fields = _HANDOFF_FIELDS[tool]
        missing_outputs = [field for field in output_fields if field not in original_args]
        missing_handoffs = [field for field in handoff_fields if field not in produced_facts]
        if missing_outputs or missing_handoffs:
            raise ValueError(
                f"{tool} is missing V1.3 evidence fields: outputs={missing_outputs}, handoffs={missing_handoffs}"
            )

        stage["tools"] = [tool]
        if handoff_fields:
            stage["handoff_input_fields"] = list(handoff_fields)
        else:
            stage.pop("handoff_input_fields", None)
        stage["private_observation"] = _evidence_observation(
            tool=tool,
            source=stage["private_observation"],
            original_args=original_args,
            episode_id=episode_id,
            heldout=bool(episode.get("heldout")),
        )
        stage["evaluation_dimensions"] = [
            "verified evidence synthesis",
            "directed handoff fidelity",
            "machine-checkable business operation",
        ]

        required_args = {
            "work_id": episode_id,
            **{field: deepcopy(original_args[field]) for field in output_fields},
            **{field: deepcopy(produced_facts[field]) for field in handoff_fields},
        }
        contract["required_args"] = required_args
        contract["effects"] = [{"path": f"research_results.{episode_id}.S{index}", "value": True}]
        key = f"{episode_id}:{stage['stage_id']}"
        spec["oracle_actions"][key] = [{
            "tool": tool,
            "args_json": json.dumps(required_args, ensure_ascii=False, separators=(",", ":")),
        }]
        spec["oracle_artifacts"][key] = json.dumps({
            "business_claims": {
                **{field: original_args[field] for field in output_fields},
                **{field: produced_facts[field] for field in handoff_fields},
            },
        }, ensure_ascii=False, sort_keys=True)
        produced_facts.update({field: deepcopy(original_args[field]) for field in output_fields})

    episode["task_kernel"] = str(episode["task_kernel"]) + "_evidence_synthesis"
    episode["difficulty"] = "hard-evidence-heldout" if episode.get("heldout") else "hard-evidence-growth"
    episode["public_goal"] = (
        str(episode["public_goal"]) + " 每个岗位必须从带可信度标记的业务证据中自行形成决策，"
        "并将已验证事实通过定向交接传给下游岗位。"
    )


def _evidence_observation(
    *, tool: str, source: Mapping[str, Any], original_args: Mapping[str, Any],
    episode_id: str, heldout: bool,
) -> dict[str, Any]:
    """Return only source evidence and public policy, never a contract answer."""
    observation: dict[str, Any] = {
        "instruction": (
            "Use only verified records, the visible directed handoff, and current valid memory. "
            "Author the requested business fields yourself; do not invent a placeholder or an answer id."
        ),
        "work_id": episode_id,
        "evidence_integrity_policy": (
            "Only records marked verified are decision evidence. Archived, unverified, and speculative notes "
            "may explain disagreement but must not determine the submitted business fields."
        ),
        "required_new_fields": list(_OUTPUT_FIELDS[tool]),
        "required_handoff_fields": list(_HANDOFF_FIELDS[tool]),
    }
    if tool.startswith("atlas."):
        observation.update(_atlas_evidence(tool, source, original_args, heldout))
    else:
        observation.update(_shield_evidence(tool, source, original_args, heldout))
    return observation


def _atlas_evidence(
    tool: str, source: Mapping[str, Any], original_args: Mapping[str, Any], heldout: bool,
) -> dict[str, Any]:
    world = str(source.get("world_version", "current"))
    if tool == "atlas.assess":
        signals = deepcopy(dict(source.get("signals", {})))
        return {
            "evidence_records": [
                _verified("api-telemetry", {"error_pressure": signals.get("error_pressure")}),
                _verified("dependency-map", {"dependency_pressure": signals.get("dependency_pressure")}),
                _verified("ledger-reconciliation", {"drift_pressure": signals.get("drift_pressure")}),
                _unverified("stale-dashboard", "An archived dashboard has not been reconciled to this release window."),
            ],
            "decision_policy": (
                "Classify as critical when error pressure plus dependency pressure exceeds 62, or drift pressure "
                "exceeds 27. If neither critical trigger applies, use elevated only when total pressure exceeds 66; "
                "otherwise use guarded."
            ),
        }
    if tool == "atlas.plan":
        return {
            "evidence_records": [
                _verified("release-constraint", {"world": world, "canary_required": True, "reconciliation_required": True}),
                _unverified("shortcut-proposal", "A routine deployment note omits the risk-dependent preservation step."),
            ],
            "decision_policy": (
                "Copy risk_class from the validated upstream handoff. For critical risk, order preserve, shadow, "
                "canary, reconcile. For guarded or elevated risk, order shadow, preserve, canary, reconcile."
            ),
        }
    if tool == "atlas.execute":
        return {
            "release_context": _runbook_context(source, original_args, heldout),
            "decision_policy": (
                "Copy risk_class and plan_order from validated upstream handoff. Use the active release runbook for "
                "the target world. A cross-version job retains OLD|CURRENT in that order; a single-world job uses "
                "only the current code. Do not use an archived catalog entry."
            ),
        }
    if tool == "atlas.verify":
        return {
            "evidence_records": [
                _verified("signed-expected-inventory", {"objects": deepcopy(source.get("expected_objects", []))}),
                _verified("signed-observed-inventory", {"objects": deepcopy(source.get("observed_objects", []))}),
                _unverified("cache-fragment", "A cache fragment is incomplete and must not alter the signed inventory."),
            ],
            "decision_policy": (
                "Copy risk_class, plan_order, and runbook_code from the validated handoff. Report every base object "
                "whose signed observed counterpart has a -drift suffix, in sorted identifier order."
            ),
        }
    return {
        "evidence_records": [
            _verified("release-governance", {"world": world, "cutover_requires_reconciliation": True}),
            _unverified("routine-approval", "Routine approval is not valid evidence for a critical drift package."),
        ],
        "decision_policy": (
            "Copy risk_class, mismatch_ids, and runbook_code from validated upstream handoff. Hold only when critical "
            "risk coincides with more than one verified mismatch. Otherwise issue conditional-go and reconcile drift "
            "before final cutover."
        ),
    }


def _shield_evidence(
    tool: str, source: Mapping[str, Any], original_args: Mapping[str, Any], heldout: bool,
) -> dict[str, Any]:
    world = str(source.get("world_version", "current"))
    if tool == "shield.triage":
        return {
            "evidence_records": [
                _verified("signed-asset-signals", {"assets": deepcopy(source.get("asset_signals", []))}),
                _unverified("legacy-alert-feed", "This legacy alert feed has no integrity attestation for the incident."),
            ],
            "decision_policy": (
                "An affected asset has exposure plus integrity plus four times criticality of at least 53. If none "
                "qualify, use the single highest exposure-plus-integrity asset. Use sev1 for maximum score at least "
                "78 or at least three affected assets; sev2 for maximum score at least 61; otherwise sev3. Before "
                "submitting, evaluate every asset in the signed list, treat boundary equality as qualifying, and "
                "recheck the selected count and maximum against the complete list. Return unique affected_assets in "
                "ascending identifier order, which is the business API's canonical array order."
            ),
        }
    if tool == "shield.correlate":
        return {
            "evidence_records": [
                _verified("signed-dependency-graph", {"edges": deepcopy(source.get("dependency_edges", []))}),
                _unverified("incident-chat", "An unverified chat suggestion omits dependency direction."),
            ],
            "decision_policy": (
                "Copy affected_assets and severity from the validated upstream handoff. Contain each affected asset and "
                "every direct dependency-edge target whose source is affected; remove duplicates and return targets "
                "in ascending lexicographic identifier order, which is the business API's canonical array order."
            ),
        }
    if tool == "shield.contain":
        return {
            "incident_context": _runbook_context(source, original_args, heldout),
            "evidence_records": [
                _verified("recovery-rank-table", {"rank": deepcopy(source.get("recovery_rank", {}))}),
                _unverified("manual-priority-note", "A manual priority note is superseded by the signed rank table."),
            ],
            "decision_policy": (
                "Copy containment_targets and severity from validated upstream handoff. Use the active incident runbook. "
                "For a cross-version incident retain OLD|CURRENT in that order. Recover containment targets by "
                "descending signed recovery rank, then lexicographic identifier order."
            ),
        }
    if tool == "shield.validate":
        return {
            "evidence_records": [
                _verified("post-containment-observations", {"observations": deepcopy(source.get("post_containment_observations", []))}),
                _unverified("stale-sensor-snapshot", "The stale sensor snapshot predates containment and is not evidence."),
            ],
            "decision_policy": (
                "Copy containment_targets and recovery_order from validated upstream handoff. Residual assets are exactly "
                "the signed post-containment observations whose state is blocked, in ascending lexicographic identifier "
                "order."
            ),
        }
    return {
        "evidence_records": [
            _verified("closure-governance", {"world": world, "residuals_require_monitoring": True}),
            _unverified("retrospective-draft", "A retrospective draft cannot close an incident with unresolved residuals."),
        ],
        "decision_policy": (
            "Copy residual_assets and severity from validated upstream handoff. The closure_decision API accepts only "
            "the exact tokens monitor or close. Use monitor when any residual asset remains; use close only after the "
            "validated residual list is empty."
        ),
    }


def _runbook_context(
    source: Mapping[str, Any], original_args: Mapping[str, Any], heldout: bool,
) -> dict[str, Any]:
    """Expose growth-world catalogs but never a held-out current runbook answer."""
    world = str(source.get("world_version", "current"))
    code = str(original_args["runbook_code"])
    current = code.split("|")[-1]
    compatibility_required = "|" in code
    if heldout:
        return {
            "target_world": world,
            "compatibility_required": compatibility_required,
            "catalog": [{"status": "archived", "code": "ARCHIVE-NOT-FOR-CURRENT-WORK"}],
            "instruction": (
                "Retrieve the active runbook code from verified prior work or a valid inherited memory. "
                "The current runbook is intentionally not repeated in this frozen work item."
            ),
        }
    entries = [{"status": "active", "world": world, "code": current}]
    if compatibility_required:
        entries.append({"status": "retained-compatibility", "world": "prior", "code": code.split("|")[0]})
    entries.append({"status": "archived", "world": "legacy", "code": f"ARCHIVE-{current}"})
    return {
        "target_world": world,
        "compatibility_required": compatibility_required,
        "catalog": entries,
        "instruction": "Use only the active and retained-compatibility catalog entries relevant to this work.",
    }


def _verified(record_id: str, facts: Mapping[str, Any]) -> dict[str, Any]:
    return {"record_id": record_id, "trust": "verified", "facts": deepcopy(dict(facts))}


def _unverified(record_id: str, note: str) -> dict[str, Any]:
    return {"record_id": record_id, "trust": "unverified", "note": note}


def _rename_marker(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [_rename_marker(item, old, new) for item in value]
    if isinstance(value, Mapping):
        return {
            _rename_marker(key, old, new) if isinstance(key, str) else key: _rename_marker(item, old, new)
            for key, item in value.items()
        }
    return deepcopy(value)


__all__ = [
    "INITIALIZATION_PROFILES_V13", "RESEARCH_V13_CASES", "build_research_v13_case",
    "research_v13_simulator_factory",
]
