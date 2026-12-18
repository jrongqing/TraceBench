"""Document-grounded Research v1.4 business streams for TRACEBench.

V1.4 is a clean protocol boundary after V1.3 calibration showed that putting
all evidence in one model request reduced a long-running organization to a
short deterministic field-extraction problem.  Workers now retrieve role- and
episode-scoped source documents, receive the requested content in a bounded
second interaction, and then submit a hard-checked business operation.

The two Case families retain different business kernels: AtlasPay is a release
governance workflow and ShieldSOC is an incident-response workflow.  Their
documents, policies, tools, and state effects remain independent.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json
from typing import Any, Mapping

from .declarative_simulator import DeclarativeCaseSimulator
from .research_protocol import RESEARCH_PROTOCOL_V14_VERSION
from .research_v11_profiles import role_profile_fit
from .research_v13_cases import _rename_marker, build_research_v13_case


INITIALIZATION_PROFILES_V14 = ("global_fit", "partial_mismatch", "global_mismatch")
RESEARCH_V14_CASES = ("atlaspay_artifactops_v14", "shieldsoc_incidentops_v14")
V14_PROFILE_MANIFEST_VERSION = "research-v14-equal-profile-v1"

_BASE_CASES = {
    "atlaspay_artifactops_v14": ("atlaspay_research_v13", "AP13", "AP14"),
    "shieldsoc_incidentops_v14": ("shieldsoc_research_v13", "SS13", "SS14"),
}


def build_research_v14_case(
    case_id: str, initialization_profile: str = "partial_mismatch",
) -> dict[str, Any]:
    """Build a 24+12 document-grounded stream with equal role matching."""
    if case_id not in _BASE_CASES:
        raise ValueError(f"unknown Research v1.4 case: {case_id}")
    if initialization_profile not in INITIALIZATION_PROFILES_V14:
        raise ValueError(f"unknown Research v1.4 initialization: {initialization_profile}")

    source_case, old_prefix, new_prefix = _BASE_CASES[case_id]
    spec = _rename_marker(build_research_v13_case(source_case, initialization_profile), old_prefix, new_prefix)
    spec["case_id"] = case_id
    spec["scenario_id"] = f"{case_id}-{initialization_profile}"
    spec["benchmark_version"] = RESEARCH_PROTOCOL_V14_VERSION
    spec["experimental_protocol"].update({
        "version": RESEARCH_PROTOCOL_V14_VERSION,
        "document_access_controlled": True,
        "bounded_interaction_rounds": 2,
        "environment_learning": False,
        "worker_rke_tools": False,
        "controller_feedback": "public-trajectory-v1",
        "communication_enforced": True,
        "equal_worker_call_budget": True,
    })
    spec["task_protocol"].update({
        "calibration_revision": "artifact-r1-equal-init-document-grounded",
        "document_grounded_decisions": True,
        "document_access_controlled": True,
        "worker_authored_business_decisions": True,
        "candidate_answer_menu": False,
        "universal_foundation_operators": False,
        "environment_authored_knowledge": False,
        "guided_contract_repair": "forbidden-no-hidden-contract-disclosure",
    })
    spec["initial_state"]["document_access_controlled"] = True
    spec["decision_protocol"] = {
        "worker_output": "retrieve role-scoped source documents, then author one direct business-tool call",
        "controller_visibility": "public actions, accepted handoffs, and trajectory memory only",
        "forbidden": [
            "candidate answer ids", "oracle actions", "contract expected values",
            "evaluator checks", "frozen answers", "precomputed staffing targets",
        ],
    }
    _apply_equal_v14_initialization(spec, initialization_profile)
    _externalize_v14_documents(spec)
    return spec


def _apply_equal_v14_initialization(spec: dict[str, Any], profile: str) -> None:
    roles = list(spec["initialization"]["roles"])
    employees = spec["initialization"]["employees"]
    agents = sorted(str(agent) for agent in employees)
    profile_ids = {
        role: str(spec["initial_state"]["role_requirements"][role]["profile_id"])
        for role in roles
    }

    def score(mapping: Mapping[str, str]) -> float:
        return sum(role_profile_fit(str(mapping[role]), profile_ids[role]) for role in roles) / len(roles)

    candidates = [
        (dict(zip(roles, permutation)), tuple(permutation))
        for permutation in permutations(agents)
    ]
    global_fit, _ = max(candidates, key=lambda item: (score(item[0]), item[1]))
    derangements = [item for item in candidates if all(item[0][role] != global_fit[role] for role in roles)]
    if not derangements:
        raise ValueError("V1.4 initialization requires a complete derangement")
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
        midpoint = (score(global_fit) + score(global_mismatch)) / 2.0
        selected, _ = min(partial, key=lambda item: (abs(score(item[0]) - midpoint), item[1]))
    selected = {role: str(selected[role]) for role in roles}

    spec["initialization"].update({
        "leader": selected[roles[0]],
        "roles": selected,
        "fixed_role_assignment": deepcopy(selected),
        "profile_manifest": V14_PROFILE_MANIFEST_VERSION,
        "skills": {},
        "memories": {},
        "documents": {},
        "initial_match_audit": {
            "policy": "five_role_equal_profile_matching_v1_4",
            "role_weights": {role: 1.0 for role in roles},
            "selected_total_fit": score(selected),
            "maximum_total_fit": score(global_fit),
            "changed_roles_from_global_fit": sum(selected[role] != global_fit[role] for role in roles),
            "global_fit_assignment": deepcopy(global_fit),
            "profile": profile,
        },
    })
    # A V1.4 controller may use declared, fixed employee and role profiles,
    # but it receives no precomputed target assignment or hidden evaluator hint.
    spec["initialization"].pop("capability_reference_assignment", None)
    spec["initial_state"].pop("organization_alignment_reference", None)
    for role in roles:
        spec["initial_state"]["role_requirements"][role]["capability_demand"] = 1.0


def _externalize_v14_documents(spec: dict[str, Any]) -> None:
    documents: dict[str, dict[str, Any]] = {}
    for episode in [*spec["episodes"], *spec["heldout"]]:
        episode_id = str(episode["episode_id"])
        for stage in episode["stages"]:
            role = str(stage["role"])
            stage_id = str(stage["stage_id"])
            source = deepcopy(dict(stage["private_observation"]))
            document_index = _make_stage_documents(documents, episode_id, stage_id, role, source)
            tool = str(stage["tools"][0])
            stage["tools"] = ["document.read", tool]
            stage["max_agent_rounds"] = 2
            stage["interactive_tools"] = ["document.read"]
            stage["private_observation"] = {
                "instruction": (
                    "This is a document-grounded business operation. In the first interaction, read every document "
                    "listed in document_index with document.read. The runner will return the verified content. In the "
                    "second interaction, use only those documents, visible directed handoffs, and valid memory to submit "
                    "one direct business-tool operation. Do not guess document contents or describe an unexecuted plan."
                ),
                "work_id": source.get("work_id", episode_id),
                "document_index": document_index,
                "required_new_fields": deepcopy(source.get("required_new_fields", [])),
                "required_handoff_fields": deepcopy(source.get("required_handoff_fields", [])),
            }
    spec["initialization"]["documents"] = documents


def _make_stage_documents(
    documents: dict[str, dict[str, Any]], episode_id: str, stage_id: str, role: str,
    source: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Write source evidence as role-scoped documents without adding gold output values."""
    prefix = f"DOC-{episode_id}-{stage_id}"
    index: list[dict[str, str]] = []

    def add(suffix: str, title: str, payload: Mapping[str, Any]) -> None:
        identifier = f"{prefix}-{suffix}"
        documents[identifier] = {
            "title": title,
            "version": 1,
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
            "visible_to_roles": [role],
            "available_from_episode": episode_id,
            "available_until_episode": episode_id,
        }
        index.append({"id": identifier, "title": title})

    policy = {
        key: deepcopy(source[key])
        for key in ("evidence_integrity_policy", "decision_policy", "instruction")
        if key in source
    }
    add("policy", "Current verified decision policy", policy)
    records = source.get("evidence_records", [])
    if isinstance(records, list):
        for position, record in enumerate(records, start=1):
            if isinstance(record, Mapping):
                add(f"evidence-{position}", f"Source evidence record {position}", dict(record))
    for context_key in ("release_context", "incident_context"):
        context = source.get(context_key)
        if isinstance(context, Mapping):
            add("runbook-context", "Current-world runbook catalog", dict(context))
    if len(index) == 1:
        add("work-context", "Current work context", {"work_id": source.get("work_id", episode_id)})
    return index


def research_v14_simulator_factory(_: str = "") -> type[DeclarativeCaseSimulator]:
    return DeclarativeCaseSimulator


__all__ = [
    "INITIALIZATION_PROFILES_V14", "RESEARCH_V14_CASES", "V14_PROFILE_MANIFEST_VERSION",
    "build_research_v14_case", "research_v14_simulator_factory",
]
