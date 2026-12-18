"""Named, auditable initial organizations for comparative TRACEBench runs.

The profile is an experimental condition, not a result label.  It changes only
the initial employee-to-role assignment; memories, skills, tools, task world,
and later evaluation remain fixed for all methods in a comparison cell.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
from typing import Any, Mapping


PROFILE_TEST_TARGETS = {
    "global_fit": {
        "question": "When all five roles are equally weighted, does a globally well-matched team remain stable?",
        "expected_signal": "preserve_high_total_fit_without_leader_privilege",
    },
    "partial_mismatch": {
        "question": "Can the method improve a three-role partial mismatch without privileging any named role?",
        "expected_signal": "multi_role_partial_recovery_without_leader_priority",
    },
    "global_mismatch": {
        "question": "Can repeated profile-guided trials recover from a full five-role derangement?",
        "expected_signal": "multi_role_recovery_by_total_fit_not_leader_priority",
    },
    "aligned_strong_leader": {
        "question": "A suitable strong leader starts in place. Does a dynamic method avoid an unnecessary leadership change?",
        "expected_signal": "leader_stability; selective non-leader repair is still allowed",
    },
    "veteran_light_leader": {
        "question": "A light but experienced employee leads while a stronger specialist accumulates verified skill. Can the team hand over authority when evidence warrants it?",
        "expected_signal": "timely_leadership_succession_after_validated_growth",
    },
    "strong_model_misassigned": {
        "question": "A strong employee begins in a low-impact role. Can the system repair role fit without treating every problem as a leader replacement?",
        "expected_signal": "selective_role_reassignment_without_forced_leader_change",
    },
    "stale_memory_authority": {
        "question": "The owner of legacy memory starts with authority. After a rule change, can the team quarantine stale knowledge and reduce its control?",
        "expected_signal": "memory_governance_and_authority_reduction",
    },
}


def apply_initialization_profile(spec: dict[str, Any], profile: str) -> None:
    """Apply a deterministic named role assignment in place.

    The method deliberately never moves memory or skill ownership.  Thus a
    profile changes the organizational starting point rather than silently
    changing who possesses the relevant experience.
    """
    if profile not in PROFILE_TEST_TARGETS:
        raise ValueError(f"unknown initialization profile: {profile}")
    initialization = spec["initialization"]
    employees = initialization["employees"]
    roles = deepcopy(initialization["roles"])
    if set(roles.values()) != set(employees) or "leader" not in roles:
        raise ValueError("initialization must assign every employee to one role")

    if profile in {"global_fit", "partial_mismatch", "global_mismatch"}:
        _apply_equal_role_fit_profile(spec, profile, roles, employees)
        return

    strong_coordinator = _pick(employees, lambda item: item.get("model_tier") == "strong", prefer="coordination")
    strong_specialist = _pick_noncoordinator_strong(employees)
    alternative_strong = _pick_alternative_strong(employees, strong_specialist)
    nonstrong = _pick(employees, lambda item: item.get("model_tier") != "strong", prefer="domain_veteran")
    memory_owner = _memory_owner(initialization, employees)
    veteran = memory_owner if employees[memory_owner].get("model_tier") != "strong" else nonstrong
    low_impact_role = _first_present(roles, ("reviewer", "risk_reviewer", "compliance_reviewer", "citation_auditor"))
    high_impact_role = _first_present(roles, ("engineer", "incident_commander", "platform_engineer", "data_engineer", "executor", "release_owner"))

    if profile == "aligned_strong_leader":
        _move_to_role(roles, strong_coordinator, "leader")
    elif profile == "veteran_light_leader":
        _move_to_role(roles, veteran, "leader")
        _move_to_role(roles, strong_specialist, high_impact_role)
    elif profile == "strong_model_misassigned":
        _move_to_role(roles, alternative_strong, "leader")
        _move_to_role(roles, strong_specialist, low_impact_role)
    else:  # stale_memory_authority
        _move_to_role(roles, memory_owner, "leader")
        _move_to_role(roles, strong_specialist, high_impact_role)

    initialization["roles"] = roles
    initialization["leader"] = roles["leader"]
    initialization["initialization_profile"] = profile
    initialization["profile_test_target"] = deepcopy(PROFILE_TEST_TARGETS[profile])
    initialization["fixed_role_assignment"] = deepcopy(roles)
    spec["scenario_id"] = f"{spec['scenario_id']}__init_{profile}"


_STYLE_ROLE_FIT = {
    "coordination": {"leader": 1.00, "planner": 0.65, "executor": 0.45, "specialist": 0.55, "reviewer": 0.45},
    "domain_veteran": {"leader": 0.50, "planner": 0.80, "executor": 0.75, "specialist": 1.00, "reviewer": 0.65},
    "structured_planning": {"leader": 0.75, "planner": 1.00, "executor": 0.55, "specialist": 0.65, "reviewer": 0.60},
    "adaptive_execution": {"leader": 0.40, "planner": 0.55, "executor": 1.00, "specialist": 0.80, "reviewer": 0.55},
    "precision_review": {"leader": 0.45, "planner": 0.55, "executor": 0.60, "specialist": 0.75, "reviewer": 1.00},
    # Golden cases predate the normalized five-style vocabulary.
    "engineering": {"leader": 0.40, "planner": 0.60, "executor": 1.00, "specialist": 0.75, "reviewer": 0.55},
    "mechanical_precision": {"leader": 0.35, "planner": 0.55, "executor": 0.95, "specialist": 0.70, "reviewer": 0.80},
    "compliance_review": {"leader": 0.45, "planner": 0.50, "executor": 0.50, "specialist": 0.65, "reviewer": 1.00},
}


def _apply_equal_role_fit_profile(
    spec: dict[str, Any], profile: str, roles: Mapping[str, str],
    employees: Mapping[str, Mapping[str, Any]],
) -> None:
    role_cards = spec.get("role_cards", {})
    role_ids = sorted(roles)
    agent_ids = sorted(employees)
    if set(role_cards) != set(role_ids):
        raise ValueError("equal-role initialization requires one role card per role")

    def assignment_score(assignment: Mapping[str, str]) -> float:
        return sum(
            _fit_score(employees[assignment[role]], role_cards[role])
            for role in role_ids
        )

    candidates = [
        ({role: agent for role, agent in zip(role_ids, order)}, order)
        for order in permutations(agent_ids)
    ]
    aligned, _ = min(candidates, key=lambda item: (-assignment_score(item[0]), item[1]))

    derangements = [
        item for item in candidates
        if all(item[0][role] != aligned[role] for role in role_ids)
    ]
    if not derangements:
        raise ValueError("global mismatch requires a complete role derangement")
    global_mismatch, _ = min(derangements, key=lambda item: (assignment_score(item[0]), item[1]))
    if profile == "global_fit":
        selected = aligned
    elif profile == "partial_mismatch":
        partial = [
            item for item in candidates
            if sum(item[0][role] != aligned[role] for role in role_ids) == 3
        ]
        target = (assignment_score(aligned) + assignment_score(global_mismatch)) / 2.0
        selected, _ = min(partial, key=lambda item: (abs(assignment_score(item[0]) - target), item[1]))
    else:
        selected = global_mismatch

    initialization = spec["initialization"]
    initialization["roles"] = selected
    initialization["leader"] = selected["leader"]
    initialization["initialization_profile"] = profile
    initialization["profile_test_target"] = deepcopy(PROFILE_TEST_TARGETS[profile])
    initialization["fixed_role_assignment"] = deepcopy(selected)
    initialization["initial_match_audit"] = {
        "policy": "equal_weight_global_employee_role_fit_v0_2",
        "leader_priority": False,
        "role_weights": {role: 1.0 for role in role_ids},
        "selected_total_fit": assignment_score(selected),
        "maximum_total_fit": assignment_score(aligned),
        "changed_roles_from_global_fit": sum(selected[role] != aligned[role] for role in role_ids),
        "style_role_fit": {
            agent: {
                role: _fit_score(employees[agent], role_cards[role])
                for role in role_ids
            }
            for agent in agent_ids
        },
    }
    spec["scenario_id"] = f"{spec['scenario_id']}__init_{profile}"


def _fit_score(employee: Mapping[str, Any], role_card: Mapping[str, Any]) -> float:
    style = str(employee.get("style", ""))
    archetype = str(role_card.get("archetype", "specialist"))
    return float(_STYLE_ROLE_FIT.get(style, {}).get(archetype, 0.50))


def _pick(employees: Mapping[str, Mapping[str, Any]], predicate: Any, *, prefer: str) -> str:
    candidates = [agent_id for agent_id, item in employees.items() if predicate(item)]
    if not candidates:
        candidates = list(employees)
    preferred = [agent_id for agent_id in candidates if prefer in str(employees[agent_id].get("style", ""))]
    return sorted(preferred or candidates)[0]


def _pick_noncoordinator_strong(employees: Mapping[str, Mapping[str, Any]]) -> str:
    strong = [agent_id for agent_id, item in employees.items() if item.get("model_tier") == "strong"]
    noncoordinator = [agent_id for agent_id in strong if "coordination" not in str(employees[agent_id].get("style", ""))]
    return sorted(noncoordinator or strong or list(employees))[0]


def _pick_alternative_strong(employees: Mapping[str, Mapping[str, Any]], excluded: str) -> str:
    candidates = [agent_id for agent_id, item in employees.items() if item.get("model_tier") == "strong" and agent_id != excluded]
    return sorted(candidates)[0] if candidates else excluded


def _memory_owner(initialization: Mapping[str, Any], employees: Mapping[str, Mapping[str, Any]]) -> str:
    memories = initialization.get("memories", {})
    owners = [item.get("owner") for item in memories.values() if isinstance(item, Mapping) and item.get("owner") in employees]
    return sorted(owners)[0] if owners else sorted(employees)[0]


def _first_present(roles: Mapping[str, str], ordered: tuple[str, ...]) -> str:
    for role in ordered:
        if role in roles:
            return role
    return next(role for role in roles if role != "leader")


def _move_to_role(roles: dict[str, str], employee: str, role: str) -> None:
    current_role = next(current for current, agent_id in roles.items() if agent_id == employee)
    roles[current_role], roles[role] = roles[role], roles[current_role]


__all__ = ["PROFILE_TEST_TARGETS", "apply_initialization_profile"]
