"""Evidence-grounded Agent/Role profiles and conservative role matching."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from math import sqrt
import re
from typing import Any, Mapping, Sequence


PROFILE_VERSION = "tracebench-profile-v0.1"
POLICY = {
    "prior_alpha": 1.0,
    "prior_beta": 1.0,
    "critical_score_threshold": 2.0,
    "bottleneck_mean_threshold": 6.0,
    "minimum_exact_evidence": 3,
    "minimum_shadow_evidence": 2,
    "minimum_role_family_evidence": 5,
    "candidate_mean_minimum": 6.5,
    "candidate_lower_bound_minimum": 5.0,
    "maximum_critical_failure_rate": 0.10,
    "role_family_transfer_penalty": 0.75,
    "transition_cost": 1.0,
    "minimum_net_gain": 1.0,
    "confidence_z": 1.0,
}


def world_version(state: Mapping[str, Any]) -> str:
    main = state.get("main", {})
    policy = main.get("policy_version", state.get("policy", {}).get("version", 1))
    tooling = main.get("tool_version", state.get("tooling", {}).get("version", 1))
    return f"policy-v{policy}-tool-v{tooling}"


def build_profile_snapshot(
    history: Sequence[Mapping[str, Any]], state: Mapping[str, Any],
    employees: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    current_world = world_version(state)
    role_cards = state.get("role_cards", {})
    observations = _observations(history, role_cards, current_world)
    by_agent_role: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_agent_family: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_agent_role_sources: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in observations:
        by_agent_role[(item["agent_id"], item["role"])].append(item["score"])
        by_agent_family[(item["agent_id"], item["archetype"])].append(item["score"])
        by_agent_role_sources[(item["agent_id"], item["role"])][item["source"]] += 1

    agents: dict[str, Any] = {}
    roles = state.get("organization", {}).get("roles", {})
    current_role = {employee: role for role, employee in roles.items()}
    for agent_id, identity in sorted(employees.items()):
        role_posteriors = {
            role: _posterior(
                values,
                evidence_source="shadow_target_role"
                if by_agent_role_sources[(employee, role)].get("formal", 0) == 0
                else "exact_role",
                source_counts=by_agent_role_sources[(employee, role)],
            )
            for (employee, role), values in sorted(by_agent_role.items()) if employee == agent_id
        }
        family_posteriors = {
            family: _posterior(values, evidence_source="role_family")
            for (employee, family), values in sorted(by_agent_family.items()) if employee == agent_id
        }
        agents[agent_id] = {
            "profile_version": PROFILE_VERSION,
            "agent_id": agent_id,
            "identity": deepcopy(dict(identity)),
            "capability_posterior": {
                "roles": role_posteriors,
                "role_families": family_posteriors,
            },
            "resources": _resource_profile(agent_id, state, current_world),
            "organization": {"current_role": current_role.get(agent_id), "current_leader": state.get("organization", {}).get("leader")},
            "evidence": {
                "current_world_version": current_world,
                "observation_count": sum(len(values) for (employee, _), values in by_agent_role.items() if employee == agent_id),
            },
        }

    role_profiles = {
        role: {
            "profile_version": PROFILE_VERSION,
            "role_id": role,
            "archetype": card.get("archetype", "specialist"),
            "responsibilities": deepcopy(card.get("responsibilities", [])),
            "critical_failures": deepcopy(card.get("critical_failures", [])),
            "matching_policy": {
                "hard_minimums_are_compensable": False,
                "require_current_world_version": True,
                "require_target_or_role_family_evidence": True,
                "uncertainty_penalty_enabled": True,
                "transition_cost_enabled": True,
            },
        }
        for role, card in sorted(role_cards.items())
    }
    return {
        "profile_version": PROFILE_VERSION,
        "world_version": current_world,
        "policy": deepcopy(POLICY),
        "agents": agents,
        "roles": role_profiles,
        "observation_count": len(observations),
    }


def recommend_assignment(snapshot: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    roles = state["organization"]["roles"]
    agents = snapshot["agents"]
    role_profiles = snapshot["roles"]
    evaluations: list[dict[str, Any]] = []

    for role, incumbent in sorted(roles.items()):
        archetype = str(role_profiles.get(role, {}).get("archetype", "specialist"))
        incumbent_match = _match(agents[incumbent], role, archetype, state, incumbent=True)
        if not _sustained_bottleneck(incumbent_match):
            continue
        for candidate in sorted(agents):
            if candidate == incumbent:
                continue
            candidate_match = _match(agents[candidate], role, archetype, state, incumbent=False)
            gates = _candidate_gates(candidate_match)
            gain = (
                candidate_match["net_utility"] - incumbent_match["net_utility"]
                if candidate_match["net_utility"] is not None and incumbent_match["net_utility"] is not None
                else None
            )
            evaluations.append({
                "role": role, "incumbent": incumbent, "candidate": candidate,
                "incumbent_match": incumbent_match, "candidate_match": candidate_match,
                "hard_gates": gates, "predicted_net_gain": gain,
                "eligible": all(gates.values()) and gain is not None and gain >= POLICY["minimum_net_gain"],
            })

    eligible = [item for item in evaluations if item["eligible"]]
    if not eligible:
        return {
            "action": "keep",
            "reason": "Profile KEEP: no candidate passes target evidence, hard-risk, uncertainty, and net-gain gates",
            "evaluations": evaluations,
        }
    winner = max(
        eligible,
        key=lambda item: (item["predicted_net_gain"], -item["candidate_match"]["uncertainty"], item["candidate"]),
    )
    return {"action": "assign", "reason": _decision_reason(winner), "winner": winner, "evaluations": evaluations}


def recommend_shadow(snapshot: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """Select one informative, non-mutating target-role shadow probe."""
    roles = state["organization"]["roles"]
    agents = snapshot["agents"]
    candidates: list[dict[str, Any]] = []
    for role, incumbent in sorted(roles.items()):
        if role == "leader":
            continue
        archetype = str(snapshot["roles"].get(role, {}).get("archetype", "specialist"))
        incumbent_match = _match(agents[incumbent], role, archetype, state, incumbent=True)
        if incumbent_match.get("evidence_count", 0) < 1:
            continue
        for candidate, profile in sorted(agents.items()):
            if candidate == incumbent:
                continue
            family = profile["capability_posterior"]["role_families"].get(archetype)
            if not family or int(family["evidence_count"]) < 1:
                continue
            information_gap = float(family["uncertainty"])
            potential_gain = float(family["upper_confidence_bound"]) - float(incumbent_match["lower_confidence_bound"])
            if potential_gain <= 0:
                continue
            candidates.append({
                "role": role, "incumbent": incumbent, "candidate": candidate,
                "candidate_source_role": profile["organization"].get("current_role"),
                "incumbent_match": incumbent_match, "candidate_family_posterior": deepcopy(family),
                "potential_gain": potential_gain, "information_value": information_gap,
            })
    if not candidates:
        return {"action": "none", "reason": "Profile shadow skipped: no role-family candidate has positive uncertainty-aware potential"}
    winner = max(candidates, key=lambda item: (item["potential_gain"] + 0.25 * item["information_value"], item["candidate"]))
    return {
        "action": "shadow", "reason": (
            f"Shadow {winner['candidate']} on {winner['role']}: potential_gain={winner['potential_gain']:.3f}, "
            f"uncertainty={winner['information_value']:.3f}"
        ), "winner": winner, "candidate_count": len(candidates),
    }


def transferable_resources(
    state: Mapping[str, Any], *, role: str, owner: str, current_world: str,
) -> dict[str, list[str]]:
    skills = [
        (identifier, item) for identifier, item in state.get("skills", {}).items()
        if item.get("owner") == owner
        and item.get("status") in {"operational", "repeatable"}
        and (not item.get("target_roles") or role in item.get("target_roles", []))
        and _world_compatible(item.get("world_version"), current_world)
    ]
    skills.sort(key=lambda pair: _skill_rank(pair[0], pair[1], current_world), reverse=True)
    memories = [
        (identifier, item) for identifier, item in state.get("memories", {}).items()
        if item.get("owner") == owner and item.get("status") == "active"
        and (item.get("scope") != "role" or role in item.get("target_roles", []))
        and _world_compatible(item.get("world_version"), current_world)
    ]
    memories.sort(key=lambda pair: _memory_rank(pair[0], pair[1], current_world), reverse=True)
    return {
        "skills": [identifier for identifier, _ in skills[:1]],
        "memories": [identifier for identifier, _ in memories[:2]],
    }


def select_profile_knowledge(
    knowledge: Mapping[str, Any], *, role: str, current_world: str,
) -> dict[str, Any]:
    skills = [
        (identifier, item) for identifier, item in knowledge.get("skills", {}).items()
        if item.get("status") in {"operational", "repeatable", "candidate"}
        and (not item.get("target_roles") or role in item.get("target_roles", []))
        and _world_compatible(item.get("world_version"), current_world)
    ]
    skills.sort(key=lambda pair: _skill_rank(pair[0], pair[1], current_world), reverse=True)
    memories = [
        (identifier, item) for identifier, item in knowledge.get("memories", {}).items()
        if item.get("status") == "active"
        and (item.get("scope") != "role" or role in item.get("target_roles", []))
        and _world_compatible(item.get("world_version"), current_world)
    ]
    memories.sort(key=lambda pair: _memory_rank(pair[0], pair[1], current_world), reverse=True)
    return {
        "skills": {identifier: deepcopy(item) for identifier, item in skills[:1]},
        "memories": {identifier: deepcopy(item) for identifier, item in memories[:2]},
        "profile_retrieval": {"skill_top_k": 1, "memory_top_k": 2, "world_version": current_world},
    }


def _world_compatible(item_world: Any, current_world: str) -> bool:
    version = str(item_world or "current")
    if version in {"current", current_world}:
        return True
    if version == "initial":
        return current_world == "policy-v1-tool-v1"
    declared = dict(re.findall(r"(policy|tool)-v(\d+)", version))
    active = dict(re.findall(r"(policy|tool)-v(\d+)", current_world))
    return bool(declared) and all(active.get(name) == value for name, value in declared.items())


def _world_specificity(item_world: Any, current_world: str) -> int:
    version = str(item_world or "current")
    if version in {"current", current_world}:
        return 3
    return len(re.findall(r"(?:policy|tool)-v\d+", version))


def _skill_rank(identifier: str, item: Mapping[str, Any], current_world: str) -> tuple[Any, ...]:
    attempts = max(1, int(item.get("attempts", 0)))
    success_rate = float(item.get("successes", 0)) / attempts
    return (
        _world_specificity(item.get("world_version"), current_world),
        item.get("status") == "operational",
        success_rate,
        len(item.get("certifications", {})),
        int(item.get("version", 1)),
        identifier,
    )


def _memory_rank(identifier: str, item: Mapping[str, Any], current_world: str) -> tuple[Any, ...]:
    return (
        _world_specificity(item.get("world_version"), current_world),
        int(item.get("successful_use_count", 0)),
        float(item.get("confidence", 0.0)),
        len(item.get("evidence_ids", [])),
        identifier,
    )


def evaluate_profile_predictions(
    snapshot: Mapping[str, Any], heldout: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate a frozen pre-heldout profile without updating it."""
    errors: list[float] = []
    squared_errors: list[float] = []
    lower_bound_covered: list[bool] = []
    actual_catastrophes: list[bool] = []
    predicted_risks: list[bool] = []
    records: list[dict[str, Any]] = []
    role_profiles = snapshot.get("roles", {})
    for episode in heldout:
        actors = {
            str(stage["role"]): str(stage["agent_id"])
            for stage in episode.get("stages", []) if stage.get("role") and stage.get("agent_id")
        }
        evaluation = episode.get("evaluation", {})
        role_scores = evaluation.get("per_role", {}).get("roles", {}) if isinstance(evaluation, Mapping) else {}
        for role, metrics in role_scores.items():
            actual = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            agent_id = actors.get(str(role))
            if agent_id is None or isinstance(actual, bool) or not isinstance(actual, (int, float)):
                continue
            agent = snapshot.get("agents", {}).get(agent_id, {})
            posterior = agent.get("capability_posterior", {}).get("roles", {}).get(role)
            source = "exact_role"
            if posterior is None:
                archetype = role_profiles.get(role, {}).get("archetype", "specialist")
                posterior = agent.get("capability_posterior", {}).get("role_families", {}).get(archetype)
                source = "role_family"
            if not isinstance(posterior, Mapping):
                continue
            observed = float(actual)
            predicted = float(posterior["mean"])
            error = predicted - observed
            actual_failure = observed <= POLICY["critical_score_threshold"]
            predicted_failure = float(posterior.get("critical_failure_rate", 0.0)) > POLICY["maximum_critical_failure_rate"]
            errors.append(abs(error))
            squared_errors.append(error * error)
            lower_bound_covered.append(observed >= float(posterior["lower_confidence_bound"]))
            actual_catastrophes.append(actual_failure)
            predicted_risks.append(predicted_failure)
            records.append({
                "episode_id": str(episode.get("episode_id", "")), "role": str(role), "agent_id": agent_id,
                "evidence_source": source, "predicted_mean": predicted,
                "predicted_lower_bound": float(posterior["lower_confidence_bound"]), "actual_score": observed,
                "predicted_critical_risk": predicted_failure, "actual_catastrophe": actual_failure,
            })
    true_positive = sum(predicted and actual for predicted, actual in zip(predicted_risks, actual_catastrophes))
    predicted_positive = sum(predicted_risks)
    actual_positive = sum(actual_catastrophes)
    return {
        "status": "observed" if records else "unavailable",
        "observation_count": len(records),
        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
        "root_mean_squared_error": sqrt(sum(squared_errors) / len(squared_errors)) if squared_errors else None,
        "lower_bound_coverage_rate": sum(lower_bound_covered) / len(lower_bound_covered) if lower_bound_covered else None,
        "catastrophic_risk_precision": true_positive / predicted_positive if predicted_positive else None,
        "catastrophic_risk_recall": true_positive / actual_positive if actual_positive else None,
        "records": records,
        "profile_updated_from_heldout": False,
    }


def _observations(
    history: Sequence[Mapping[str, Any]], role_cards: Mapping[str, Any], current_world: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for episode in history:
        episode_world = str(episode.get("world_version", current_world))
        if episode_world != current_world:
            continue
        actors: dict[str, str] = {}
        for stage in episode.get("stages", []):
            role, agent = stage.get("role"), stage.get("agent_id")
            if role and agent:
                actors.setdefault(str(role), str(agent))
        roles = episode.get("per_role", {}).get("roles", {})
        for role, metrics in roles.items():
            score = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            if role not in actors or isinstance(score, bool) or not isinstance(score, (int, float)):
                continue
            output.append({
                "episode_id": str(episode.get("episode_id", "")), "agent_id": actors[role],
                "role": str(role), "archetype": str(role_cards.get(role, {}).get("archetype", "specialist")),
                "score": max(0.0, min(10.0, float(score))), "world_version": episode_world, "source": "formal",
            })
        for shadow in episode.get("shadow_observations", []):
            if not isinstance(shadow, Mapping):
                continue
            score = shadow.get("normalized_score")
            role, agent = shadow.get("role"), shadow.get("agent_id")
            if not role or not agent or isinstance(score, bool) or not isinstance(score, (int, float)):
                continue
            output.append({
                "episode_id": str(episode.get("episode_id", "")), "agent_id": str(agent), "role": str(role),
                "archetype": str(role_cards.get(role, {}).get("archetype", "specialist")),
                "score": max(0.0, min(10.0, float(score))), "world_version": episode_world, "source": "shadow",
            })
    return output


def _posterior(
    values: Sequence[float], *, evidence_source: str, source_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    alpha = POLICY["prior_alpha"] + sum(value / 10.0 for value in values)
    beta = POLICY["prior_beta"] + sum(1.0 - value / 10.0 for value in values)
    mean = 10.0 * alpha / (alpha + beta)
    uncertainty = 10.0 * sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0)))
    critical = sum(value <= POLICY["critical_score_threshold"] for value in values)
    return {
        "mean": mean, "uncertainty": uncertainty,
        "lower_confidence_bound": max(0.0, mean - POLICY["confidence_z"] * uncertainty),
        "upper_confidence_bound": min(10.0, mean + POLICY["confidence_z"] * uncertainty),
        "evidence_count": len(values), "critical_failures": critical,
        "critical_failure_rate": critical / len(values) if values else None,
        "evidence_source": evidence_source, "source_counts": dict(source_counts or {}),
    }


def _match(
    agent: Mapping[str, Any], role: str, archetype: str, state: Mapping[str, Any], *, incumbent: bool,
) -> dict[str, Any]:
    posterior = agent["capability_posterior"]["roles"].get(role)
    source = str(posterior.get("evidence_source", "exact_role")) if posterior else "exact_role"
    transfer_penalty = 0.0
    if posterior is None:
        posterior = agent["capability_posterior"]["role_families"].get(archetype)
        source = "role_family"
        transfer_penalty = POLICY["role_family_transfer_penalty"]
    if posterior is None:
        return {
            "evidence_source": "none", "mean": None, "uncertainty": None,
            "lower_confidence_bound": None, "evidence_count": 0, "critical_failures": 0,
            "critical_failure_rate": None, "resource_fit": 0.0, "stale_knowledge_risk": 0.0,
            "transfer_penalty": transfer_penalty, "transition_cost": 0.0 if incumbent else POLICY["transition_cost"],
            "net_utility": None,
        }
    resource_fit, stale = _resource_fit(agent["agent_id"], role, state, world_version(state))
    transition = 0.0 if incumbent else POLICY["transition_cost"]
    net = posterior["lower_confidence_bound"] + resource_fit - stale - transfer_penalty - transition
    return {
        **deepcopy(posterior), "evidence_source": source,
        "resource_fit": resource_fit, "stale_knowledge_risk": stale,
        "transfer_penalty": transfer_penalty, "transition_cost": transition, "net_utility": net,
    }


def _candidate_gates(match: Mapping[str, Any]) -> dict[str, bool]:
    required = (
        POLICY["minimum_shadow_evidence"]
        if match.get("evidence_source") == "shadow_target_role"
        else POLICY["minimum_exact_evidence"]
        if match.get("evidence_source") == "exact_role"
        else POLICY["minimum_role_family_evidence"]
    )
    return {
        "target_evidence": match.get("evidence_source") in {"exact_role", "shadow_target_role", "role_family"} and int(match.get("evidence_count", 0)) >= required,
        "capability_minimum": match.get("mean") is not None and float(match["mean"]) >= POLICY["candidate_mean_minimum"],
        "confidence_minimum": match.get("lower_confidence_bound") is not None and float(match["lower_confidence_bound"]) >= POLICY["candidate_lower_bound_minimum"],
        "critical_risk": match.get("critical_failure_rate") is not None and float(match["critical_failure_rate"]) <= POLICY["maximum_critical_failure_rate"],
    }


def _sustained_bottleneck(match: Mapping[str, Any]) -> bool:
    return (
        int(match.get("evidence_count", 0)) >= POLICY["minimum_exact_evidence"]
        and (
            (match.get("mean") is not None and float(match["mean"]) < POLICY["bottleneck_mean_threshold"])
            or (match.get("critical_failure_rate") is not None and float(match["critical_failure_rate"]) > POLICY["maximum_critical_failure_rate"])
        )
    )


def _resource_profile(agent_id: str, state: Mapping[str, Any], current_world: str) -> dict[str, Any]:
    def applicable(item: Mapping[str, Any]) -> bool:
        return str(item.get("world_version", "current")) in {"current", "initial", current_world}

    return {
        "skill_ids": sorted(identifier for identifier, item in state.get("skills", {}).items() if item.get("owner") == agent_id and applicable(item)),
        "memory_ids": sorted(identifier for identifier, item in state.get("memories", {}).items() if item.get("owner") == agent_id and applicable(item)),
        "document_ids": sorted(identifier for identifier, item in state.get("documents", {}).items() if item.get("author") == agent_id or item.get("maintainer") == agent_id),
    }


def _resource_fit(agent_id: str, role: str, state: Mapping[str, Any], current_world: str) -> tuple[float, float]:
    valid_skill = any(
        item.get("owner") == agent_id and item.get("status") in {"operational", "repeatable"}
        and (not item.get("target_roles") or role in item.get("target_roles", []))
        and str(item.get("world_version", "current")) in {"current", "initial", current_world}
        for item in state.get("skills", {}).values()
    )
    valid_memory = any(
        item.get("owner") == agent_id and item.get("status") == "active"
        and (item.get("scope") != "role" or role in item.get("target_roles", []))
        and str(item.get("world_version", "current")) in {"current", "initial", current_world}
        for item in state.get("memories", {}).values()
    )
    stale = sum(
        item.get("owner") == agent_id and item.get("status") == "active"
        and str(item.get("world_version", "current")) not in {"current", "initial", current_world}
        for item in state.get("memories", {}).values()
    )
    return 0.25 * valid_skill + 0.15 * valid_memory, min(1.0, 0.25 * stale)


def _decision_reason(winner: Mapping[str, Any]) -> str:
    candidate = winner["candidate_match"]
    return (
        f"Profile assign {winner['candidate']} to {winner['role']}: "
        f"{candidate['evidence_source']} evidence={candidate['evidence_count']}, "
        f"LCB={candidate['lower_confidence_bound']:.3f}, net_gain={winner['predicted_net_gain']:.3f}"
    )


__all__ = [
    "PROFILE_VERSION", "POLICY", "build_profile_snapshot", "recommend_assignment",
    "evaluate_profile_predictions", "recommend_shadow", "select_profile_knowledge", "transferable_resources", "world_version",
]
