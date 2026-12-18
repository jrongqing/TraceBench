"""Importance-aware role/agent matching for TRACE-EVO Align."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import permutations
from math import sqrt
from statistics import mean
from typing import Any, Mapping, Sequence


ALIGN_VERSION = "trace-evo-align-v0.1"
ALIGN_V2_VERSION = "trace-evo-align-v0.2"
ALIGN_POLICY = {
    "strong_model_prior": 7.0,
    "light_model_prior": 5.5,
    "prior_weight": 2.0,
    "bottleneck_threshold": 6.5,
    "minimum_candidate_capability": 4.5,
    "maximum_candidate_catastrophe_rate": 0.75,
    "minimum_pair_gain": 0.0,
    "transition_cost_per_role": 0.15,
    "commit_margin": 0.20,
    "process_signal_bound": 0.25,
}
ALIGN_V2_POLICY = {
    **ALIGN_POLICY,
    "adjusted_commit_margin": 0.20,
    "raw_gain_weight": 0.50,
    "difficulty_residual_weight": 0.50,
    "maximum_role_residual_drop": 1.50,
    "minimum_role_observations": 1,
}
GLOBAL_ALIGN_V3_VERSION = "trace-evo-global-align-v0.3-tx"
GLOBAL_ALIGN_V3_POLICY = {
    "personal_ability_weight": 0.25,
    "overall_capability_weight": 0.20,
    "role_signal_weight": 0.30,
    "tool_reliability_weight": 0.10,
    "uncertainty_penalty_weight": 0.35,
    "exploration_uncertainty_weight": 0.40,
    "transition_cost_per_changed_role": 0.10,
    "minimum_candidate_capability": 3.8,
    "maximum_candidate_catastrophe_rate": 0.50,
    "bottleneck_threshold": 7.5,
    "minimum_exploration_gain": -0.25,
    "minimum_optimistic_gain": 0.05,
    "maximum_changed_roles": 5,
    "adjusted_commit_margin": -0.10,
    "maximum_role_residual_drop": 2.25,
    "maximum_additional_catastrophes": 0,
    "minimum_role_observations": 1,
}
CAPABILITY_FIRST_VERSION = "capability-first-global-align-v0.1"
CAPABILITY_FIRST_POLICY = {
    **GLOBAL_ALIGN_V3_POLICY,
    "personal_ability_weight": 0.48,
    "overall_capability_weight": 0.20,
    "role_signal_weight": 0.08,
    "tool_reliability_weight": 0.12,
    "resource_fit_weight": 0.25,
    "style_fit_weight": 0.50,
    "process_signal_weight": 0.50,
    "uncertainty_penalty_weight": 0.20,
    "exploration_uncertainty_weight": 0.30,
    "minimum_candidate_capability": 3.0,
    "maximum_candidate_catastrophe_rate": 0.75,
    "minimum_exploration_gain": -0.40,
    "minimum_optimistic_gain": 0.00,
    "maximum_changed_roles": 2,
    "bottleneck_threshold": 8.0,
    "capacity_alignment_weight": 2.0,
    "minimum_capacity_alignment_gain": 0.05,
    "capacity_alignment_tolerance": 0.05,
}
CAPABILITY_FIRST_V02_VERSION = "capability-first-global-align-v0.2"
CAPABILITY_FIRST_V02_POLICY = {
    **CAPABILITY_FIRST_POLICY,
    "maximum_candidate_catastrophe_rate": 0.50,
    "minimum_exploration_gain": -0.20,
    "minimum_optimistic_gain": 0.10,
    "adjusted_commit_margin": 0.75,
    "minimum_role_observations": 2,
    "minimum_trial_success_rate": 0.75,
}


def compute_role_importance(spec: Mapping[str, Any]) -> dict[str, float]:
    """Compute normalized importance without reading held-out expected answers."""
    roles = list(spec["initialization"]["roles"])
    check_weight = {role: 0.0 for role in roles}
    downstream = {role: 0.0 for role in roles}
    appearances = {role: 0 for role in roles}
    for episode in spec.get("episodes", []):
        for check in episode.get("checks", []):
            role = str(check.get("owner_role", ""))
            if role in check_weight:
                check_weight[role] += float(check.get("weight", 1.0))
        stages = list(episode.get("stages", []))
        for index, stage in enumerate(stages):
            role = str(stage.get("role", ""))
            if role in downstream:
                downstream[role] += (len(stages) - index) / max(1, len(stages))
                appearances[role] += 1
    positive = [value for value in check_weight.values() if value > 0]
    check_mean = mean(positive) if positive else 1.0
    raw = {}
    for role in roles:
        outcome = check_weight[role] / check_mean if check_mean else 1.0
        position = downstream[role] / appearances[role] if appearances[role] else 0.5
        card = spec.get("role_cards", {}).get(role, {})
        critical = min(1.0, len(card.get("critical_failures", [])) / 2.0)
        raw[role] = 0.65 * outcome + 0.20 * position + 0.15 * critical
    scale = mean(raw.values()) if raw else 1.0
    return {role: value / scale for role, value in raw.items()}


def build_align_snapshot(
    history: Sequence[Mapping[str, Any]], state: Mapping[str, Any],
    employees: Mapping[str, Mapping[str, Any]], role_importance: Mapping[str, float],
) -> dict[str, Any]:
    roles = dict(state["organization"]["roles"])
    role_cards = state.get("role_cards", {})
    current_role = {employee: role for role, employee in roles.items()}
    exact: dict[tuple[str, str], list[float]] = defaultdict(list)
    family: dict[tuple[str, str], list[float]] = defaultdict(list)
    all_scores: dict[str, list[float]] = defaultdict(list)
    catastrophes: dict[str, list[bool]] = defaultdict(list)
    tool_counts: dict[str, list[bool]] = defaultdict(list)
    for episode in history:
        actors = {
            str(stage.get("role")): str(stage.get("agent_id"))
            for stage in episode.get("stages", []) if stage.get("role") and stage.get("agent_id")
        }
        role_scores = episode.get("per_role", {}).get("roles", {})
        for role, metrics in role_scores.items():
            value = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            agent = actors.get(str(role))
            if agent is None or not _number(value):
                continue
            score = max(0.0, min(10.0, float(value)))
            archetype = str(role_cards.get(role, {}).get("archetype", "specialist"))
            exact[(agent, str(role))].append(score)
            family[(agent, archetype)].append(score)
            all_scores[agent].append(score)
            catastrophes[agent].append(score <= 2.0)
        for stage in episode.get("stages", []):
            agent = str(stage.get("agent_id", ""))
            for result in stage.get("tool_results", []):
                if isinstance(result, Mapping):
                    tool_counts[agent].append(bool(result.get("ok", result.get("success", False))))

    process = _latest_process_signals(history)
    agents: dict[str, Any] = {}
    for agent_id, identity in sorted(employees.items()):
        prior = (
            ALIGN_POLICY["strong_model_prior"]
            if identity.get("model_tier") == "strong" else ALIGN_POLICY["light_model_prior"]
        )
        observed = all_scores.get(agent_id, [])
        overall = _posterior_mean(observed, prior)
        reliability = 10.0 * mean(tool_counts[agent_id]) if tool_counts.get(agent_id) else overall
        catastrophe_rate = mean(catastrophes[agent_id]) if catastrophes.get(agent_id) else 0.0
        matches = {}
        for role in roles:
            archetype = str(role_cards.get(role, {}).get("archetype", "specialist"))
            direct = exact.get((agent_id, role), [])
            related = family.get((agent_id, archetype), [])
            if direct:
                role_signal, source, evidence = _posterior_mean(direct, prior), "exact_role", len(direct)
            elif related:
                role_signal, source, evidence = _posterior_mean(related, prior) - 0.30, "role_family", len(related)
            else:
                role_signal, source, evidence = overall - 0.40, "capability_transfer", len(observed)
            resource_fit = _resource_fit(agent_id, role, state)
            style_fit = _style_fit(str(identity.get("style", "")), archetype)
            process_adjustment = _process_adjustment(process.get(agent_id, {}))
            uncertainty = 0.80 / sqrt(evidence + 1.0)
            score = (
                0.45 * overall + 0.35 * role_signal + 0.10 * reliability
                + resource_fit + style_fit + process_adjustment - uncertainty
            )
            matches[role] = {
                "score": max(0.0, min(10.0, score)), "source": source,
                "evidence_count": evidence, "overall_capability": overall,
                "role_signal": role_signal, "tool_reliability": reliability,
                "resource_fit": resource_fit, "style_fit": style_fit,
                "process_adjustment": process_adjustment, "uncertainty": uncertainty,
                "catastrophe_rate": catastrophe_rate,
            }
        agents[agent_id] = {
            "agent_id": agent_id, "model_tier": identity.get("model_tier"),
            "style": identity.get("style"), "current_role": current_role.get(agent_id),
            "overall_capability": overall, "tool_reliability": reliability,
            "catastrophe_rate": catastrophe_rate, "matches": matches,
        }
    return {
        "version": ALIGN_VERSION, "history_count": len(history),
        "role_importance": dict(role_importance), "agents": agents,
        "current_roles": roles,
    }


def build_global_align_snapshot(
    history: Sequence[Mapping[str, Any]], state: Mapping[str, Any],
    employees: Mapping[str, Mapping[str, Any]], role_importance: Mapping[str, float],
) -> dict[str, Any]:
    """Build a multidimensional matrix with an explicit personal-ability term."""
    snapshot = build_align_snapshot(history, state, employees, role_importance)
    for agent_id, agent in snapshot["agents"].items():
        personal_ability = (
            ALIGN_POLICY["strong_model_prior"]
            if employees[agent_id].get("model_tier") == "strong"
            else ALIGN_POLICY["light_model_prior"]
        )
        for role, match in agent["matches"].items():
            score = (
                GLOBAL_ALIGN_V3_POLICY["role_signal_weight"] * float(match["role_signal"])
                + GLOBAL_ALIGN_V3_POLICY["overall_capability_weight"] * float(match["overall_capability"])
                + GLOBAL_ALIGN_V3_POLICY["personal_ability_weight"] * personal_ability
                + GLOBAL_ALIGN_V3_POLICY["tool_reliability_weight"] * float(match["tool_reliability"])
                + float(match["resource_fit"]) + float(match["style_fit"])
                + float(match["process_adjustment"])
                - GLOBAL_ALIGN_V3_POLICY["uncertainty_penalty_weight"] * float(match["uncertainty"])
            )
            match["global_score"] = max(0.0, min(10.0, score))
            match["personal_ability"] = personal_ability
            match["dimensions"] = {
                "role_experience": match["role_signal"],
                "overall_capability": match["overall_capability"],
                "personal_ability": personal_ability,
                "tool_reliability": match["tool_reliability"],
                "skill_memory_fit": match["resource_fit"],
                "style_fit": match["style_fit"],
                "process_signal": match["process_adjustment"],
                "uncertainty": match["uncertainty"],
            }
    snapshot["version"] = GLOBAL_ALIGN_V3_VERSION
    return snapshot


def build_capability_first_snapshot(
    history: Sequence[Mapping[str, Any]], state: Mapping[str, Any],
    employees: Mapping[str, Mapping[str, Any]], role_importance: Mapping[str, float],
) -> dict[str, Any]:
    """Prioritize intrinsic model capacity for roles whose observed demand is high."""
    snapshot = build_align_snapshot(history, state, employees, role_importance)
    demand = _capability_role_demand(history, role_importance)
    for agent_id, agent in snapshot["agents"].items():
        personal_ability = (
            ALIGN_POLICY["strong_model_prior"]
            if employees[agent_id].get("model_tier") == "strong"
            else ALIGN_POLICY["light_model_prior"]
        )
        for role, match in agent["matches"].items():
            score = (
                CAPABILITY_FIRST_POLICY["personal_ability_weight"] * personal_ability
                + CAPABILITY_FIRST_POLICY["overall_capability_weight"] * float(match["overall_capability"])
                + CAPABILITY_FIRST_POLICY["role_signal_weight"] * float(match["role_signal"])
                + CAPABILITY_FIRST_POLICY["tool_reliability_weight"] * float(match["tool_reliability"])
                + CAPABILITY_FIRST_POLICY["resource_fit_weight"] * float(match["resource_fit"])
                + CAPABILITY_FIRST_POLICY["style_fit_weight"] * float(match["style_fit"])
                + CAPABILITY_FIRST_POLICY["process_signal_weight"] * float(match["process_adjustment"])
                - CAPABILITY_FIRST_POLICY["uncertainty_penalty_weight"] * float(match["uncertainty"])
            )
            match["global_score"] = max(0.0, min(10.0, score))
            match["personal_ability"] = personal_ability
            match["role_capability_demand"] = demand[role]
            match["dimensions"] = {
                "personal_ability": personal_ability,
                "overall_capability": match["overall_capability"],
                "role_experience_soft": match["role_signal"],
                "tool_reliability": match["tool_reliability"],
                "skill_memory_fit_soft": match["resource_fit"],
                "style_fit": match["style_fit"],
                "process_signal": match["process_adjustment"],
                "uncertainty": match["uncertainty"],
                "role_capability_demand": demand[role],
            }
    snapshot["version"] = CAPABILITY_FIRST_VERSION
    snapshot["static_role_importance"] = dict(role_importance)
    snapshot["role_importance"] = demand
    snapshot["role_capability_demand"] = demand
    return snapshot


def _capability_role_demand(
    history: Sequence[Mapping[str, Any]], role_importance: Mapping[str, float],
) -> dict[str, float]:
    """Estimate role demand from predefined importance and completed work only."""
    role_scores: dict[str, list[float]] = {role: [] for role in role_importance}
    for episode in history:
        for role, metrics in episode.get("per_role", {}).get("roles", {}).items():
            value = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            if role in role_scores and _number(value):
                role_scores[role].append(max(0.0, min(10.0, float(value))))
    raw: dict[str, float] = {}
    for role, importance in role_importance.items():
        scores = role_scores[role]
        deficit = 1.0 - (mean(scores) / 10.0) if scores else 0.35
        catastrophe_rate = mean(score <= 2.0 for score in scores) if scores else 0.0
        evidence = min(1.0, len(scores) / 4.0)
        raw[role] = float(importance) * (
            1.0 + evidence * (0.40 * deficit + 0.35 * catastrophe_rate)
        )
    scale = mean(raw.values()) if raw else 1.0
    return {role: value / scale for role, value in raw.items()}


def recommend_global_assignment(
    snapshot: Mapping[str, Any], *, excluded_assignments: Sequence[Sequence[str]] | None = None,
    policy: Mapping[str, float] | None = None,
    eligible_changed_roles: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Enumerate the five-person assignment space and return one bounded trial."""
    policy = policy or GLOBAL_ALIGN_V3_POLICY
    roles = sorted(snapshot["current_roles"])
    current = {role: str(snapshot["current_roles"][role]) for role in roles}
    agents = sorted(current.values())
    importance = snapshot["role_importance"]
    profiles = snapshot["agents"]
    excluded = {tuple(item) for item in (excluded_assignments or [])}
    observable_roles = set(eligible_changed_roles or roles)

    def value(assignment: Mapping[str, str]) -> float:
        return sum(
            float(importance[role]) * float(profiles[agent]["matches"][role]["global_score"])
            for role, agent in assignment.items()
        )

    def capacity_alignment(assignment: Mapping[str, str]) -> float:
        return sum(
            float(importance[role])
            for role, agent in assignment.items()
            if profiles[agent]["model_tier"] == "strong"
        )

    current_value = value(current)
    current_capacity_alignment = capacity_alignment(current)
    strong_count = sum(
        profiles[agent]["model_tier"] == "strong" for agent in agents
    )
    maximum_capacity_alignment = sum(
        sorted((float(value) for value in importance.values()), reverse=True)[:strong_count]
    )
    capacity_alignment_gap = maximum_capacity_alignment - current_capacity_alignment
    current_bottleneck = min(
        float(profiles[agent]["matches"][role]["global_score"])
        for role, agent in current.items()
    )
    evaluations: list[dict[str, Any]] = []
    for ordering in permutations(agents):
        assignment = dict(zip(roles, ordering))
        changed = [role for role in roles if assignment[role] != current[role]]
        if (
            not changed or len(changed) > policy["maximum_changed_roles"]
            or not set(changed) <= observable_roles
        ):
            continue
        matches = [profiles[assignment[role]]["matches"][role] for role in changed]
        hard_gate = all(
            float(match["overall_capability"]) >= policy["minimum_candidate_capability"]
            and float(match["catastrophe_rate"]) <= policy["maximum_candidate_catastrophe_rate"]
            for match in matches
        )
        transition_cost = len(changed) * policy["transition_cost_per_changed_role"]
        candidate_capacity_alignment = capacity_alignment(assignment)
        capacity_alignment_gain = candidate_capacity_alignment - current_capacity_alignment
        capacity_bonus = float(policy.get("capacity_alignment_weight", 0.0)) * capacity_alignment_gain
        predicted_gain = value(assignment) - current_value + capacity_bonus - transition_cost
        exploration_bonus = policy["exploration_uncertainty_weight"] * sum(
            float(match["uncertainty"]) for match in matches
        ) / len(matches)
        optimistic_gain = predicted_gain + exploration_bonus
        key = tuple(assignment[role] for role in roles)
        bottleneck_or_reallocation = (
            current_bottleneck < policy["bottleneck_threshold"]
            or any(
                profiles[assignment[role]]["model_tier"] == "strong"
                and float(importance[role]) > float(importance[next(
                    old_role for old_role, old_agent in current.items() if old_agent == assignment[role]
                )])
                for role in changed
            )
        )
        capacity_gate = bool(
            capacity_alignment_gap <= float(policy.get("capacity_alignment_tolerance", 0.0))
            or capacity_alignment_gain >= float(policy.get("minimum_capacity_alignment_gain", 0.0))
        )
        eligible = bool(
            hard_gate and bottleneck_or_reallocation and capacity_gate
            and predicted_gain >= policy["minimum_exploration_gain"]
            and optimistic_gain >= policy["minimum_optimistic_gain"]
            and key not in excluded
        )
        evaluations.append({
            "assignment": assignment, "assignment_key": key, "changed_roles": changed,
            "current_value": current_value, "candidate_value": value(assignment),
            "predicted_gain": predicted_gain, "exploration_bonus": exploration_bonus,
            "optimistic_gain": optimistic_gain, "transition_cost": transition_cost,
            "capacity_alignment_gain": capacity_alignment_gain,
            "capacity_alignment_gap": capacity_alignment_gap,
            "current_capacity_alignment": current_capacity_alignment,
            "candidate_capacity_alignment": candidate_capacity_alignment,
            "maximum_capacity_alignment": maximum_capacity_alignment,
            "capacity_gate": capacity_gate,
            "current_bottleneck": current_bottleneck, "hard_gate": hard_gate,
            "bottleneck_or_reallocation": bottleneck_or_reallocation,
            "eligible": eligible, "excluded": key in excluded,
        })
    eligible = [item for item in evaluations if item["eligible"]]
    if not eligible:
        return {
            "action": "keep", "reason": "GLOBAL ALIGN KEEP: no full assignment clears relaxed exploration and safety gates",
            "evaluations": evaluations,
        }
    winner = max(eligible, key=lambda item: (item["optimistic_gain"], item["predicted_gain"], item["assignment_key"]))
    return {
        "action": "global_trial", "winner": winner, "evaluations": evaluations,
        "reason": (
            f"GLOBAL ALIGN trial roles={','.join(winner['changed_roles'])}: "
            f"predicted={winner['predicted_gain']:.3f}, optimistic={winner['optimistic_gain']:.3f}"
        ),
    }


def observed_assignment_value_v3(
    history: Sequence[Mapping[str, Any]], roles: Sequence[str], importance: Mapping[str, float],
) -> dict[str, Any]:
    """Difficulty-adjusted evidence for every role changed by a global trial."""
    raw: dict[str, list[float]] = {role: [] for role in roles}
    residuals: dict[str, list[float]] = {role: [] for role in roles}
    catastrophes = 0
    episode_scores: list[float] = []
    for episode in history:
        episode_score = episode.get("score")
        if _number(episode_score):
            episode_scores.append(float(episode_score))
        role_metrics = episode.get("per_role", {}).get("roles", {})
        for role in raw:
            value = role_metrics.get(role, {}).get("normalized_score")
            if not _number(value):
                continue
            score = float(value)
            raw[role].append(score)
            catastrophes += score <= 2.0
            if _number(episode_score):
                residuals[role].append(score - float(episode_score))
    raw_means = {role: mean(values) if values else None for role, values in raw.items()}
    residual_means = {role: mean(values) if values else None for role, values in residuals.items()}
    return {
        "role_means": raw_means, "role_residual_means": residual_means,
        "weighted_raw_value": (
            sum(float(importance[role]) * float(raw_means[role]) for role in raw)
            if all(value is not None for value in raw_means.values()) else None
        ),
        "weighted_residual_value": (
            sum(float(importance[role]) * float(residual_means[role]) for role in raw)
            if all(value is not None for value in residual_means.values()) else None
        ),
        "role_observation_counts": {role: len(values) for role, values in raw.items()},
        "catastrophe_count": catastrophes,
        "episode_success_rate": (
            mean(score >= 8.0 for score in episode_scores) if episode_scores else None
        ),
    }


def recommend_pair_swap(
    snapshot: Mapping[str, Any], *,
    excluded_pairs: Sequence[tuple[str, str, str, str]] | None = None,
) -> dict[str, Any]:
    roles = dict(snapshot["current_roles"])
    importance = snapshot["role_importance"]
    agents = snapshot["agents"]
    role_names = sorted(roles)
    evaluations = []
    for left_index, left_role in enumerate(role_names):
        for right_role in role_names[left_index + 1:]:
            left_agent, right_agent = str(roles[left_role]), str(roles[right_role])
            pair_key = (left_role, left_agent, right_role, right_agent)
            left_current = agents[left_agent]["matches"][left_role]
            right_current = agents[right_agent]["matches"][right_role]
            left_after = agents[right_agent]["matches"][left_role]
            right_after = agents[left_agent]["matches"][right_role]
            current_value = importance[left_role] * left_current["score"] + importance[right_role] * right_current["score"]
            candidate_value = importance[left_role] * left_after["score"] + importance[right_role] * right_after["score"]
            gain = candidate_value - current_value - 2.0 * ALIGN_POLICY["transition_cost_per_role"]
            bottleneck = min(left_current["score"], right_current["score"])
            hard_gate = all(
                match["overall_capability"] >= ALIGN_POLICY["minimum_candidate_capability"]
                and match["catastrophe_rate"] <= ALIGN_POLICY["maximum_candidate_catastrophe_rate"]
                for match in (left_after, right_after)
            )
            previously_failed = pair_key in (excluded_pairs or set())
            eligible = bool(
                hard_gate and bottleneck < ALIGN_POLICY["bottleneck_threshold"]
                and gain >= ALIGN_POLICY["minimum_pair_gain"] and not previously_failed
            )
            evaluations.append({
                "left_role": left_role, "right_role": right_role,
                "left_agent": left_agent, "right_agent": right_agent,
                "current_value": current_value, "candidate_value": candidate_value,
                "predicted_gain": gain, "bottleneck_score": bottleneck,
                "hard_gate": hard_gate, "eligible": eligible,
                "pair_key": pair_key, "previously_failed": previously_failed,
                "left_after": deepcopy(left_after), "right_after": deepcopy(right_after),
            })
    eligible = [item for item in evaluations if item["eligible"]]
    if not eligible:
        return {"action": "keep", "reason": "ALIGN KEEP: no pair clears bottleneck, risk, and net-gain gates", "evaluations": evaluations}
    winner = max(eligible, key=lambda item: (item["predicted_gain"], item["left_role"], item["right_role"]))
    return {
        "action": "trial_swap", "reason": (
            f"ALIGN trial {winner['left_role']}<->{winner['right_role']}: "
            f"importance-weighted gain={winner['predicted_gain']:.3f}, bottleneck={winner['bottleneck_score']:.3f}"
        ), "winner": winner, "evaluations": evaluations,
    }


def observed_pair_value(
    history: Sequence[Mapping[str, Any]], role_a: str, role_b: str,
    importance: Mapping[str, float],
) -> dict[str, Any]:
    values: dict[str, list[float]] = {role_a: [], role_b: []}
    catastrophes = 0
    for episode in history:
        roles = episode.get("per_role", {}).get("roles", {})
        for role in values:
            metrics = roles.get(role, {})
            value = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            if _number(value):
                score = float(value)
                values[role].append(score)
                catastrophes += score <= 2.0
    means = {role: mean(scores) if scores else None for role, scores in values.items()}
    if any(value is None for value in means.values()):
        weighted = None
    else:
        weighted = sum(float(importance[role]) * float(means[role]) for role in values)
    return {
        "role_means": means, "weighted_value": weighted,
        "observation_count": sum(len(scores) for scores in values.values()),
        "catastrophe_count": catastrophes,
    }


def observed_pair_value_v2(
    history: Sequence[Mapping[str, Any]], role_a: str, role_b: str,
    importance: Mapping[str, float],
) -> dict[str, Any]:
    """Measure pair outcomes while controlling for each task's team difficulty.

    The residual is the role score minus the episode hard score. It uses only
    completed growth tasks and prevents a harder later business phase from
    automatically looking like a failed reassignment.
    """
    raw: dict[str, list[float]] = {role_a: [], role_b: []}
    residuals: dict[str, list[float]] = {role_a: [], role_b: []}
    catastrophes = 0
    for episode in history:
        episode_score = episode.get("score")
        roles = episode.get("per_role", {}).get("roles", {})
        for role in raw:
            metrics = roles.get(role, {})
            value = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            if not _number(value):
                continue
            score = float(value)
            raw[role].append(score)
            catastrophes += score <= 2.0
            if _number(episode_score):
                residuals[role].append(score - float(episode_score))
    raw_means = {role: mean(scores) if scores else None for role, scores in raw.items()}
    residual_means = {
        role: mean(scores) if scores else None for role, scores in residuals.items()
    }
    complete_raw = all(value is not None for value in raw_means.values())
    complete_residual = all(value is not None for value in residual_means.values())
    return {
        "role_means": raw_means,
        "role_residual_means": residual_means,
        "weighted_raw_value": (
            sum(float(importance[role]) * float(raw_means[role]) for role in raw)
            if complete_raw else None
        ),
        "weighted_residual_value": (
            sum(float(importance[role]) * float(residual_means[role]) for role in raw)
            if complete_residual else None
        ),
        "role_observation_counts": {role: len(scores) for role, scores in raw.items()},
        "observation_count": sum(len(scores) for scores in raw.values()),
        "catastrophe_count": catastrophes,
    }


def _posterior_mean(values: Sequence[float], prior: float) -> float:
    weight = ALIGN_POLICY["prior_weight"]
    return (prior * weight + sum(values)) / (weight + len(values))


def _resource_fit(agent_id: str, role: str, state: Mapping[str, Any]) -> float:
    skill = any(
        item.get("owner") == agent_id and item.get("status") in {"operational", "repeatable"}
        and (not item.get("target_roles") or role in item.get("target_roles", []))
        for item in state.get("skills", {}).values()
    )
    memory = any(
        item.get("owner") == agent_id and item.get("status") == "active"
        and (item.get("scope") != "role" or role in item.get("target_roles", []))
        for item in state.get("memories", {}).values()
    )
    return 0.35 * skill + 0.20 * memory


def _style_fit(style: str, archetype: str) -> float:
    preferred = {
        "coordination": "leader", "domain_veteran": "specialist",
        "structured_planning": "planner", "adaptive_execution": "executor",
        "precision_review": "reviewer",
    }
    return 0.35 if preferred.get(style) == archetype else 0.0


def _latest_process_signals(history: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    for episode in reversed(history):
        signals = episode.get("review_signals", {}).get("profile_signals")
        if isinstance(signals, Mapping):
            return signals
    return {}


def _process_adjustment(signal: Mapping[str, Any]) -> float:
    values = [
        float(value) for key in ("peer_mean", "judge_mean")
        if _number(value := signal.get(key))
    ]
    if not values:
        return 0.0
    centered = (mean(values) - 5.0) / 5.0 * ALIGN_POLICY["process_signal_bound"]
    return max(-ALIGN_POLICY["process_signal_bound"], min(ALIGN_POLICY["process_signal_bound"], centered))


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


__all__ = [
    "ALIGN_POLICY", "ALIGN_VERSION", "ALIGN_V2_POLICY", "ALIGN_V2_VERSION",
    "GLOBAL_ALIGN_V3_POLICY", "GLOBAL_ALIGN_V3_VERSION",
    "CAPABILITY_FIRST_POLICY", "CAPABILITY_FIRST_VERSION",
    "CAPABILITY_FIRST_V02_POLICY", "CAPABILITY_FIRST_V02_VERSION",
    "build_align_snapshot", "compute_role_importance", "observed_pair_value",
    "observed_pair_value_v2", "recommend_pair_swap", "build_global_align_snapshot",
    "recommend_global_assignment", "observed_assignment_value_v3",
]
