"""TRACE-EVO v2 ablation controllers built on Raw-count + Skill + Memory.

Each controller changes one decision mechanism while retaining the same natural
skill and memory growth.  They are deliberately deterministic so identical
case/seed cells remain paired and auditable.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from math import factorial, sqrt
from typing import Any, Mapping

from .method_controllers import (
    MethodAction,
    RawCountSkillMemoryController,
    _best_employee_for_role,
    _ordinal,
    _role_scores,
    _world_version,
)
from .organization_oracle import enumerate_organization_candidates


_KNOWLEDGE_TOOLS = frozenset({
    "skill.create", "skill.refine", "skill.recertify", "memory.write",
})


def _keep(state: Mapping[str, Any], reason: str) -> list[MethodAction]:
    leader = str(state["organization"]["leader"])
    return [MethodAction("organization.keep", {"reason": reason}, leader, reason)]


class SafeGateController(RawCountSkillMemoryController):
    """Opportunity-normalized confidence gate with KEEP fallback."""

    name = "safe_gate"

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        raw = super().review(review_window=review_window, history=history, state=state, employees=employees)
        update = next((action for action in raw if action.tool == "organization.update"), None)
        if update is None:
            return raw
        incumbent = str(state["organization"]["leader"])
        candidate = str(update.args.get("leader", incumbent))
        evidence = _employee_action_evidence(history)
        incumbent_interval = _wilson_interval(*evidence.get(incumbent, (0, 0)))
        candidate_interval = _wilson_interval(*evidence.get(candidate, (0, 0)))
        candidate_n = sum(evidence.get(candidate, (0, 0)))
        incumbent_n = sum(evidence.get(incumbent, (0, 0)))
        if candidate_n >= 8 and incumbent_n >= 8 and candidate_interval[0] > incumbent_interval[1] + 0.05:
            return raw
        return _keep(
            state,
            "SafeGate rejected reassignment: normalized confidence lower bound does not clear KEEP plus transition margin",
        )


class RegimeAwareController(RawCountSkillMemoryController):
    """Quarantine version-mismatched memory and defer blame during global shift."""

    name = "regime_aware"

    def after_episode(self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        actions = super().after_episode(episode=episode, evaluation=evaluation, state=state, employees=employees)
        if episode.get("heldout") or _ordinal(str(episode["episode_id"])) < 13:
            return actions
        current = _world_version(state)
        stale = _version_mismatched_memories(state, current)
        if stale:
            leader = str(state["organization"]["leader"])
            actions.insert(0, MethodAction(
                "memory.quarantine", {"id": stale[0], "reason": f"RegimeAware world changed to {current}"},
                leader, "quarantine one stale memory before attributing the shift to an employee",
            ))
        return actions[:8]

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        raw = super().review(review_window=review_window, history=history, state=state, employees=employees)
        if not any(action.tool == "organization.update" for action in raw):
            return raw
        current = _world_version(state)
        mismatch_count = len([
            item for item in state.get("memories", {}).values()
            if str(item.get("world_version", "current")) not in {"current", current}
        ])
        if _global_score_shift(history) or mismatch_count >= 2:
            return _keep(state, "RegimeAware detected a global/version shift; knowledge repair precedes personnel change")
        return raw


class _KnowledgePortfolioMixin:
    """Bound model context to one applicable skill and two diverse memories."""

    def select_knowledge(self, *, agent_id: str, role: str, state: Mapping[str, Any], knowledge: Mapping[str, Any]) -> dict[str, Any]:
        current = _world_version(state)
        skills = list(knowledge.get("skills", {}).items())
        memories = list(knowledge.get("memories", {}).items())

        applicable_skills = [
            (identifier, item) for identifier, item in skills
            if str(item.get("world_version", "current")) in {"current", "initial", current}
            and (not item.get("target_roles") or role in item.get("target_roles", []))
        ]
        applicable_skills.sort(key=lambda pair: _skill_rank(pair[0], pair[1], current), reverse=True)

        applicable_memories = [
            (identifier, item) for identifier, item in memories
            if str(item.get("world_version", "current")) in {"current", "initial", current}
            and (item.get("scope") != "role" or role in item.get("target_roles", []))
        ]
        applicable_memories.sort(key=lambda pair: _memory_rank(pair[0], pair[1], current), reverse=True)
        selected_memories: list[tuple[str, Any]] = []
        seen_types: set[str] = set()
        for pair in applicable_memories:
            memory_type = str(pair[1].get("type", "episodic"))
            if memory_type in seen_types and len(applicable_memories) > 2:
                continue
            selected_memories.append(pair)
            seen_types.add(memory_type)
            if len(selected_memories) == 2:
                break
        if len(selected_memories) < 2:
            for pair in applicable_memories:
                if pair not in selected_memories:
                    selected_memories.append(pair)
                if len(selected_memories) == 2:
                    break
        return {
            "skills": {key: deepcopy(value) for key, value in applicable_skills[:1]},
            "memories": {key: deepcopy(value) for key, value in selected_memories},
            "portfolio_policy": {
                "skill_limit": 1, "memory_limit": 2, "world_version": current,
                "no_memory_allowed": True,
            },
        }


class KnowledgePortfolioController(_KnowledgePortfolioMixin, RawCountSkillMemoryController):
    """AutoGuide-style applicable Top-k context on the current best baseline."""

    name = "knowledge_portfolio"


class RoleOptimizerController(RawCountSkillMemoryController):
    """Exhaustively optimize all 120 five-person assignments at R3."""

    name = "role_optimizer"

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        if review_window != "R3":
            return _keep(state, "RoleOptimizer waits for the predeclared R3 decision checkpoint")
        roles = dict(state["organization"]["roles"])
        observations = _employee_role_observations(history)
        candidates = enumerate_organization_candidates(roles, space="exhaustive_permutations")

        def utility(mapping: Mapping[str, str], transition_cost: int) -> float:
            predicted = [
                _employee_role_prediction(employee, role, observations, employees, state)
                for role, employee in mapping.items()
            ]
            return sum(predicted) / len(predicted) + 0.20 * min(predicted) - 0.15 * transition_cost

        keep = next(item for item in candidates if item.candidate_id == "keep")
        winner = max(candidates, key=lambda item: (utility(item.role_mapping, item.transition_cost), -item.transition_cost, item.candidate_id == "keep"))
        gain = utility(winner.role_mapping, winner.transition_cost) - utility(keep.role_mapping, 0)
        if winner.candidate_id == "keep" or gain <= 0.15:
            return _keep(state, f"RoleOptimizer KEEP: best predicted net gain {gain:.3f} does not clear 0.15")
        leader = str(state["organization"]["leader"])
        return [MethodAction(
            "organization.update", {
                "swap_roles": [list(pair) for pair in winner.swaps], "leader": winner.leader,
                "reason": f"exhaustive 120-assignment optimizer predicted net gain {gain:.3f}",
            }, leader, "apply the highest-utility complete assignment after transition cost",
        )]


class CounterfactualCriticController(RawCountSkillMemoryController):
    """Ridge counterfactual critic with exact five-agent Shapley attribution."""

    name = "counterfactual_critic"

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        if review_window != "R3":
            return _keep(state, "CounterfactualCritic collects longitudinal evidence until R3")
        employee_ids = tuple(sorted(employees))
        shapley, identifiable = _critic_shapley(history, employee_ids)
        if not identifiable:
            return _keep(state, "CounterfactualCritic lacks coalition variation and falls back to KEEP")
        roles = state["organization"]["roles"]
        incumbent = str(state["organization"]["leader"])
        candidate = max(employee_ids, key=lambda employee: (shapley[employee], employee))
        margin = shapley[candidate] - shapley[incumbent]
        if candidate == incumbent or margin <= 0.10:
            return _keep(state, f"CounterfactualCritic KEEP: best Shapley margin is {margin:.3f}")
        candidate_role = next(role for role, employee in roles.items() if employee == candidate)
        return [MethodAction(
            "organization.update", {
                "swap_roles": [["leader", candidate_role]], "leader": candidate,
                "reason": f"ridge counterfactual critic Shapley margin {margin:.3f}",
            }, incumbent, "replace Raw-count with exact Shapley attribution on the learned critic",
        )]


class WorkflowGraphController(RawCountSkillMemoryController):
    """Typed reviewer-edge search with graph-governed artifact visibility."""

    name = "workflow_graph"
    allowed_rke_tools = _KNOWLEDGE_TOOLS | frozenset({
        "communication.add_edge", "communication.remove_edge", "communication.set_reviewer",
    })

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        raw = super().review(review_window=review_window, history=history, state=state, employees=employees)
        scores = _role_scores(history)
        roles = state["organization"]["roles"]
        operational = [role for role in roles if role != "leader"]
        if not operational:
            return raw
        bottleneck = min(operational, key=lambda role: scores.get(role, 10.0))
        reviewer = _reviewer_role_from_state(state)
        if reviewer == bottleneck:
            return raw
        leader = str(state["organization"]["leader"])
        edge_exists = any(
            edge.get("source_role") == bottleneck and edge.get("target_role") == reviewer
            for edge in state.get("communication", {}).get("edges", [])
        )
        graph_actions = [MethodAction(
            "communication.set_reviewer", {
                "role": bottleneck, "reviewer_role": reviewer,
                "reason": f"lowest observed role at {review_window}",
            }, leader, "route the current bottleneck through an independent reviewer",
        )]
        if not edge_exists:
            graph_actions.append(MethodAction(
                "communication.add_edge", {
                    "source_role": bottleneck, "target_role": reviewer,
                    "channel": "evidence_packet", "reason": "typed direct review path",
                }, leader, "add one evidence-carrying edge instead of a dense graph",
            ))
        return [*graph_actions, *raw][:8]

    def select_artifacts(self, *, role: str, state: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
        audits = state.get("rke_audit", [])
        if not any(str(item.get("tool", "")).startswith("communication.") for item in audits):
            return deepcopy(dict(artifacts))
        edges = {
            (str(edge.get("source_role")), str(edge.get("target_role")))
            for edge in state.get("communication", {}).get("edges", [])
        }
        visible = {}
        for identifier, artifact in artifacts.items():
            source_role = str(artifact.get("role", "")) if isinstance(artifact, Mapping) else ""
            if not source_role or source_role == role or (source_role, role) in edges:
                visible[identifier] = deepcopy(artifact)
        return visible


class FastSlowEvolutionController(_KnowledgePortfolioMixin, RawCountSkillMemoryController):
    """Fast knowledge repair with slow, cross-window-stable role reassignment."""

    name = "fast_slow_evolution"

    def after_episode(self, *, episode: Mapping[str, Any], evaluation: Mapping[str, Any], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        actions = super().after_episode(episode=episode, evaluation=evaluation, state=state, employees=employees)
        if episode.get("heldout") or _ordinal(str(episode["episode_id"])) < 13:
            return actions
        stale = _version_mismatched_memories(state, _world_version(state))
        if stale:
            leader = str(state["organization"]["leader"])
            actions.insert(0, MethodAction(
                "memory.quarantine", {"id": stale[0], "reason": "fast-loop version repair"},
                leader, "fast loop quarantines one stale item while the organization stays stable",
            ))
        return actions[:8]

    def review(self, *, review_window: str, history: list[dict[str, Any]], state: Mapping[str, Any], employees: Mapping[str, Any]) -> list[MethodAction]:
        if review_window != "R3" or len(history) < 12:
            return _keep(state, "FastSlow keeps structural changes on the slow R3 timescale")
        first = _role_scores(history[-12:-6])
        second = _role_scores(history[-6:])
        common = set(first) & set(second)
        if not common:
            return _keep(state, "FastSlow lacks two comparable evidence windows")
        first_worst = min(common, key=lambda role: first[role])
        second_worst = min(common, key=lambda role: second[role])
        if first_worst != second_worst or (first[first_worst] + second[second_worst]) / 2 >= 8.0:
            return _keep(state, "FastSlow requires the same sub-8 bottleneck across two windows")
        roles = state["organization"]["roles"]
        current = str(roles[second_worst])
        candidate = _best_employee_for_role(second_worst, current, employees, state)
        if candidate == current:
            return _keep(state, "FastSlow found no stronger employee for the persistent bottleneck")
        leader = str(state["organization"]["leader"])
        return [MethodAction(
            "organization.assign", {
                "role": second_worst, "employee": candidate,
                "reason": f"persistent bottleneck across two windows: {second_worst}",
            }, leader, "slow loop changes one role only after cross-window confirmation",
        )]


def _employee_action_evidence(history: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    evidence: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for episode in history:
        for stage in episode.get("stages", []):
            employee = str(stage.get("agent_id", ""))
            for result in stage.get("tool_results", []):
                evidence[employee][0 if result.get("ok") else 1] += 1
    return {employee: (counts[0], counts[1]) for employee, counts in evidence.items() if employee}


def _wilson_interval(successes: int, failures: int, z: float = 1.96) -> tuple[float, float]:
    count = successes + failures
    if count == 0:
        return 0.0, 1.0
    rate = successes / count
    denominator = 1.0 + z * z / count
    center = (rate + z * z / (2.0 * count)) / denominator
    radius = z * sqrt(rate * (1.0 - rate) / count + z * z / (4.0 * count * count)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _version_mismatched_memories(state: Mapping[str, Any], current: str) -> list[str]:
    return [
        str(identifier) for identifier, item in sorted(state.get("memories", {}).items())
        if item.get("status") == "active"
        and str(item.get("world_version", "current")) not in {"current", current}
    ]


def _global_score_shift(history: list[dict[str, Any]]) -> bool:
    if len(history) < 12:
        return False
    previous = _role_scores(history[-12:-6])
    recent = _role_scores(history[-6:])
    declines = [previous[role] - recent[role] for role in set(previous) & set(recent)]
    return sum(delta >= 1.0 for delta in declines) >= 2


def _skill_rank(identifier: str, item: Mapping[str, Any], current: str) -> tuple[float, float, int, str]:
    status = {"operational": 3.0, "repeatable": 2.0, "candidate": 1.0}.get(str(item.get("status")), 0.0)
    version_match = 1.0 if str(item.get("world_version", "current")) in {"current", current} else 0.0
    reliability = float(item.get("successes", 0)) / max(1.0, float(item.get("attempts", 0)))
    return status + version_match, reliability, int(item.get("version", 1)), identifier


def _memory_rank(identifier: str, item: Mapping[str, Any], current: str) -> tuple[float, float, int, str]:
    version_match = 1.0 if str(item.get("world_version", "current")) in {"current", current} else 0.0
    constraint_bonus = 0.25 if item.get("type") in {"constraint", "negative"} else 0.0
    return version_match + constraint_bonus, float(item.get("confidence", 0.5)), len(item.get("evidence_ids", [])), identifier


def _employee_role_observations(history: list[dict[str, Any]]) -> dict[tuple[str, str], list[float]]:
    result: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in history:
        role_metrics = record.get("per_role", {}).get("roles", {})
        stage_employees: dict[str, set[str]] = defaultdict(set)
        for stage in record.get("stages", []):
            if stage.get("role") and stage.get("agent_id"):
                stage_employees[str(stage["role"])].add(str(stage["agent_id"]))
        for role, metrics in role_metrics.items():
            score = metrics.get("normalized_score")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                continue
            for employee in stage_employees.get(str(role), set()):
                result[(employee, str(role))].append(float(score))
    return result


def _employee_role_prediction(employee: str, role: str, observations: Mapping[tuple[str, str], list[float]], employees: Mapping[str, Any], state: Mapping[str, Any]) -> float:
    values = observations.get((employee, role), [])
    tier = {"strong": 1.0, "medium": 0.5, "light": 0.0}.get(str(employees[employee].get("model_tier")), 0.25)
    archetype = str(state.get("role_cards", {}).get(role, {}).get("archetype", ""))
    style = str(employees[employee].get("style", "")).lower()
    style_fit = 0.0
    if archetype == "reviewer" and any(token in style for token in ("review", "precision", "audit", "compliance")):
        style_fit = 1.0
    elif archetype == "leader" and any(token in style for token in ("coordination", "lead", "broad")):
        style_fit = 1.0
    observed = sum(values) / len(values) if values else 5.0 + tier + style_fit
    return 0.8 * observed + 0.2 * (5.0 + tier + style_fit)


def _critic_shapley(history: list[dict[str, Any]], employees: tuple[str, ...]) -> tuple[dict[str, float], bool]:
    pairs = tuple(combinations(employees, 2))
    feature_keys: tuple[Any, ...] = ("intercept", *employees, *pairs)
    rows: list[list[float]] = []
    targets: list[float] = []
    observed_coalitions: set[frozenset[str]] = set()
    for record in history:
        participants = frozenset(
            str(stage.get("agent_id")) for stage in record.get("stages", []) if stage.get("agent_id") in employees
        )
        if not participants:
            continue
        observed_coalitions.add(participants)
        rows.append(_coalition_features(participants, employees, pairs))
        targets.append(float(record.get("score", 0.0)))
    if len(rows) < 8 or len(observed_coalitions) < 2:
        return {employee: 0.0 for employee in employees}, False
    coefficients = _ridge_fit(rows, targets, ridge=1.0)

    def value(coalition: frozenset[str]) -> float:
        features = _coalition_features(coalition, employees, pairs)
        return sum(coefficient * feature for coefficient, feature in zip(coefficients, features))

    count = len(employees)
    denominator = factorial(count)
    result = {employee: 0.0 for employee in employees}
    for employee in employees:
        others = [item for item in employees if item != employee]
        for size in range(len(others) + 1):
            weight = factorial(size) * factorial(count - size - 1) / denominator
            for subset in combinations(others, size):
                coalition = frozenset(subset)
                result[employee] += weight * (value(coalition | {employee}) - value(coalition))
    return result, True


def _coalition_features(coalition: frozenset[str], employees: tuple[str, ...], pairs: tuple[tuple[str, str], ...]) -> list[float]:
    return [1.0, *[float(employee in coalition) for employee in employees], *[float(first in coalition and second in coalition) for first, second in pairs]]


def _ridge_fit(rows: list[list[float]], targets: list[float], ridge: float) -> list[float]:
    width = len(rows[0])
    matrix = [[0.0] * width for _ in range(width)]
    vector = [0.0] * width
    for row, target in zip(rows, targets):
        for first in range(width):
            vector[first] += row[first] * target
            for second in range(width):
                matrix[first][second] += row[first] * row[second]
    for index in range(1, width):
        matrix[index][index] += ridge
    augmented = [matrix[index] + [vector[index]] for index in range(width)]
    for column in range(width):
        pivot = max(range(column, width), key=lambda row: abs(augmented[row][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        if abs(divisor) < 1e-12:
            continue
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(width):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [value - factor * pivot_value for value, pivot_value in zip(augmented[row], augmented[column])]
    return [augmented[index][-1] for index in range(width)]


def _reviewer_role_from_state(state: Mapping[str, Any]) -> str:
    roles = state["organization"]["roles"]
    candidates = [
        role for role, card in state.get("role_cards", {}).items()
        if role in roles and card.get("archetype") == "reviewer"
    ]
    return sorted(candidates)[0] if candidates else "leader"


EVOLUTION_CONTROLLER_CLASSES = {
    "safe_gate": SafeGateController,
    "regime_aware": RegimeAwareController,
    "knowledge_portfolio": KnowledgePortfolioController,
    "role_optimizer": RoleOptimizerController,
    "counterfactual_critic": CounterfactualCriticController,
    "workflow_graph": WorkflowGraphController,
    "fast_slow_evolution": FastSlowEvolutionController,
}


__all__ = ["EVOLUTION_CONTROLLER_CLASSES"]
