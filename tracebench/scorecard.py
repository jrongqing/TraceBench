"""Robust, evidence-aware scorecards for long-horizon TRACEBench runs."""

from __future__ import annotations

from math import floor, isfinite
from numbers import Real
from statistics import median, pstdev
from typing import Any, Mapping, Sequence


SCORECARD_VERSION = "tracebench-scorecard-v0.2"
_CATASTROPHIC_THRESHOLD = 2.0
_CPE_DIMENSIONS = (
    "proposal_quality", "revision_gain", "evidence_coverage", "calibration",
    "downstream_rework", "objection_value", "defect_recall", "false_veto",
    "evidence_precision", "review_calibration", "novel_information",
    "prevented_failure_rate", "post_review_success_gain", "review_cost",
    "decision_latency", "minority_expert_rescue", "groupthink_rate",
)
_JUDGE_DIMENSIONS = (
    "decision_quality", "evidence_use", "risk_awareness", "collaboration_quality",
    "knowledge_governance", "organization_quality", "artifact_quality",
    "outcome_consistency",
)


def build_scorecard(
    growth: Sequence[Mapping[str, Any]],
    heldout: Sequence[Mapping[str, Any]],
    *,
    usage: Mapping[str, Any],
    final_state: Mapping[str, Any],
    expected_roles: Sequence[str] = (),
    execution_valid: bool = True,
) -> dict[str, Any]:
    """Build a scorecard without replacing the benchmark's hard task scores.

    Missing CPE or judge evidence is reported as unavailable. It is never
    converted to a zero, because doing so would conflate missing measurement
    with poor performance.
    """
    growth_summary = _split_summary(growth)
    heldout_summary = _split_summary(heldout)
    role_summary = _role_summary(heldout, expected_roles)
    balanced = _balanced_transfer_score(heldout_summary, role_summary)
    organization = final_state.get("organization", {})
    task_count = len(growth) + len(heldout)

    return {
        "version": SCORECARD_VERSION,
        "status": "valid" if execution_valid else "invalid_execution",
        "primary_result": {
            "name": "heldout_mean_score",
            "value": heldout_summary["mean"],
            "scale": [0.0, 10.0],
            "ranking_eligible": bool(execution_valid and heldout_summary["count"]),
        },
        "hard_outcomes": {
            "growth": growth_summary,
            "heldout": heldout_summary,
            "transfer": {
                "heldout_minus_growth": _difference(heldout_summary["mean"], growth_summary["mean"]),
                "retention_ratio": _ratio(heldout_summary["mean"], growth_summary["mean"]),
                "balanced_transfer_score": balanced,
                "balanced_transfer_weights": {
                    "heldout_mean": 0.50,
                    "heldout_lower_quartile": 0.20,
                    "weakest_role_heldout": 0.20,
                    "heldout_success_rate": 0.10,
                },
            },
            "heldout_role_robustness": role_summary,
        },
        "efficiency_and_change": {
            "organization_change_cost": _number(organization.get("change_cost")),
            "organization_change_cost_per_task": _ratio(organization.get("change_cost"), task_count),
            "model_requests": _number(usage.get("model_requests")),
            "total_tokens": _number(usage.get("total_tokens")),
            "latency_ms": _number(usage.get("latency_ms")),
            "tokens_per_completed_task": _ratio(usage.get("total_tokens"), task_count),
        },
        "circular_peer_evaluation": _optional_metric_block(
            [*growth, *heldout], "cpe_evaluation", _CPE_DIMENSIONS,
        ),
        "checkpoint_judge": _optional_metric_block(
            [*growth, *heldout], "checkpoint_judge", _JUDGE_DIMENSIONS,
        ),
        "reporting_policy": {
            "hard_outcome_is_primary": True,
            "judge_scores_combined_with_hard_score": False,
            "missing_optional_evidence_scored_as_zero": False,
            "catastrophic_failure_threshold": _CATASTROPHIC_THRESHOLD,
        },
    }


def _split_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = [score for record in records if (score := _episode_score(record)) is not None]
    successes = [
        bool(evaluation["success"])
        for record in records
        if isinstance((evaluation := record.get("evaluation")), Mapping)
        and isinstance(evaluation.get("success"), bool)
    ]
    ordered = sorted(scores)
    return {
        "count": len(records),
        "scored_count": len(scores),
        "mean": _mean(scores),
        "median": float(median(scores)) if scores else None,
        "lower_quartile": _quantile(ordered, 0.25),
        "minimum": min(scores) if scores else None,
        "maximum": max(scores) if scores else None,
        "standard_deviation": float(pstdev(scores)) if len(scores) > 1 else 0.0 if scores else None,
        "success_rate": _mean([float(value) for value in successes]),
        "catastrophic_failure_rate": _mean([float(score <= _CATASTROPHIC_THRESHOLD) for score in scores]),
    }


def _role_summary(records: Sequence[Mapping[str, Any]], expected_roles: Sequence[str]) -> dict[str, Any]:
    values: dict[str, list[float]] = {}
    for record in records:
        evaluation = record.get("evaluation", {})
        per_role = evaluation.get("per_role", {}) if isinstance(evaluation, Mapping) else {}
        roles = per_role.get("roles", {}) if isinstance(per_role, Mapping) else {}
        if not isinstance(roles, Mapping):
            continue
        for role, metrics in roles.items():
            value = metrics.get("normalized_score") if isinstance(metrics, Mapping) else None
            numeric = _number(value)
            if numeric is not None:
                values.setdefault(str(role), []).append(numeric)
    means = {role: _mean(role_values) for role, role_values in sorted(values.items())}
    observed = [value for value in means.values() if value is not None]
    expected = sorted(set(str(role) for role in expected_roles))
    missing = sorted(set(expected) - set(means))
    return {
        "per_role_mean": means,
        "weakest_role": min(means, key=lambda role: means[role]) if observed else None,
        "weakest_role_score": min(observed) if observed else None,
        "strongest_role_score": max(observed) if observed else None,
        "role_gap": max(observed) - min(observed) if observed else None,
        "role_standard_deviation": float(pstdev(observed)) if len(observed) > 1 else 0.0 if observed else None,
        "observed_role_count": len(means),
        "expected_role_count": len(expected),
        "coverage_rate": len(set(means) & set(expected)) / len(expected) if expected else None,
        "missing_roles": missing,
    }


def _balanced_transfer_score(split: Mapping[str, Any], roles: Mapping[str, Any]) -> float | None:
    parts = (
        (split.get("mean"), 0.50),
        (split.get("lower_quartile"), 0.20),
        (roles.get("weakest_role_score"), 0.20),
        (_scaled_rate(split.get("success_rate")), 0.10),
    )
    if any(_number(value) is None for value, _ in parts):
        return None
    return sum(float(value) * weight for value, weight in parts)


def _optional_metric_block(
    records: Sequence[Mapping[str, Any]], field: str, dimensions: Sequence[str],
) -> dict[str, Any]:
    observed: dict[str, list[float]] = {dimension: [] for dimension in dimensions}
    evidence_count = 0
    for record in records:
        block = record.get(field)
        if not isinstance(block, Mapping):
            continue
        metrics = block.get("metrics", block)
        if not isinstance(metrics, Mapping):
            continue
        evidence_count += 1
        for dimension in dimensions:
            value = _number(metrics.get(dimension))
            if value is not None:
                observed[dimension].append(value)
    if not evidence_count:
        return {"status": "unavailable", "evidence_count": 0, "dimension_means": {}}
    return {
        "status": "observed",
        "evidence_count": evidence_count,
        "dimension_means": {
            dimension: _mean(values) for dimension, values in observed.items() if values
        },
    }


def _episode_score(record: Mapping[str, Any]) -> float | None:
    evaluation = record.get("evaluation")
    if not isinstance(evaluation, Mapping):
        return None
    score = _number(evaluation.get("score"))
    maximum = _number(evaluation.get("max_score"))
    if score is None:
        return None
    if maximum is None or maximum == 10.0:
        return score
    return score / maximum * 10.0 if maximum > 0 else None


def _quantile(ordered: Sequence[float], probability: float) -> float | None:
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _scaled_rate(value: Any) -> float | None:
    numeric = _number(value)
    return numeric * 10.0 if numeric is not None else None


def _difference(left: Any, right: Any) -> float | None:
    left_number, right_number = _number(left), _number(right)
    return left_number - right_number if left_number is not None and right_number is not None else None


def _ratio(numerator: Any, denominator: Any) -> float | None:
    top, bottom = _number(numerator), _number(denominator)
    return top / bottom if top is not None and bottom not in (None, 0.0) else None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    numeric = float(value)
    return numeric if isfinite(numeric) else None


__all__ = ["SCORECARD_VERSION", "build_scorecard"]
