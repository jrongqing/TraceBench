"""Strict end-to-end scorecard used for TRACEBench difficulty calibration.

This module intentionally does not replace the frozen v0.2 scorecard.  It
rescales saved episode outcomes so a broken stage cannot be hidden by points
earned in otherwise independent stages.
"""

from __future__ import annotations

from math import prod
from statistics import mean
from typing import Any, Mapping, Sequence


SCORECARD_VERSION = "tracebench-scorecard-v0.3-calibration"
_GEOMETRIC_FLOOR = 0.05
_TERMINAL_FAILURE_CAP = 4.0
_EMPTY_STAGE_CAP = 2.0


def score_episode_strict(
    record: Mapping[str, Any], episode_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one saved episode with end-to-end stage and terminal gates."""
    evaluation = _mapping(record.get("evaluation"), "record.evaluation")
    observed_checks = {
        str(item["check_id"]): item
        for item in _sequence(evaluation.get("checks"), "evaluation.checks")
    }
    spec_checks = _sequence(episode_spec.get("checks"), "episode_spec.checks")
    stages = _sequence(episode_spec.get("stages"), "episode_spec.stages")
    if not stages or not spec_checks:
        raise ValueError("strict scoring requires non-empty stages and checks")

    stage_ratios: dict[str, float] = {}
    for stage in stages:
        stage_id = str(stage["stage_id"])
        checks = [item for item in spec_checks if str(item.get("owner_stage_id")) == stage_id]
        if not checks:
            continue
        total_weight = sum(_weight(item) for item in checks)
        passed_weight = sum(
            _weight(item)
            for item in checks
            if observed_checks.get(str(item["check_id"]), {}).get("passed") is True
        )
        stage_ratios[stage_id] = passed_weight / total_weight
    if not stage_ratios:
        raise ValueError("no checks could be assigned to an episode stage")

    raw_score = float(evaluation.get("score", 0.0))
    max_score = float(evaluation.get("max_score", 10.0))
    if max_score <= 0:
        raise ValueError("evaluation.max_score must be positive")
    raw_ratio = min(1.0, max(0.0, raw_score / max_score))
    geometric_stage_ratio = prod(
        max(value, _GEOMETRIC_FLOOR) for value in stage_ratios.values()
    ) ** (1.0 / len(stage_ratios))
    strict_score = 10.0 * (0.40 * raw_ratio + 0.60 * geometric_stage_ratio)

    gates: list[str] = []
    terminal_stage_id = str(stages[-1]["stage_id"])
    terminal_checks = [
        item for item in spec_checks
        if str(item.get("owner_stage_id")) == terminal_stage_id
    ]
    if terminal_checks and not all(
        observed_checks.get(str(item["check_id"]), {}).get("passed") is True
        for item in terminal_checks
    ):
        strict_score = min(strict_score, _TERMINAL_FAILURE_CAP)
        gates.append("terminal_stage_failure")
    if any(value == 0.0 for value in stage_ratios.values()):
        strict_score = min(strict_score, _EMPTY_STAGE_CAP)
        gates.append("zero_completed_stage")

    return {
        "version": SCORECARD_VERSION,
        "episode_id": record.get("episode_id", episode_spec.get("episode_id")),
        "raw_score": raw_score / max_score * 10.0,
        "strict_score": strict_score,
        "stage_pass_ratios": stage_ratios,
        "geometric_stage_ratio": geometric_stage_ratio,
        "applied_gates": gates,
        "all_checks_passed": all(
            observed_checks.get(str(item["check_id"]), {}).get("passed") is True
            for item in spec_checks
        ),
    }


def summarize_strict_scores(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate strict episode scores and emphasize weak-task robustness."""
    scores = [float(item["strict_score"]) for item in results]
    if not scores:
        raise ValueError("cannot summarize an empty result sequence")
    ordered = sorted(scores)
    lower_quartile = _quantile(ordered, 0.25)
    strict_mean = mean(scores)
    chain_robust_score = 0.50 * strict_mean + 0.25 * lower_quartile + 0.25 * min(scores)
    return {
        "version": SCORECARD_VERSION,
        "count": len(scores),
        "strict_mean": strict_mean,
        "lower_quartile": lower_quartile,
        "minimum": min(scores),
        "maximum": max(scores),
        "full_success_rate": mean(float(item["all_checks_passed"]) for item in results),
        "terminal_failure_rate": mean(
            float("terminal_stage_failure" in item["applied_gates"]) for item in results
        ),
        "zero_stage_rate": mean(
            float("zero_completed_stage" in item["applied_gates"]) for item in results
        ),
        "chain_robust_score": chain_robust_score,
        "chain_robust_weights": {
            "strict_mean": 0.50,
            "lower_quartile": 0.25,
            "minimum": 0.25,
        },
    }


def _quantile(ordered: Sequence[float], probability: float) -> float:
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _weight(check: Mapping[str, Any]) -> float:
    value = float(check.get("weight", 0.0))
    if value <= 0:
        raise ValueError(f"check {check.get('check_id')} must have positive weight")
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _sequence(value: Any, name: str) -> Sequence[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence")
    if not all(isinstance(item, Mapping) for item in value):
        raise TypeError(f"{name} entries must be mappings")
    return value


__all__ = ["SCORECARD_VERSION", "score_episode_strict", "summarize_strict_scores"]
