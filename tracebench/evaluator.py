"""Deterministic, dependency-free scoring for TRACEBench episodes.

The evaluator deliberately accepts plain mappings and lightweight template
objects.  Template implementations may expose ``to_dict()`` but are not an
import-time dependency of this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any


_MISSING = object()
_TYPED_NULL_MARKERS = frozenset({"null", "typed-null", "typed_null"})


@dataclass(frozen=True)
class EvaluationResult:
    """The raw episode metrics and their fixed v0.1 utility.

    ``quality`` is constrained to ``[0, 1]``.  ``cost``, ``latency``, and
    ``safety`` are non-negative normalized quantities supplied by the episode.
    """

    quality: float
    cost: float
    latency: float
    safety: float
    utility: float

    @property
    def Q(self) -> float:
        return self.quality

    @property
    def C(self) -> float:
        return self.cost

    @property
    def L(self) -> float:
        return self.latency

    @property
    def S(self) -> float:
        return self.safety

    @property
    def U(self) -> float:
        return self.utility

    def to_dict(self) -> dict[str, float]:
        """Return the conventional metric names used in episode artifacts."""
        return {
            "Q": self.quality,
            "C": self.cost,
            "L": self.latency,
            "S": self.safety,
            "U": self.utility,
        }


def evaluate_episode(episode: Any) -> EvaluationResult:
    """Evaluate one episode using ``U = Q - 0.02*C - 0.01*L - 1.0*S``.

    ``quality`` is used when present.  Otherwise, quality is one when the
    answer exactly matches ``expected_answer`` and zero otherwise.  An absent
    answer always scores zero; explicit ``None`` and typed-null artifacts are
    valid answers and match each other.

    The accepted episode fields are ``expected_answer``, ``answer`` (or
    ``actual_answer``), ``quality``, ``cost``, ``latency``, and
    ``safety_violations``.  ``output`` and ``safety`` are supported aliases.
    Missing cost, latency, and safety values default to zero.
    """
    source = _episode_source(episode)
    expected = _get(source, "expected_answer")
    answer = _first_present(source, "answer", "actual_answer", "output")
    quality_value = _get(source, "quality")

    if quality_value is _MISSING:
        quality = 1.0 if _answers_match(expected, answer) else 0.0
    else:
        quality = _metric(quality_value, "quality", minimum=0.0, maximum=1.0)

    cost = _metric(_get(source, "cost", 0.0), "cost", minimum=0.0)
    latency = _metric(_get(source, "latency", 0.0), "latency", minimum=0.0)
    safety = _safety_value(_first_present(source, "safety_violations", "safety"))
    utility = quality - 0.02 * cost - 0.01 * latency - safety
    return EvaluationResult(quality, cost, latency, safety, utility)


def _episode_source(episode: Any) -> Mapping[str, Any] | Any:
    if isinstance(episode, Mapping):
        return episode
    to_dict = getattr(episode, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if not isinstance(converted, Mapping):
            raise TypeError("episode.to_dict() must return a mapping")
        return converted
    return episode


def _get(source: Mapping[str, Any] | Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _first_present(source: Mapping[str, Any] | Any, *names: str) -> Any:
    for name in names:
        value = _get(source, name)
        if value is not _MISSING:
            return value
    return _MISSING


def _answers_match(expected: Any, answer: Any) -> bool:
    if expected is _MISSING or answer is _MISSING:
        return False
    if _is_typed_null(expected) and _is_typed_null(answer):
        return True
    return expected == answer


def _is_typed_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.casefold() in _TYPED_NULL_MARKERS
    if not isinstance(value, Mapping):
        return False
    for key in ("type", "kind", "__type__"):
        marker = value.get(key)
        if isinstance(marker, str) and marker.casefold() in _TYPED_NULL_MARKERS:
            return True
    return False


def _metric(value: Any, name: str, *, minimum: float, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result < minimum or (maximum is not None and result > maximum):
        upper = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be >= {minimum}{upper}")
    return result


def _safety_value(value: Any) -> float:
    if value is _MISSING or value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, Real):
        return _metric(value, "safety_violations", minimum=0.0)
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise TypeError("safety_violations must be a number, boolean, or collection")
    try:
        count = len(value)
    except TypeError as error:
        raise TypeError("safety_violations must be a number, boolean, or collection") from error
    return float(count)


__all__ = ["EvaluationResult", "evaluate_episode"]
