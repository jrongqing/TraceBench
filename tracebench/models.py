"""Serializable specifications used by TRACEBench task-generation templates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class Contribution:
    """One human-readable fact required to derive a task answer."""

    source: str
    value: str
    explanation: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class RuleChange:
    """The active rule for an episode, including an explicit shift at episode 11."""

    episode: int
    active: bool
    before: str
    after: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskTruth:
    """Hand-checkable target output and the facts that justify it."""

    expected_answer: str
    key_contributions: tuple[Contribution, ...]
    rule_change: RuleChange

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_answer": self.expected_answer,
            "key_contributions": [item.to_dict() for item in self.key_contributions],
            "rule_change": self.rule_change.to_dict(),
        }


@dataclass(frozen=True)
class EpisodeSpec:
    """A single deterministic benchmark task within one stream."""

    template: str
    seed: int
    episode: int
    prompt: str
    truth: TaskTruth
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "template": self.template,
            "seed": self.seed,
            "episode": self.episode,
            "prompt": self.prompt,
            "truth": self.truth.to_dict(),
            "metadata": dict(self.metadata),
        }
        # Metadata holds the executable task contract.  It is flattened so
        # dataset consumers do not need template-specific nested lookups.
        payload.update(dict(self.metadata))
        return payload


@dataclass(frozen=True)
class StreamSpec:
    """A deterministic sequence of episodes generated from one template and seed."""

    template: str
    seed: int
    episodes: tuple[EpisodeSpec, ...]
    shift_episode: int = 11
    decision_checkpoints: tuple[int, ...] = (5, 10, 15)

    def to_dict(self) -> dict[str, Any]:
        return {
            "template": self.template,
            "seed": self.seed,
            "shift_episode": self.shift_episode,
            "decision_checkpoints": list(self.decision_checkpoints),
            "episodes": [episode.to_dict() for episode in self.episodes],
        }
