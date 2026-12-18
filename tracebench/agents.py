"""Agent adapter contracts with auditable public outputs.

This module intentionally contains no HTTP client or model integration.  It
defines the boundary that future adapters can implement while keeping the
benchmark record limited to task inputs, structured outputs, and public
evidence summaries.  Deliberative traces are neither requested nor retained.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, Union, runtime_checkable


JsonValue = Union[None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]]
StageHandler = Callable[["AgentRequest"], "AgentResponse"]

_PUBLIC_SUMMARY_FIELDS = frozenset({"outcome", "evidence", "limitations", "next_action"})
_DISALLOWED_TRACE_KEYS = frozenset(
    {
        "chainofthought",
        "cot",
        "reasoning",
        "reasoningtrace",
        "scratchpad",
        "thoughts",
        "internalreasoning",
    }
)


class PublicSummaryValidationError(ValueError):
    """Raised when a response summary is not a safe public audit record."""


def validate_public_summary(summary: Mapping[str, Any]) -> dict[str, JsonValue]:
    """Validate and copy a public, auditable response summary.

    A summary may contain only an outcome, externally shareable evidence,
    limitations, and a next action.  It cannot contain a reasoning trace or
    private deliberation field.  Values must be JSON-compatible so callers can
    persist the returned copy directly in a run artifact.
    """
    if not isinstance(summary, Mapping):
        raise PublicSummaryValidationError("summary must be a mapping")
    if not summary:
        raise PublicSummaryValidationError("summary must contain at least an outcome")
    if "outcome" not in summary:
        raise PublicSummaryValidationError("summary must contain an outcome")

    unknown_fields = set(summary) - _PUBLIC_SUMMARY_FIELDS
    if unknown_fields:
        fields = ", ".join(sorted(str(field) for field in unknown_fields))
        raise PublicSummaryValidationError(f"summary contains unsupported public fields: {fields}")

    disallowed_paths: list[str] = []
    normalized: dict[str, JsonValue] = {}
    for key, value in summary.items():
        if not isinstance(key, str):
            raise PublicSummaryValidationError("summary field names must be strings")
        normalized[key] = _copy_json_value(value, key, disallowed_paths)

    if disallowed_paths:
        raise PublicSummaryValidationError(
            "summary must not contain deliberative trace fields: " + ", ".join(disallowed_paths)
        )
    return normalized


def sanitize_public_context(value: Mapping[str, Any]) -> dict[str, JsonValue]:
    """Copy public business state while removing deliberative-trace fields.

    Tool-produced records remain in internal state for scoring and audit. Only
    later agent observations omit fields that cannot cross the public boundary.
    """
    if not isinstance(value, Mapping):
        raise TypeError("public context must be a mapping")
    disallowed_paths: list[str] = []
    copied = _copy_json_value(value, "public_context", disallowed_paths)
    if not isinstance(copied, dict):
        raise TypeError("public context must be a mapping")
    return copied


def _copy_json_value(value: Any, path: str, disallowed_paths: list[str]) -> JsonValue:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        copied: dict[str, JsonValue] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise PublicSummaryValidationError(f"{path} contains a non-string object key")
            child_path = f"{path}.{key}"
            if _normalize_key(key) in _DISALLOWED_TRACE_KEYS:
                disallowed_paths.append(child_path)
                continue
            copied[key] = _copy_json_value(child, child_path, disallowed_paths)
        return copied
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _copy_json_value(child, f"{path}[{index}]", disallowed_paths)
            for index, child in enumerate(value)
        ]
    raise PublicSummaryValidationError(f"{path} must be JSON-compatible")


def _normalize_key(key: str) -> str:
    return "".join(character for character in key.lower() if character.isalnum())


@dataclass(frozen=True)
class AgentRequest:
    """The complete, explicit input contract for one agent stage.

    ``public_goal`` is the task objective the agent may act on.  ``memory``
    and ``artifacts`` are caller-provided structured context; adapters must not
    use them to request or persist a chain-of-thought.
    """

    agent_id: str
    role_id: str
    task_id: str
    stage_id: str
    public_goal: str
    observation: Mapping[str, JsonValue] = field(default_factory=dict)
    memory: Mapping[str, JsonValue] = field(default_factory=dict)
    artifacts: Mapping[str, JsonValue] = field(default_factory=dict)
    output_schema: Mapping[str, JsonValue] = field(default_factory=dict)
    compact_response: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation", _copy_mapping(self.observation, "observation"))
        object.__setattr__(self, "memory", _copy_mapping(self.memory, "memory"))
        object.__setattr__(self, "artifacts", _copy_mapping(self.artifacts, "artifacts"))
        object.__setattr__(self, "output_schema", _copy_mapping(self.output_schema, "output_schema"))
        if not isinstance(self.compact_response, bool):
            raise TypeError("compact_response must be a boolean")


@dataclass(frozen=True)
class AgentResponse:
    """A structured stage output with an auditable public summary.

    ``answer`` is evaluated against the request's output schema.  ``usage`` is
    structured metadata such as token counts or latency, never deliberative
    content.  Summary validation runs at construction time.
    """

    answer: Mapping[str, JsonValue]
    summary: Mapping[str, JsonValue]
    usage: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "answer", _copy_mapping(self.answer, "answer"))
        object.__setattr__(self, "summary", validate_public_summary(self.summary))
        object.__setattr__(self, "usage", _copy_mapping(self.usage, "usage"))


def _copy_mapping(value: Mapping[str, Any], name: str) -> dict[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    disallowed_paths: list[str] = []
    copied = _copy_json_value(value, name, disallowed_paths)
    if disallowed_paths:
        raise PublicSummaryValidationError(
            f"{name} must not contain deliberative trace fields: " + ", ".join(disallowed_paths)
        )
    if not isinstance(copied, dict):  # Defensive narrowing for the recursive JSON copier.
        raise TypeError(f"{name} must be a mapping")
    return copied


@runtime_checkable
class AgentAdapter(Protocol):
    """Interface for local, HTTP, or LLM-backed stage adapters."""

    def run(self, request: AgentRequest) -> AgentResponse:
        """Execute one stage without collecting deliberative traces."""


@dataclass(frozen=True)
class ScriptedAgentAdapter:
    """Deterministic adapter that delegates a stage to an injected local handler."""

    stage_handler: StageHandler

    def run(self, request: AgentRequest) -> AgentResponse:
        response = self.stage_handler(request)
        if not isinstance(response, AgentResponse):
            raise TypeError("stage_handler must return an AgentResponse")
        return response
