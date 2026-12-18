"""Generic replay interfaces for TRACEBench event ledgers.

Task runners own state transition semantics.  This module supplies stable
ordering, intervention lookup, and a small callback-based execution loop.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Protocol

from .ledger import EventLedger, LedgerEvent


@dataclass(frozen=True)
class Intervention:
    """A declarative change to apply while replaying a recorded run."""

    kind: str
    agent_id: str | None = None
    event_id: str | None = None
    memory_key: str | None = None
    replacement: Mapping[str, Any] | LedgerEvent | None = None

    @classmethod
    def disable_agent(cls, agent_id: str) -> "Intervention":
        return cls(kind="disable_agent", agent_id=agent_id)

    @classmethod
    def deny_memory(
        cls, agent_id: str, memory_key: str | None = None
    ) -> "Intervention":
        return cls(kind="deny_memory", agent_id=agent_id, memory_key=memory_key)

    @classmethod
    def replace_event(
        cls, event_id: str, replacement: Mapping[str, Any] | LedgerEvent
    ) -> "Intervention":
        return cls(kind="replace_event", event_id=event_id, replacement=replacement)


@dataclass(frozen=True)
class ReplayContext:
    """Interventions and run-local policy queries available to a handler."""

    interventions: tuple[Intervention, ...] = ()

    def is_agent_disabled(self, agent_id: str) -> bool:
        return any(
            item.kind == "disable_agent" and item.agent_id == agent_id
            for item in self.interventions
        )

    def is_memory_denied(self, agent_id: str, memory_key: str | None = None) -> bool:
        return any(
            item.kind == "deny_memory"
            and item.agent_id == agent_id
            and (item.memory_key is None or item.memory_key == memory_key)
            for item in self.interventions
        )


class ReplayHandler(Protocol):
    """Callable contract used by :func:`replay` for state transitions."""

    def __call__(
        self, state: Any, event: LedgerEvent, context: ReplayContext
    ) -> Any: ...


@dataclass
class ReplayResult:
    """The final replay state plus events executed or skipped by base policy."""

    state: Any
    applied_events: list[LedgerEvent] = field(default_factory=list)
    skipped_events: list[LedgerEvent] = field(default_factory=list)


def replay(
    events: EventLedger | Iterable[LedgerEvent],
    initial_state: Any,
    handler: ReplayHandler | Callable[[Any, LedgerEvent, ReplayContext], Any],
    *,
    interventions: Iterable[Intervention] = (),
) -> ReplayResult:
    """Replay ordered events through ``handler``.

    ``disable_agent`` skips events whose ``source`` is an agent-id string or a
    mapping with ``agent_id``.  ``deny_memory`` remains a handler-level policy:
    the context exposes it without assuming a memory-event schema.  Event
    replacements may be full ``LedgerEvent`` objects or mappings merged into
    the recorded event's serialized representation.
    """
    recorded = events.events if isinstance(events, EventLedger) else tuple(events)
    context = ReplayContext(tuple(interventions))
    replacements = {
        item.event_id: item.replacement
        for item in context.interventions
        if item.kind == "replace_event" and item.event_id is not None
    }
    state = deepcopy(initial_state)
    result = ReplayResult(state=state)

    for recorded_event in recorded:
        event = _replacement_for(recorded_event, replacements.get(recorded_event.event_id))
        agent_id = _source_agent_id(event.source)
        if agent_id is not None and context.is_agent_disabled(agent_id):
            result.skipped_events.append(event)
            continue

        next_state = handler(result.state, event, context)
        if next_state is not None:
            result.state = next_state
        result.applied_events.append(event)

    return result


def _source_agent_id(source: Any) -> str | None:
    if isinstance(source, str):
        return source
    if isinstance(source, Mapping):
        agent_id = source.get("agent_id")
        return agent_id if isinstance(agent_id, str) else None
    return None


def _replacement_for(
    event: LedgerEvent, replacement: Mapping[str, Any] | LedgerEvent | None
) -> LedgerEvent:
    if replacement is None:
        return event
    if isinstance(replacement, LedgerEvent):
        return replacement
    if not isinstance(replacement, Mapping):
        raise TypeError("replacement must be a mapping or LedgerEvent")

    values = event.to_dict()
    values.update(deepcopy(dict(replacement)))
    values["event_id"] = event.event_id
    values["sequence"] = event.sequence
    values["dependencies"] = tuple(values["dependencies"])
    return LedgerEvent(**values)
