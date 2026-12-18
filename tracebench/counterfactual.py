"""Generic counterfactual replay over an ordered event DAG.

This module deliberately has no knowledge of TRACEBench templates, agents, or
models.  Callers provide events plus small access callbacks when their event
objects do not expose ``event_id`` and ``dependencies`` attributes (or mapping
keys).  A direct intervention replaces one recorded event while preserving its
identifier.  Two replay policies are available:

* :func:`fixed_continuation` keeps every non-intervened recorded event.
* :func:`closed_loop` recomputes exactly the transitive descendants of an
  intervention through a caller-supplied callback.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Generic, Hashable, Iterable, Mapping, TypeVar


EventT = TypeVar("EventT")
EventId = str
EventIdGetter = Callable[[EventT], EventId]
DependenciesGetter = Callable[[EventT], Iterable[EventId]]
RecomputeCallback = Callable[[EventT, Mapping[EventId, EventT]], EventT]


class DAGValidationError(ValueError):
    """Raised when events do not form a valid dependency DAG."""


@dataclass(frozen=True)
class CounterfactualResult(Generic[EventT]):
    """Counterfactual events and a disjoint accounting of their provenance.

    ``events`` retains the caller's input sequence.  The ID tuples use a stable
    topological order.  ``changed_event_ids`` are direct interventions;
    ``recomputed_event_ids`` are only events produced by the closed-loop
    callback; and ``retained_event_ids`` are recorded events carried forward.
    """

    events: tuple[EventT, ...]
    changed_event_ids: tuple[EventId, ...]
    retained_event_ids: tuple[EventId, ...]
    recomputed_event_ids: tuple[EventId, ...]


def validate_event_dag(
    events: Iterable[EventT],
    *,
    event_id: EventIdGetter[EventT] | None = None,
    dependencies: DependenciesGetter[EventT] | None = None,
) -> tuple[EventId, ...]:
    """Validate event IDs and dependencies, returning stable topological IDs.

    Every dependency must reference an event in ``events``.  Duplicate IDs,
    malformed IDs, self-dependencies, and cycles raise :class:`DAGValidationError`.
    The relative order of otherwise independent events follows the input order.
    """
    recorded = tuple(events)
    ids, dependency_map = _describe_events(recorded, event_id, dependencies)
    return _topological_order(ids, dependency_map)


def fixed_continuation(
    events: Iterable[EventT],
    changes: Mapping[EventId, EventT],
    *,
    event_id: EventIdGetter[EventT] | None = None,
    dependencies: DependenciesGetter[EventT] | None = None,
) -> CounterfactualResult[EventT]:
    """Apply direct changes while retaining the recorded continuation.

    ``changes`` maps existing event IDs to replacement events with the same
    IDs.  No descendant is recomputed, even if it depends on a changed event.
    The completed output is validated as a DAG before it is returned.
    """
    recorded = tuple(events)
    ids, dependency_map = _describe_events(recorded, event_id, dependencies)
    topology = _topological_order(ids, dependency_map)
    replacements = _validate_changes(changes, set(ids), event_id)
    result_by_id = {
        identifier: replacements.get(identifier, event)
        for identifier, event in zip(ids, recorded)
    }
    _validate_result_dag(result_by_id, event_id, dependencies)
    changed = set(replacements)
    return _result(recorded, ids, topology, result_by_id, changed, set())


def closed_loop(
    events: Iterable[EventT],
    changes: Mapping[EventId, EventT],
    recompute: RecomputeCallback[EventT],
    *,
    event_id: EventIdGetter[EventT] | None = None,
    dependencies: DependenciesGetter[EventT] | None = None,
) -> CounterfactualResult[EventT]:
    """Apply changes and recompute only their transitive DAG descendants.

    ``recompute(event, dependency_events)`` receives the recorded descendant
    event and a read-only mapping of its *current* direct dependency events.
    Descendants are processed in stable topological order, so a callback always
    observes already recomputed ancestors.  Directly changed events are not
    passed to ``recompute``.
    """
    if not callable(recompute):
        raise TypeError("recompute must be callable")

    recorded = tuple(events)
    ids, dependency_map = _describe_events(recorded, event_id, dependencies)
    topology = _topological_order(ids, dependency_map)
    replacements = _validate_changes(changes, set(ids), event_id)
    changed = set(replacements)
    affected = _descendants(changed, dependency_map)
    recomputed = affected - changed
    result_by_id = {
        identifier: replacements.get(identifier, event)
        for identifier, event in zip(ids, recorded)
    }

    recorded_by_id = dict(zip(ids, recorded))
    for identifier in topology:
        if identifier not in recomputed:
            continue
        direct_inputs = MappingProxyType(
            {dependency: result_by_id[dependency] for dependency in dependency_map[identifier]}
        )
        replacement = recompute(recorded_by_id[identifier], direct_inputs)
        if _get_event_id(replacement, event_id) != identifier:
            raise ValueError(
                "recompute must preserve the event ID " f"for {identifier!r}"
            )
        result_by_id[identifier] = replacement

    _validate_result_dag(result_by_id, event_id, dependencies)
    return _result(recorded, ids, topology, result_by_id, changed, recomputed)


def _result(
    recorded: tuple[EventT, ...],
    ids: tuple[EventId, ...],
    topology: tuple[EventId, ...],
    result_by_id: Mapping[EventId, EventT],
    changed: set[EventId],
    recomputed: set[EventId],
) -> CounterfactualResult[EventT]:
    retained = set(ids) - changed - recomputed
    return CounterfactualResult(
        events=tuple(result_by_id[identifier] for identifier in ids),
        changed_event_ids=tuple(identifier for identifier in topology if identifier in changed),
        retained_event_ids=tuple(identifier for identifier in topology if identifier in retained),
        recomputed_event_ids=tuple(identifier for identifier in topology if identifier in recomputed),
    )


def _describe_events(
    events: tuple[EventT, ...],
    event_id: EventIdGetter[EventT] | None,
    dependencies: DependenciesGetter[EventT] | None,
) -> tuple[tuple[EventId, ...], dict[EventId, tuple[EventId, ...]]]:
    ids: list[EventId] = []
    dependency_map: dict[EventId, tuple[EventId, ...]] = {}
    for event in events:
        identifier = _get_event_id(event, event_id)
        if identifier in dependency_map:
            raise DAGValidationError(f"duplicate event ID: {identifier!r}")
        deps = tuple(_get_dependencies(event, dependencies))
        if len(set(deps)) != len(deps):
            raise DAGValidationError(f"duplicate dependency on event {identifier!r}")
        if identifier in deps:
            raise DAGValidationError(f"event {identifier!r} depends on itself")
        ids.append(identifier)
        dependency_map[identifier] = deps

    known_ids = set(ids)
    for identifier, deps in dependency_map.items():
        unknown = [dependency for dependency in deps if dependency not in known_ids]
        if unknown:
            raise DAGValidationError(
                f"event {identifier!r} has unknown dependencies: {unknown!r}"
            )
    return tuple(ids), dependency_map


def _topological_order(
    ids: tuple[EventId, ...], dependency_map: Mapping[EventId, tuple[EventId, ...]]
) -> tuple[EventId, ...]:
    children: dict[EventId, list[EventId]] = {identifier: [] for identifier in ids}
    remaining = {identifier: len(dependency_map[identifier]) for identifier in ids}
    for child, parents in dependency_map.items():
        for parent in parents:
            children[parent].append(child)

    ready = deque(identifier for identifier in ids if remaining[identifier] == 0)
    ordered: list[EventId] = []
    while ready:
        identifier = ready.popleft()
        ordered.append(identifier)
        for child in children[identifier]:
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)
    if len(ordered) != len(ids):
        cyclic = [identifier for identifier in ids if remaining[identifier] > 0]
        raise DAGValidationError(f"event dependencies contain a cycle: {cyclic!r}")
    return tuple(ordered)


def _descendants(
    roots: set[EventId], dependency_map: Mapping[EventId, tuple[EventId, ...]]
) -> set[EventId]:
    children: dict[EventId, list[EventId]] = {identifier: [] for identifier in dependency_map}
    for child, parents in dependency_map.items():
        for parent in parents:
            children[parent].append(child)
    affected = set(roots)
    pending = deque(roots)
    while pending:
        identifier = pending.popleft()
        for child in children[identifier]:
            if child not in affected:
                affected.add(child)
                pending.append(child)
    return affected


def _validate_changes(
    changes: Mapping[EventId, EventT], known_ids: set[EventId], event_id: EventIdGetter[EventT] | None
) -> dict[EventId, EventT]:
    if not isinstance(changes, Mapping):
        raise TypeError("changes must be a mapping of event IDs to replacement events")
    replacements = dict(changes)
    unknown = [identifier for identifier in replacements if identifier not in known_ids]
    if unknown:
        raise KeyError(f"changes reference unknown event IDs: {unknown!r}")
    for identifier, replacement in replacements.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("change IDs must be non-empty strings")
        if _get_event_id(replacement, event_id) != identifier:
            raise ValueError(f"replacement must preserve the event ID {identifier!r}")
    return replacements


def _validate_result_dag(
    events_by_id: Mapping[EventId, EventT],
    event_id: EventIdGetter[EventT] | None,
    dependencies: DependenciesGetter[EventT] | None,
) -> None:
    validate_event_dag(events_by_id.values(), event_id=event_id, dependencies=dependencies)


def _get_event_id(event: EventT, getter: EventIdGetter[EventT] | None) -> EventId:
    value = getter(event) if getter is not None else _default_value(event, "event_id")
    if not isinstance(value, str) or not value:
        raise DAGValidationError("event IDs must be non-empty strings")
    return value


def _get_dependencies(
    event: EventT, getter: DependenciesGetter[EventT] | None
) -> Iterable[EventId]:
    value = getter(event) if getter is not None else _default_value(event, "dependencies")
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        raise DAGValidationError("dependencies must be an iterable of event IDs")
    try:
        dependencies = tuple(value)
    except TypeError as error:
        raise DAGValidationError("dependencies must be an iterable of event IDs") from error
    if any(not isinstance(identifier, str) or not identifier for identifier in dependencies):
        raise DAGValidationError("dependency IDs must be non-empty strings")
    return dependencies


def _default_value(event: EventT, name: str) -> object:
    if isinstance(event, Mapping):
        try:
            return event[name]
        except KeyError:
            if name == "dependencies":
                return ()
            raise DAGValidationError(f"event mapping has no {name!r} key") from None
    try:
        return getattr(event, name)
    except AttributeError:
        if name == "dependencies":
            return ()
        raise DAGValidationError(f"event object has no {name!r} attribute") from None
