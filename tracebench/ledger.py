"""Append-only event and snapshot primitives for TRACEBench runs.

The module deliberately does not interpret event payloads.  Runners can use it
for agent actions, environment transitions, metrics, or any other JSON-safe
record without coupling the ledger to a particular task template.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO


def _copy_mapping(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return deepcopy(dict(value or {}))


@dataclass(frozen=True)
class LedgerEvent:
    """One ordered record in an :class:`EventLedger`."""

    event_id: str
    sequence: int
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    source: Any = None
    dependencies: tuple[str, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return an isolated, JSONL-ready representation of this event."""
        return {
            "event_id": self.event_id,
            "sequence": self.sequence,
            "event_type": self.event_type,
            "payload": deepcopy(self.payload),
            "source": deepcopy(self.source),
            "dependencies": list(self.dependencies),
            "provenance": deepcopy(self.provenance),
            "timestamp": self.timestamp,
        }


class EventLedger:
    """An in-memory append-only event ledger with JSONL export support."""

    def __init__(self, events: Iterable[LedgerEvent] | None = None) -> None:
        self._events: list[LedgerEvent] = []
        self._event_ids: set[str] = set()
        for event in events or ():
            self._append_existing(event)

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        """Events in append order.  ``LedgerEvent`` objects are immutable."""
        return tuple(self._events)

    def append(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        source: Any = None,
        dependencies: Iterable[str] = (),
        provenance: Mapping[str, Any] | None = None,
        event_id: str | None = None,
        timestamp: str | None = None,
    ) -> LedgerEvent:
        """Append and return an event.

        ``event_id`` defaults to the deterministic, ledger-local ``event-N``.
        Timestamps are UTC ISO-8601 strings and can be supplied by callers that
        require deterministic fixture records.
        """
        if not isinstance(event_type, str) or not event_type:
            raise ValueError("event_type must be a non-empty string")

        sequence = len(self._events)
        identifier = event_id or f"event-{sequence}"
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("event_id must be a non-empty string")
        if identifier in self._event_ids:
            raise ValueError(f"duplicate event_id: {identifier}")

        event = LedgerEvent(
            event_id=identifier,
            sequence=sequence,
            event_type=event_type,
            payload=_copy_mapping(payload),
            source=deepcopy(source),
            dependencies=tuple(dependencies),
            provenance=_copy_mapping(provenance),
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        )
        self._append_existing(event)
        return event

    def get(self, event_id: str) -> LedgerEvent:
        """Return an event by identifier or raise ``KeyError``."""
        for event in self._events:
            if event.event_id == event_id:
                return event
        raise KeyError(event_id)

    def export_jsonl(self, destination: str | Path | TextIO) -> None:
        """Write the complete ledger as one JSON object per line.

        Passing a file-like object leaves its lifecycle to the caller.
        """
        if hasattr(destination, "write"):
            self._write_jsonl(destination)  # type: ignore[arg-type]
            return

        with Path(destination).open("w", encoding="utf-8") as stream:
            self._write_jsonl(stream)

    def _append_existing(self, event: LedgerEvent) -> None:
        if not isinstance(event, LedgerEvent):
            raise TypeError("events must contain LedgerEvent instances")
        if event.event_id in self._event_ids:
            raise ValueError(f"duplicate event_id: {event.event_id}")
        self._events.append(event)
        self._event_ids.add(event.event_id)

    def _write_jsonl(self, stream: TextIO) -> None:
        for event in self._events:
            stream.write(json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True))
            stream.write("\n")


class SnapshotStore:
    """In-memory named state snapshots with deep-copy isolation."""

    def __init__(self) -> None:
        self._snapshots: dict[str, Any] = {}

    def save(self, snapshot_id: str, state: Any) -> None:
        """Store a deep copy of ``state`` under ``snapshot_id``."""
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise ValueError("snapshot_id must be a non-empty string")
        self._snapshots[snapshot_id] = deepcopy(state)

    def restore(self, snapshot_id: str) -> Any:
        """Return a deep copy, so replay mutations never alter the snapshot."""
        try:
            return deepcopy(self._snapshots[snapshot_id])
        except KeyError:
            raise KeyError(f"unknown snapshot_id: {snapshot_id}") from None

    def contains(self, snapshot_id: str) -> bool:
        return snapshot_id in self._snapshots

    def ids(self) -> tuple[str, ...]:
        return tuple(self._snapshots)
