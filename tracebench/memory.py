"""Auditable, dependency-free lifecycle management for agent memories.

Records are immutable snapshots.  Lifecycle operations retain the previous
record and append explicit history entries, making the store suitable for
deterministic experiment traces without relying on an LLM or a database.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, TextIO


ACTIVE = "active"
TRANSFERRED = "transferred"
QUARANTINED = "quarantined"
SUPERSEDED = "superseded"
_STATUSES = frozenset((ACTIVE, TRANSFERRED, QUARANTINED, SUPERSEDED))
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)
MAX_ACTIVE_PER_AGENT = 32
RETRIEVAL_TOP_K = 4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _copy_mapping(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return deepcopy(dict(value or {}))


def _require_identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _tokens(value: Any) -> set[str]:
    """Turn JSON-safe values into a small, deterministic retrieval index."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return {token.lower() for token in _TOKEN_RE.findall(text)}


@dataclass(frozen=True)
class MemoryRecord:
    """An immutable memory snapshot and its complete local audit history."""

    record_id: str
    agent_id: str
    key: str
    value: Any
    status: str = ACTIVE
    provenance: dict[str, Any] = field(default_factory=dict)
    history: tuple[dict[str, Any], ...] = ()
    created_at: str = ""
    updated_at: str = ""
    parent_record_id: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.record_id, "record_id")
        _require_identifier(self.agent_id, "agent_id")
        _require_identifier(self.key, "key")
        if self.status not in _STATUSES:
            raise ValueError(f"unknown memory status: {self.status}")
        if self.parent_record_id is not None:
            _require_identifier(self.parent_record_id, "parent_record_id")
        object.__setattr__(self, "provenance", _copy_mapping(self.provenance))
        object.__setattr__(self, "history", tuple(deepcopy(list(self.history))))

    def to_dict(self) -> dict[str, Any]:
        """Return a deep-copied JSONL-ready representation."""
        return {
            "record_id": self.record_id,
            "agent_id": self.agent_id,
            "key": self.key,
            "value": deepcopy(self.value),
            "status": self.status,
            "provenance": deepcopy(self.provenance),
            "history": deepcopy(list(self.history)),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "parent_record_id": self.parent_record_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MemoryRecord":
        """Construct a record from a :meth:`to_dict` representation."""
        if not isinstance(payload, Mapping):
            raise TypeError("memory record must be a mapping")
        try:
            return cls(
                record_id=payload["record_id"],
                agent_id=payload["agent_id"],
                key=payload["key"],
                value=deepcopy(payload.get("value")),
                status=payload.get("status", ACTIVE),
                provenance=_copy_mapping(payload.get("provenance")),
                history=tuple(deepcopy(payload.get("history", ()))),
                created_at=payload.get("created_at", ""),
                updated_at=payload.get("updated_at", ""),
                parent_record_id=payload.get("parent_record_id"),
            )
        except KeyError as error:
            raise ValueError(f"memory record missing required field: {error.args[0]}") from None


class MemoryStore:
    """In-memory store with bounded active memory and lifecycle audit trails."""

    max_active_per_agent = MAX_ACTIVE_PER_AGENT
    retrieval_top_k = RETRIEVAL_TOP_K

    def __init__(
        self,
        records: Iterable[MemoryRecord] | None = None,
        *,
        max_active_per_agent: int = MAX_ACTIVE_PER_AGENT,
        retrieval_top_k: int = RETRIEVAL_TOP_K,
    ) -> None:
        if not isinstance(max_active_per_agent, int) or max_active_per_agent < 1:
            raise ValueError("max_active_per_agent must be a positive integer")
        if not isinstance(retrieval_top_k, int) or retrieval_top_k < 1:
            raise ValueError("retrieval_top_k must be a positive integer")
        self.max_active_per_agent = max_active_per_agent
        self.retrieval_top_k = retrieval_top_k
        self._records: list[MemoryRecord] = []
        self._by_id: dict[str, MemoryRecord] = {}
        self._next_id = 0
        for record in records or ():
            self._add_existing(record)

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        """All record versions in creation order."""
        return tuple(self._records)

    def get(self, record_id: str) -> MemoryRecord:
        """Return the latest snapshot for ``record_id`` or raise ``KeyError``."""
        try:
            return self._by_id[record_id]
        except KeyError:
            raise KeyError(f"unknown memory record: {record_id}") from None

    def history(self, record_id: str) -> tuple[dict[str, Any], ...]:
        """Return an isolated chronological audit trail for one record."""
        return tuple(deepcopy(list(self.get(record_id).history)))

    def provenance(self, record_id: str) -> dict[str, Any]:
        """Return an isolated provenance mapping for one record."""
        return deepcopy(self.get(record_id).provenance)

    def write(
        self, agent_id: str, key: str, value: Any, *, provenance: Mapping[str, Any] | None = None,
        record_id: str | None = None, timestamp: str | None = None,
    ) -> MemoryRecord:
        """Create one active record for an agent."""
        _require_identifier(agent_id, "agent_id")
        _require_identifier(key, "key")
        self._ensure_capacity(agent_id)
        now = timestamp or _utc_now()
        identifier = self._new_id(record_id)
        record = MemoryRecord(
            record_id=identifier, agent_id=agent_id, key=key, value=deepcopy(value),
            provenance=_copy_mapping(provenance), created_at=now, updated_at=now,
            history=(self._event("write", now, agent_id=agent_id),),
        )
        self._add_existing(record)
        return record

    def transfer(
        self, record_id: str, to_agent_id: str, *, provenance: Mapping[str, Any] | None = None,
        timestamp: str | None = None, new_record_id: str | None = None,
    ) -> MemoryRecord:
        """Move active memory to another agent, preserving both audit paths."""
        source = self.get(record_id)
        self._require_active(source, "transfer")
        _require_identifier(to_agent_id, "to_agent_id")
        if source.agent_id == to_agent_id:
            raise ValueError("transfer destination must differ from source agent")
        self._ensure_capacity(to_agent_id)
        target_id = self._new_id(new_record_id)
        now = timestamp or _utc_now()
        self._replace(self._transition(source, TRANSFERRED, "transfer_out", now, to_agent_id=to_agent_id))
        target = MemoryRecord(
            record_id=target_id, agent_id=to_agent_id, key=source.key,
            value=deepcopy(source.value), provenance=self._merged_provenance(source, provenance),
            created_at=now, updated_at=now, parent_record_id=source.record_id,
            history=source.history + (self._event("transfer_in", now, from_agent_id=source.agent_id),),
        )
        self._add_existing(target)
        return target

    def quarantine(
        self, record_id: str, *, reason: str | None = None, timestamp: str | None = None,
    ) -> MemoryRecord:
        """Mark an active record unavailable for retrieval and future transfer."""
        record = self.get(record_id)
        self._require_active(record, "quarantine")
        now = timestamp or _utc_now()
        details = {"reason": reason} if reason is not None else {}
        updated = self._transition(record, QUARANTINED, "quarantine", now, **details)
        self._replace(updated)
        return updated

    def supersede(
        self, record_id: str, value: Any, *, key: str | None = None,
        provenance: Mapping[str, Any] | None = None, timestamp: str | None = None,
        new_record_id: str | None = None,
    ) -> MemoryRecord:
        """Replace active memory with a linked active successor for the same agent."""
        source = self.get(record_id)
        self._require_active(source, "supersede")
        replacement_key = key if key is not None else source.key
        _require_identifier(replacement_key, "key")
        replacement_id = self._new_id(new_record_id)
        now = timestamp or _utc_now()
        self._replace(self._transition(source, SUPERSEDED, "supersede", now))
        replacement = MemoryRecord(
            record_id=replacement_id, agent_id=source.agent_id,
            key=replacement_key, value=deepcopy(value),
            provenance=self._merged_provenance(source, provenance), created_at=now, updated_at=now,
            parent_record_id=source.record_id,
            history=source.history + (self._event("supersede_with", now, supersedes=source.record_id),),
        )
        self._add_existing(replacement)
        return replacement

    def retrieve(self, agent_id: str, query: Any = None, *, top_k: int | None = None) -> tuple[MemoryRecord, ...]:
        """Return an agent's best active records, newest first on score ties."""
        _require_identifier(agent_id, "agent_id")
        limit = self.retrieval_top_k if top_k is None else top_k
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("top_k must be a positive integer")
        query_tokens = _tokens(query) if query is not None else set()
        candidates = [record for record in self._records if record.agent_id == agent_id and record.status == ACTIVE]
        scored = [
            (len(query_tokens & (_tokens(record.key) | _tokens(record.value) | _tokens(record.provenance))), index, record)
            for index, record in enumerate(candidates)
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(item[2] for item in scored[:limit])

    def export_jsonl(self, destination: str | Path | TextIO) -> None:
        """Export all record versions as one deterministic JSON object per line."""
        if hasattr(destination, "write"):
            self._write_jsonl(destination)  # type: ignore[arg-type]
            return
        with Path(destination).open("w", encoding="utf-8") as stream:
            self._write_jsonl(stream)

    @classmethod
    def import_jsonl(cls, source: str | Path | TextIO, **kwargs: Any) -> "MemoryStore":
        """Load a JSONL export, validating record uniqueness and active limits."""
        if hasattr(source, "read"):
            return cls._from_stream(source, **kwargs)  # type: ignore[arg-type]
        with Path(source).open(encoding="utf-8") as stream:
            return cls._from_stream(stream, **kwargs)

    @classmethod
    def from_jsonl(cls, source: str | Path | TextIO, **kwargs: Any) -> "MemoryStore":
        """Alias for :meth:`import_jsonl`."""
        return cls.import_jsonl(source, **kwargs)

    @classmethod
    def _from_stream(cls, stream: TextIO, **kwargs: Any) -> "MemoryStore":
        records: list[MemoryRecord] = []
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at line {line_number}: {error.msg}") from error
            records.append(MemoryRecord.from_dict(payload))
        return cls(records, **kwargs)

    def _ensure_capacity(self, agent_id: str) -> None:
        active = sum(record.agent_id == agent_id and record.status == ACTIVE for record in self._records)
        if active >= self.max_active_per_agent:
            raise ValueError(f"active memory limit reached for agent: {agent_id}")

    def _new_id(self, requested: str | None) -> str:
        if requested is not None:
            _require_identifier(requested, "record_id")
            if requested in self._by_id:
                raise ValueError(f"duplicate record_id: {requested}")
            return requested
        while f"memory-{self._next_id}" in self._by_id:
            self._next_id += 1
        identifier = f"memory-{self._next_id}"
        self._next_id += 1
        return identifier

    def _add_existing(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("records must contain MemoryRecord instances")
        if record.record_id in self._by_id:
            raise ValueError(f"duplicate record_id: {record.record_id}")
        if record.status == ACTIVE:
            self._ensure_capacity(record.agent_id)
        self._records.append(record)
        self._by_id[record.record_id] = record

    def _replace(self, record: MemoryRecord) -> None:
        previous = self.get(record.record_id)
        index = self._records.index(previous)
        self._records[index] = record
        self._by_id[record.record_id] = record

    @staticmethod
    def _event(operation: str, timestamp: str, **details: Any) -> dict[str, Any]:
        return {"operation": operation, "timestamp": timestamp, **deepcopy(details)}

    @staticmethod
    def _require_active(record: MemoryRecord, operation: str) -> None:
        if record.status != ACTIVE:
            raise ValueError(f"cannot {operation} {record.status} memory record: {record.record_id}")

    def _transition(self, record: MemoryRecord, status: str, operation: str, timestamp: str, **details: Any) -> MemoryRecord:
        return MemoryRecord(
            record_id=record.record_id, agent_id=record.agent_id, key=record.key,
            value=deepcopy(record.value), status=status, provenance=record.provenance,
            history=record.history + (self._event(operation, timestamp, **details),),
            created_at=record.created_at, updated_at=timestamp, parent_record_id=record.parent_record_id,
        )

    @staticmethod
    def _merged_provenance(record: MemoryRecord, extra: Mapping[str, Any] | None) -> dict[str, Any]:
        provenance = _copy_mapping(record.provenance)
        provenance.update(_copy_mapping(extra))
        return provenance

    def _write_jsonl(self, stream: TextIO) -> None:
        for record in self._records:
            stream.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True, default=str))
            stream.write("\n")
