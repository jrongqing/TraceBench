"""Auditable exact-request response replay for paired benchmark runs.

The coding endpoint can produce different outputs for independently submitted
requests even when temperature is zero.  For a paired Static-vs-TRACE-EVO
calibration, the common prefix should therefore use common random responses,
but only when the public model input is *byte-for-byte equivalent after
canonical JSON serialization*.  A role move, a changed memory, or any other
input difference yields a cache miss and performs a normal model call.

This module stores only public structured responses already present in run
traces.  It never stores credentials, HTTP headers, prompts outside the public
``AgentRequest`` payload, or hidden evaluator data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

from .agents import AgentAdapter, AgentRequest, AgentResponse


RESPONSE_REPLAY_SCHEMA_VERSION = "tracebench-exact-request-replay-v1"
RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION = "tracebench-ark-public-prompt-v2-format-guard"


@dataclass(frozen=True)
class ResponseReplayStats:
    source_entries: int = 0
    source_conflicts: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    written_entries: int = 0


class ExactResponseReplayCache:
    """Read/write cache keyed by canonical public request and model identity."""

    def __init__(
        self, *, read_path: str | Path | None = None,
        write_path: str | Path | None = None,
    ) -> None:
        self.read_path = Path(read_path) if read_path else None
        self.write_path = Path(write_path) if write_path else None
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = Lock()
        self._stats = ResponseReplayStats()
        if self.read_path is not None:
            self._load(self.read_path)

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "source_entries": self._stats.source_entries,
                "source_conflicts": self._stats.source_conflicts,
                "cache_hits": self._stats.cache_hits,
                "cache_misses": self._stats.cache_misses,
                "written_entries": self._stats.written_entries,
            }

    @property
    def configuration(self) -> dict[str, Any]:
        return {
            "schema_version": RESPONSE_REPLAY_SCHEMA_VERSION,
            "prompt_protocol_version": RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION,
            "read_path": str(self.read_path) if self.read_path is not None else None,
            "write_path": str(self.write_path) if self.write_path is not None else None,
            "match_rule": "canonical_public_agent_request_and_model_identity_exact_match",
        }

    def get(self, request: AgentRequest, model_identity: Mapping[str, Any]) -> AgentResponse | None:
        key = request_fingerprint(request, model_identity)
        with self._lock:
            record = self._entries.get(key)
            if record is None:
                self._stats = ResponseReplayStats(
                    self._stats.source_entries, self._stats.source_conflicts,
                    self._stats.cache_hits, self._stats.cache_misses + 1,
                    self._stats.written_entries,
                )
                return None
            self._stats = ResponseReplayStats(
                self._stats.source_entries, self._stats.source_conflicts,
                self._stats.cache_hits + 1, self._stats.cache_misses,
                self._stats.written_entries,
            )
            response = record["response"]
            return AgentResponse(
                answer=deepcopy_json(response["answer"]),
                summary=deepcopy_json(response["summary"]),
                usage=deepcopy_json(response["usage"]),
            )

    def put(self, request: AgentRequest, model_identity: Mapping[str, Any], response: AgentResponse) -> None:
        if self.write_path is None:
            return
        key = request_fingerprint(request, model_identity)
        payload = {
            "answer": deepcopy_json(response.answer),
            "summary": deepcopy_json(response.summary),
            "usage": deepcopy_json(response.usage),
        }
        record = {
            "schema_version": RESPONSE_REPLAY_SCHEMA_VERSION,
            "prompt_protocol_version": RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION,
            "request_sha256": key,
            "model_identity": deepcopy_json(model_identity),
            "request_locator": {
                "agent_id": request.agent_id,
                "role_id": request.role_id,
                "task_id": request.task_id,
                "stage_id": request.stage_id,
            },
            "response_sha256": _sha256(payload),
            "response": payload,
        }
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if existing["response_sha256"] != record["response_sha256"]:
                    raise ValueError("response replay cache received conflicting exact-request outputs")
                return
            self.write_path.parent.mkdir(parents=True, exist_ok=True)
            with self.write_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            self._entries[key] = record
            self._stats = ResponseReplayStats(
                self._stats.source_entries, self._stats.source_conflicts,
                self._stats.cache_hits, self._stats.cache_misses,
                self._stats.written_entries + 1,
            )

    def _load(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"response replay source does not exist: {path}")
        entries: dict[str, dict[str, Any]] = {}
        source_conflicts = 0
        for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
                _validate_record(record)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid response replay record at line {line_number}") from exc
            key = str(record["request_sha256"])
            existing = entries.get(key)
            if existing is not None and existing["response_sha256"] != record["response_sha256"]:
                source_conflicts += 1
                continue
            entries[key] = record
        with self._lock:
            self._entries = entries
            self._stats = ResponseReplayStats(
                source_entries=len(entries), source_conflicts=source_conflicts,
            )


class ExactReplayAdapter:
    """Return an exact cache hit, otherwise delegate and append the response."""

    def __init__(
        self, adapter: AgentAdapter, *, cache: ExactResponseReplayCache,
        model_identity: Mapping[str, Any],
    ) -> None:
        if not isinstance(adapter, AgentAdapter):
            raise TypeError("adapter must implement AgentAdapter")
        self._adapter = adapter
        self._cache = cache
        self._model_identity = deepcopy_json(model_identity)

    def run(self, request: AgentRequest) -> AgentResponse:
        cached = self._cache.get(request, self._model_identity)
        if cached is not None:
            usage = deepcopy_json(cached.usage)
            usage["response_replay_cache_hit"] = True
            return AgentResponse(answer=cached.answer, summary=cached.summary, usage=usage)
        response = self._adapter.run(request)
        self._cache.put(request, self._model_identity, response)
        return response

    @property
    def error_records(self) -> tuple[Any, ...]:
        return tuple(getattr(self._adapter, "error_records", ()))

    @property
    def budget_usage(self) -> Any:
        return getattr(self._adapter, "budget_usage", None)


def request_fingerprint(request: AgentRequest, model_identity: Mapping[str, Any]) -> str:
    """Hash every public model input plus non-secret model configuration."""
    return _sha256({
        "schema_version": RESPONSE_REPLAY_SCHEMA_VERSION,
        "prompt_protocol_version": RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION,
        "model_identity": deepcopy_json(model_identity),
        "request": {
            "agent_id": request.agent_id,
            "role_id": request.role_id,
            "task_id": request.task_id,
            "stage_id": request.stage_id,
            "public_goal": request.public_goal,
            "observation": request.observation,
            "memory": request.memory,
            "artifacts": request.artifacts,
            "output_schema": request.output_schema,
            "compact_response": request.compact_response,
        },
    })


def deepcopy_json(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_record(record: Any) -> None:
    if not isinstance(record, Mapping):
        raise ValueError("record must be an object")
    if record.get("schema_version") != RESPONSE_REPLAY_SCHEMA_VERSION:
        raise ValueError("unsupported response replay schema")
    if not isinstance(record.get("request_sha256"), str) or not isinstance(record.get("response_sha256"), str):
        raise ValueError("record hashes are required")
    response = record.get("response")
    if not isinstance(response, Mapping):
        raise ValueError("response must be an object")
    if not all(isinstance(response.get(field), Mapping) for field in ("answer", "summary", "usage")):
        raise ValueError("response must contain answer, summary, and usage objects")
    if _sha256(response) != record["response_sha256"]:
        raise ValueError("response hash mismatch")


__all__ = [
    "ExactReplayAdapter", "ExactResponseReplayCache", "RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION",
    "RESPONSE_REPLAY_SCHEMA_VERSION", "ResponseReplayStats", "request_fingerprint",
]
