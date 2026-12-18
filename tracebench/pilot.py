"""Sequential, resumable execution of real TRACEBench pilot streams.

This module deliberately owns orchestration and persistence only.  It does
not create adapters, make network requests, or change the stage-level agent
runner contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

from .agent_runner import AgentEpisodeRun, run_agent_episode, write_agent_episode_run
from .agents import AgentAdapter
from .memory import MemoryStore


_EPISODE_ARTIFACTS = ("trace.jsonl", "event_graph.json", "evaluation.json", "usage.json")


@dataclass(frozen=True)
class EpisodeResult:
    """The durable outcome of one scheduled episode."""

    stream_id: str
    task_id: str
    status: str
    output_dir: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PilotRunResult:
    """Summary returned after every requested episode has been considered."""

    policy_name: str
    output_root: str
    episodes: tuple[EpisodeResult, ...]

    @property
    def failed(self) -> tuple[EpisodeResult, ...]:
        return tuple(item for item in self.episodes if item.status == "failed")

    @property
    def completed(self) -> tuple[EpisodeResult, ...]:
        return tuple(item for item in self.episodes if item.status == "completed")

    @property
    def resumed(self) -> tuple[EpisodeResult, ...]:
        return tuple(item for item in self.episodes if item.status == "resumed")

    @property
    def ok(self) -> bool:
        return not self.failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "output_root": self.output_root,
            "ok": self.ok,
            "counts": {
                "completed": len(self.completed),
                "resumed": len(self.resumed),
                "failed": len(self.failed),
            },
            "episodes": [item.to_dict() for item in self.episodes],
        }


class PilotRunner:
    """Run supplied streams in order using existing ``AgentAdapter`` objects.

    Completed episode directories are immutable.  An episode is resumed only
    when its completion manifest and all standard audit artifacts are present;
    other existing episode directories are reported as failures and never
    overwritten.  Failures are persisted and the remaining episodes continue,
    so callers always receive a complete run report rather than an unrecorded
    partial run.
    """

    def __init__(
        self,
        streams: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        adapters: Mapping[str, AgentAdapter],
        memory_store: Mapping[str, Mapping[str, Any]] | MemoryStore | None,
        output_root: str | Path,
        policy_name: str,
        *,
        episode_runner: Callable[..., Any] = run_agent_episode,
        episode_writer: Callable[[Any, str | Path], None] = write_agent_episode_run,
    ) -> None:
        if not isinstance(adapters, Mapping):
            raise TypeError("adapters must be a mapping of agent IDs to AgentAdapter instances")
        if memory_store is not None and not isinstance(memory_store, (Mapping, MemoryStore)):
            raise TypeError("memory_store must be a mapping of agent IDs to memory mappings or a MemoryStore")
        if not isinstance(policy_name, str) or not policy_name.strip():
            raise ValueError("policy_name must be a non-empty string")

        self.streams = _normalize_streams(streams)
        self.adapters = adapters
        self.memory_store = memory_store or {}
        self.output_root = Path(output_root)
        self.policy_name = policy_name
        self.episode_runner = episode_runner
        self.episode_writer = episode_writer

    def run(self) -> PilotRunResult:
        """Execute every configured episode sequentially and persist manifests."""
        self.output_root.mkdir(parents=True, exist_ok=True)
        results: list[EpisodeResult] = []
        self._write_run_manifest("running", results)

        for stream in self.streams:
            stream_id = _stream_id(stream)
            stream_directory = self.output_root / "streams" / _path_component(stream_id, "stream_id")
            episodes = stream["episodes"]
            stream_directory.mkdir(parents=True, exist_ok=True)
            self._write_stream_manifest(stream, stream_directory, "running", results)

            for episode in episodes:
                result = self._run_one(stream_id, episode, stream_directory)
                results.append(result)
                self._write_stream_manifest(stream, stream_directory, "running", results)
                self._write_run_manifest("running", results)

            self._write_stream_manifest(stream, stream_directory, "completed", results)

        final = PilotRunResult(self.policy_name, str(self.output_root), tuple(results))
        self._write_run_manifest("completed" if final.ok else "completed_with_failures", results)
        return final

    def _run_one(self, stream_id: str, episode: Mapping[str, Any], stream_directory: Path) -> EpisodeResult:
        task_id = str(episode["task_id"])
        episode_directory = stream_directory / "episodes" / _path_component(task_id, "task_id")
        if episode_directory.exists():
            if _is_completed_episode(episode_directory, stream_id, task_id, self.policy_name):
                return EpisodeResult(stream_id, task_id, "resumed", str(episode_directory))
            return EpisodeResult(
                stream_id, task_id, "failed", str(episode_directory),
                "existing episode output is incomplete or does not match this run; immutable outputs are not overwritten",
            )

        episode_directory.parent.mkdir(parents=True, exist_ok=True)
        temporary_directory = Path(tempfile.mkdtemp(prefix=f".{_path_component(task_id, 'task_id')}-", dir=episode_directory.parent))
        try:
            # AgentRequest copies its inputs, but a deep copy also prevents an
            # adapter that retains references from observing later mutations.
            memories = self._memory_context(episode)
            run: AgentEpisodeRun = self.episode_runner(episode, self.adapters, memories=memories)
            self.episode_writer(run, temporary_directory)
            _write_json_atomic(
                temporary_directory / "episode_manifest.json",
                _episode_manifest(stream_id, episode, self.policy_name, "completed", run=run),
            )
            os.replace(temporary_directory, episode_directory)
            self._record_episode_memory(episode, run)
            return EpisodeResult(stream_id, task_id, "completed", str(episode_directory))
        except Exception as error:  # Persist a terminal, auditable result before continuing.
            failure = _episode_manifest(stream_id, episode, self.policy_name, "failed", error=error)
            _write_json_atomic(temporary_directory / "failure.json", failure)
            _write_json_atomic(temporary_directory / "episode_manifest.json", failure)
            if not episode_directory.exists():
                os.replace(temporary_directory, episode_directory)
            return EpisodeResult(stream_id, task_id, "failed", str(episode_directory), _error_text(error))
        finally:
            if temporary_directory.exists():
                _remove_empty_directory(temporary_directory)

    def _memory_context(self, episode: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
        """Return bounded, public memory views for this episode.

        ``MemoryStore`` records are converted into explicit IDs and values so
        the stage ledger can identify what was read.  A mapping keeps the
        original v0.1 compatibility path for deterministic tests.
        """
        if not isinstance(self.memory_store, MemoryStore):
            return copy.deepcopy(self.memory_store)
        query = {"public_goal": episode.get("public_goal"), "prompt": episode.get("prompt")}
        result: dict[str, dict[str, Any]] = {}
        for agent_id in _episode_member_ids(episode):
            records = self.memory_store.retrieve(agent_id, query)
            result[agent_id] = {
                record.record_id: {"key": record.key, "value": record.value, "provenance": record.provenance}
                for record in records
            }
        return result

    def _record_episode_memory(self, episode: Mapping[str, Any], run: AgentEpisodeRun) -> None:
        """Append only deterministic outcome facts, never model deliberation."""
        if not isinstance(self.memory_store, MemoryStore) or run.evaluation.Q != 1.0:
            return
        fact = {
            "template": episode.get("template"),
            "task_id": run.task_id,
            "task_index": episode.get("task_index"),
            "world_version": episode.get("world_version"),
            "answer": run.answer,
        }
        for agent_id in _episode_member_ids(episode):
            self.memory_store.write(
                agent_id,
                key=f"verified_outcome:{run.task_id}",
                value=fact,
                provenance={"source": "deterministic_evaluator", "task_id": run.task_id},
            )
        self.memory_store.export_jsonl(self.output_root / "memory_audit.jsonl")

    def _write_stream_manifest(
        self, stream: Mapping[str, Any], directory: Path, status: str, all_results: Sequence[EpisodeResult]
    ) -> None:
        stream_id = _stream_id(stream)
        relevant = [item.to_dict() for item in all_results if item.stream_id == stream_id]
        payload = {
            "manifest_version": 1,
            "kind": "tracebench_stream_run",
            "status": status,
            "policy_name": self.policy_name,
            "stream": _stream_manifest_input(stream),
            "episodes": relevant,
            "updated_at": _utc_now(),
        }
        _write_json_atomic(directory / "stream_manifest.json", payload)

    def _write_run_manifest(self, status: str, results: Sequence[EpisodeResult]) -> None:
        payload = {
            "manifest_version": 1,
            "kind": "tracebench_pilot_run",
            "status": status,
            "policy_name": self.policy_name,
            "streams": [_stream_manifest_input(stream) for stream in self.streams],
            "episodes": [item.to_dict() for item in results],
            "updated_at": _utc_now(),
        }
        _write_json_atomic(self.output_root / "run_manifest.json", payload)


def _normalize_streams(streams: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    if isinstance(streams, Mapping):
        streams = streams.get("streams", ())
    if isinstance(streams, (str, bytes)) or not isinstance(streams, Sequence):
        raise TypeError("streams must be a sequence of stream mappings or a manifest containing 'streams'")
    normalized: list[Mapping[str, Any]] = []
    seen_streams: set[str] = set()
    seen_tasks: set[str] = set()
    for stream in streams:
        if not isinstance(stream, Mapping) or not isinstance(stream.get("episodes"), Sequence):
            raise ValueError("each stream must be a mapping with an episodes sequence")
        stream_id = _stream_id(stream)
        if stream_id in seen_streams:
            raise ValueError(f"duplicate stream_id: {stream_id}")
        seen_streams.add(stream_id)
        for episode in stream["episodes"]:
            if not isinstance(episode, Mapping) or not episode.get("task_id"):
                raise ValueError(f"stream {stream_id!r} contains an episode without task_id")
            if str(episode.get("stream_id", stream_id)) != stream_id:
                raise ValueError(f"episode {episode['task_id']!r} does not belong to stream {stream_id!r}")
            task_id = str(episode["task_id"])
            if task_id in seen_tasks:
                raise ValueError(f"duplicate task_id: {task_id}")
            seen_tasks.add(task_id)
        normalized.append(stream)
    return tuple(normalized)


def _episode_member_ids(episode: Mapping[str, Any]) -> tuple[str, ...]:
    organization = episode.get("organization")
    if isinstance(organization, Mapping):
        members = organization.get("active_members")
        if isinstance(members, Sequence) and not isinstance(members, (str, bytes)):
            normalized = tuple(member for member in members if isinstance(member, str) and member)
            if normalized:
                return normalized
    return ("agent_A", "agent_B", "agent_C")


def _stream_id(stream: Mapping[str, Any]) -> str:
    episodes = stream.get("episodes")
    if isinstance(episodes, Sequence) and episodes and isinstance(episodes[0], Mapping) and episodes[0].get("stream_id"):
        return str(episodes[0]["stream_id"])
    template, seed = stream.get("template"), stream.get("seed")
    if template is None or seed is None:
        raise ValueError("stream must provide template and seed, or episodes with stream_id")
    return f"{str(template).lower()}_{seed}"


def _stream_manifest_input(stream: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stream_id": _stream_id(stream),
        "template": stream.get("template"),
        "seed": stream.get("seed"),
        "shift_episode": stream.get("shift_episode"),
        "decision_checkpoints": list(stream.get("decision_checkpoints", ())),
        "episode_task_ids": [str(episode["task_id"]) for episode in stream["episodes"]],
    }


def _episode_manifest(
    stream_id: str, episode: Mapping[str, Any], policy_name: str, status: str, *, run: AgentEpisodeRun | None = None,
    error: Exception | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "manifest_version": 1,
        "kind": "tracebench_episode_run",
        "status": status,
        "policy_name": policy_name,
        "stream_id": stream_id,
        "task_id": str(episode["task_id"]),
        "task_index": episode.get("task_index", episode.get("episode")),
        "episode_input_sha256": _json_hash(episode),
        "updated_at": _utc_now(),
    }
    if run is not None:
        payload["result"] = {"answer": run.answer, "evaluation": run.evaluation.to_dict(), "model_requests": run.model_requests}
    if error is not None:
        payload["error"] = {"type": type(error).__name__, "message": _error_text(error)}
        diagnostics = {
            key: value for key in ("category", "reason_code", "attempts", "stage_id")
            if (value := getattr(error, key, None)) is not None
        }
        if diagnostics:
            payload["error"]["diagnostics"] = diagnostics
    return payload


def _is_completed_episode(directory: Path, stream_id: str, task_id: str, policy_name: str) -> bool:
    manifest_path = directory / "episode_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("status") == "completed"
        and manifest.get("stream_id") == stream_id
        and manifest.get("task_id") == task_id
        and manifest.get("policy_name") == policy_name
        and all((directory / filename).is_file() for filename in _EPISODE_ARTIFACTS)
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _remove_empty_directory(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass


def _path_component(value: str, field: str) -> str:
    if not value or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for character in value):
        raise ValueError(f"{field} must contain only letters, digits, '_', '-', or '.'")
    if value in {".", ".."}:
        raise ValueError(f"{field} must not be a relative path component")
    return value


def _json_hash(value: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TypeError("episodes must be JSON-serializable mappings") from error
    return hashlib.sha256(encoded).hexdigest()


def _error_text(error: Exception) -> str:
    message = str(error)
    return message if message else type(error).__name__


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
