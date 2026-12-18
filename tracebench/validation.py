"""Validation for serialized TRACEBench v0.1 manifests.

The validator deliberately operates on plain JSON-compatible values so that
manifest producers do not need to import benchmark runtime code.  A successful
call returns the parsed manifest; invalid input raises :class:`ManifestValidationError`
with all detected problems, rather than only the first one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


class ManifestValidationError(ValueError):
    """Raised when a manifest does not satisfy the TRACEBench v0.1 schema."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = tuple(errors)
        detail = "\n".join(f"- {error}" for error in self.errors)
        super().__init__(f"Invalid TRACEBench v0.1 manifest:\n{detail}")


def validate_manifest(manifest: Mapping[str, Any] | str | bytes | bytearray) -> Mapping[str, Any]:
    """Validate a JSON-compatible TRACEBench v0.1 manifest.

    Args:
        manifest: A decoded mapping, or serialized JSON text/bytes.

    Returns:
        The decoded manifest mapping.  This makes JSON input convenient for
        callers that want to validate immediately before consuming it.

    Raises:
        ManifestValidationError: If parsing fails or one or more schema rules
            are violated.

    The v0.1 top-level fields are ``version``, ``scenario_template``,
    ``streams``, ``team``, ``task_delegation``, ``world_state``,
    ``observation_partition``, ``evaluator_reference``,
    ``intervention_queries``, and ``seed``.  Every stream contains an ID,
    exactly 20 episode records, and a shift at episode 11.  Tasks in
    ``task_delegation.tasks`` (or a list-valued ``task_delegation``) must have
    consecutive integer identifiers.
    """
    parsed = _parse_manifest(manifest)
    # v0.1's generator emits a collection of streams.  The original generic
    # validator below remains useful for hand-authored single-scenario files,
    # while this branch validates the actual pilot artifact used by the CLI.
    if parsed.get("spec_version") == "v0.1" and "streams" in parsed:
        return _validate_generated_pilot(parsed)

    errors: list[str] = []
    _validate_top_level(parsed, errors)
    streams = parsed.get("streams")
    if _is_list(streams):
        if not streams:
            errors.append("streams must contain at least one stream")
        for index, stream in enumerate(streams):
            _validate_stream(stream, f"streams[{index}]", errors)

    _validate_task_delegation(parsed.get("task_delegation"), errors)

    if errors:
        raise ManifestValidationError(errors)
    return parsed


def _validate_generated_pilot(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    errors: list[str] = []
    if manifest.get("version") != "v0.1":
        errors.append("version must be 'v0.1'")
    if not isinstance(manifest.get("team"), Mapping):
        errors.append("team must be an object")
    streams = manifest.get("streams")
    if not _is_list(streams) or len(streams) != 12:
        errors.append("pilot manifest must contain exactly 12 streams")
    else:
        for stream_index, stream in enumerate(streams):
            path = f"streams[{stream_index}]"
            if not isinstance(stream, Mapping):
                errors.append(f"{path} must be an object")
                continue
            if stream.get("shift_episode") != 11:
                errors.append(f"{path}.shift_episode must be 11")
            episodes = stream.get("episodes")
            if not _is_list(episodes) or len(episodes) != 20:
                errors.append(f"{path}.episodes must contain exactly 20 episodes")
                continue
            for ordinal, episode in enumerate(episodes, start=1):
                _validate_generated_episode(episode, ordinal, f"{path}.episodes[{ordinal - 1}]", errors)
    if errors:
        raise ManifestValidationError(errors)
    return manifest


def _validate_generated_episode(episode: Any, ordinal: int, path: str, errors: list[str]) -> None:
    if not isinstance(episode, Mapping):
        errors.append(f"{path} must be an object")
        return
    required = ("task_id", "stream_id", "task_index", "template", "world_version", "stages", "assignment", "roles", "world_state", "observation_partition", "reference", "intervention_queries", "truth")
    for field in required:
        if field not in episode:
            errors.append(f"{path} missing {field}")
    if episode.get("task_index") != ordinal:
        errors.append(f"{path}.task_index must be {ordinal}")
    if ordinal < 11 and episode.get("world_version") != "policy_v1":
        errors.append(f"{path} must use policy_v1 before the shift")
    if ordinal >= 11 and episode.get("world_version") != "policy_v2":
        errors.append(f"{path} must use policy_v2 at or after the shift")
    if not isinstance(episode.get("assignment"), Mapping) or not episode.get("assignment", {}).get("subtasks"):
        errors.append(f"{path}.assignment must include subtasks")
    if not isinstance(episode.get("intervention_queries"), list) or len(episode.get("intervention_queries", [])) < 2:
        errors.append(f"{path}.intervention_queries must contain at least two predefined queries")


def _parse_manifest(manifest: Mapping[str, Any] | str | bytes | bytearray) -> Mapping[str, Any]:
    if isinstance(manifest, (str, bytes, bytearray)):
        try:
            manifest = json.loads(manifest)
        except (TypeError, ValueError, UnicodeDecodeError) as error:
            raise ManifestValidationError([f"manifest must be valid JSON: {error}"]) from error

    if not isinstance(manifest, Mapping):
        raise ManifestValidationError(["manifest must be a JSON object"])
    return manifest


def _validate_top_level(manifest: Mapping[str, Any], errors: list[str]) -> None:
    required = (
        "version",
        "scenario_template",
        "streams",
        "team",
        "task_delegation",
        "world_state",
        "observation_partition",
        "evaluator_reference",
        "intervention_queries",
        "seed",
    )
    for field in required:
        if field not in manifest:
            errors.append(f"missing required field: {field}")

    if "version" in manifest and manifest["version"] != "v0.1":
        errors.append("version must be exactly 'v0.1'")
    if "scenario_template" in manifest and not _is_non_empty_value(manifest["scenario_template"]):
        errors.append("scenario_template must be non-empty")
    if "streams" in manifest and not _is_list(manifest["streams"]):
        errors.append("streams must be a list")
    if "team" in manifest and not isinstance(manifest["team"], Mapping):
        errors.append("team must be an object")
    if "world_state" in manifest and not isinstance(manifest["world_state"], Mapping):
        errors.append("world_state must be an object")
    if "observation_partition" in manifest and not isinstance(
        manifest["observation_partition"], Mapping
    ):
        errors.append("observation_partition must be an object")
    if "evaluator_reference" in manifest and not _is_non_empty_value(
        manifest["evaluator_reference"]
    ):
        errors.append("evaluator_reference must be non-empty")
    if "intervention_queries" in manifest and not _is_list(manifest["intervention_queries"]):
        errors.append("intervention_queries must be a list")
    if "seed" in manifest and not _is_integer(manifest["seed"]):
        errors.append("seed must be an integer")


def _validate_stream(stream: Any, path: str, errors: list[str]) -> None:
    if not isinstance(stream, Mapping):
        errors.append(f"{path} must be an object")
        return

    stream_id = stream.get("stream", stream.get("stream_id"))
    if not _is_non_empty_value(stream_id):
        errors.append(f"{path} is missing a non-empty stream identifier (stream or stream_id)")

    episodes = stream.get("episodes")
    if not _is_list(episodes):
        errors.append(f"{path}.episodes must be a list")
    else:
        if len(episodes) != 20:
            errors.append(f"{path}.episodes must contain exactly 20 episodes; got {len(episodes)}")
        for episode_index, episode in enumerate(episodes):
            _validate_episode(episode, f"{path}.episodes[{episode_index}]", errors)

    shift = stream.get("shift", stream.get("shift_episode"))
    shift_episode = _shift_episode(shift)
    if shift is None:
        errors.append(f"{path} is missing shift (or shift_episode)")
    elif shift_episode != 11:
        errors.append(f"{path}.shift must occur at episode 11; got {shift!r}")


def _validate_episode(episode: Any, path: str, errors: list[str]) -> None:
    if not isinstance(episode, Mapping):
        errors.append(f"{path} must be an object containing episode or episode_id")
        return
    episode_id = episode.get("episode", episode.get("episode_id"))
    if not _is_non_empty_value(episode_id):
        errors.append(f"{path} is missing a non-empty episode identifier (episode or episode_id)")


def _validate_task_delegation(delegation: Any, errors: list[str]) -> None:
    if delegation is None:
        return  # The missing-field error has already been reported.

    if isinstance(delegation, Mapping):
        tasks = delegation.get("tasks")
        if tasks is None:
            errors.append("task_delegation must contain a tasks list")
            return
    else:
        tasks = delegation

    if not _is_list(tasks):
        errors.append("task_delegation.tasks must be a list")
        return
    if not tasks:
        errors.append("task_delegation.tasks must contain at least one task")
        return

    task_ids: list[int] = []
    for index, task in enumerate(tasks):
        path = f"task_delegation.tasks[{index}]"
        if not isinstance(task, Mapping):
            errors.append(f"{path} must be an object with task_id")
            continue
        task_id = task.get("task_id", task.get("task_number"))
        if not _is_integer(task_id):
            errors.append(f"{path}.task_id must be an integer")
            continue
        task_ids.append(task_id)

    if len(task_ids) != len(tasks):
        return
    expected = list(range(min(task_ids), min(task_ids) + len(task_ids)))
    if sorted(task_ids) != expected:
        errors.append(
            "task_delegation task IDs must be unique and consecutive; "
            f"got {task_ids!r}"
        )


def _shift_episode(shift: Any) -> Any:
    if isinstance(shift, Mapping):
        return shift.get("episode", shift.get("episode_id", shift.get("at_episode")))
    return shift


def _is_list(value: Any) -> bool:
    return isinstance(value, list)


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (Mapping, Sequence)) and not isinstance(value, (str, bytes, bytearray)):
        return bool(value)
    return value is not None
