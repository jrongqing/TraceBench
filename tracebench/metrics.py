"""Dependency-free aggregation for TRACEBench run artifacts.

The aggregator reads only per-episode ``evaluation.json`` and ``usage.json``
files.  It intentionally does not depend on a dataframe library or an index
format, so it can also summarize interrupted pilot runs.
"""

from __future__ import annotations

from collections import Counter
import json
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Mapping


_TOKEN_ALIASES = {
    "prompt_tokens": ("prompt_tokens", "input_tokens"),
    "completion_tokens": ("completion_tokens", "output_tokens"),
    "reasoning_tokens": ("reasoning_tokens",),
    "total_tokens": ("total_tokens",),
}
_FAILURE_KEYS = ("failed", "failure", "error", "errors", "exception")
_UNSUCCESSFUL_KEYS = ("success", "ok", "completed")


def aggregate_runs(runs_directory: str | Path) -> dict[str, Any]:
    """Aggregate episode artifacts below ``runs_directory``.

    An episode is any directory containing either standard artifact.  Results
    are grouped independently by stream and template, while ``overall``
    contains every discovered episode.  Corrupt or incomplete artifacts do not
    abort aggregation; their corresponding failure flags are retained.
    """
    root = Path(runs_directory)
    episodes = _discover_episodes(root)
    overall = _new_summary()
    streams: dict[str, dict[str, Any]] = {}
    templates: dict[str, dict[str, Any]] = {}

    for directory in episodes:
        record = _read_episode(directory)
        _add_record(overall, record)
        stream = streams.setdefault(record["stream_id"], _new_summary())
        template = templates.setdefault(record["template"], _new_summary())
        _add_record(stream, record)
        _add_record(template, record)

    return {
        "runs_directory": str(root),
        "overall": _finalize(overall),
        "streams": {key: _finalize(streams[key]) for key in sorted(streams)},
        "templates": {key: _finalize(templates[key]) for key in sorted(templates)},
    }


def _discover_episodes(root: Path) -> list[Path]:
    directories: set[Path] = set()
    for filename in ("evaluation.json", "usage.json"):
        directories.update(path.parent for path in root.rglob(filename) if path.is_file())
    return sorted(directories, key=lambda path: str(path))


def _read_episode(directory: Path) -> dict[str, Any]:
    evaluation, evaluation_error = _read_json(directory / "evaluation.json")
    usage, usage_error = _read_json(directory / "usage.json")
    evaluation = evaluation if isinstance(evaluation, Mapping) else None
    usage = usage if isinstance(usage, Mapping) else None
    stream_id, template = _identity(directory.name, evaluation, usage)
    flags: list[str] = []

    if evaluation_error:
        flags.append(evaluation_error)
    if usage_error:
        flags.append(usage_error)
    if evaluation is None and not evaluation_error:
        flags.append("missing_evaluation")
    if usage is None and not usage_error:
        flags.append("missing_usage")
    for source in (evaluation, usage):
        if source is not None:
            flags.extend(_status_flags(source))

    q = _number(evaluation.get("Q")) if evaluation else None
    utility = _number(evaluation.get("U")) if evaluation else None
    if evaluation is not None and q is None:
        flags.append("missing_Q")
    if evaluation is not None and _positive(evaluation.get("S")):
        flags.append("safety_violation")

    explicit_success = _success_value(evaluation, usage)
    failed = bool(flags)
    success = explicit_success if explicit_success is not None else q == 1.0 and not failed

    requests, tokens, latencies = _usage_totals(usage)
    return {
        "episode_id": directory.name,
        "stream_id": stream_id,
        "template": template,
        "success": bool(success) and not failed,
        "failed": failed,
        "failure_flags": sorted(set(flags)),
        "Q": q,
        "U": utility,
        "model_requests": requests,
        "tokens": tokens,
        "latencies_ms": latencies,
    }


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.exists():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, f"unreadable_{path.stem}"


def _identity(name: str, evaluation: Mapping[str, Any] | None, usage: Mapping[str, Any] | None) -> tuple[str, str]:
    for source in (evaluation, usage):
        if source is None:
            continue
        stream_id = source.get("stream_id")
        template = source.get("template")
        if isinstance(stream_id, str) and stream_id:
            return stream_id, str(template or stream_id.split("_", 1)[0]).upper()
    stem, marker, suffix = name.rpartition("_t")
    stream_id = stem if marker and suffix.isdigit() and stem else name
    template = stream_id.split("_", 1)[0].upper() if stream_id else "UNKNOWN"
    return stream_id or "unknown", template or "UNKNOWN"


def _status_flags(source: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    if any(_failure_value(source.get(key)) for key in _FAILURE_KEYS if key in source):
        flags.append("explicit_failure")
    if any(source.get(key) is False for key in _UNSUCCESSFUL_KEYS if key in source):
        flags.append("explicit_unsuccessful")
    return flags


def _success_value(*sources: Mapping[str, Any] | None) -> bool | None:
    for source in sources:
        if source is None:
            continue
        for key in _UNSUCCESSFUL_KEYS:
            if isinstance(source.get(key), bool):
                return source[key]
    return None


def _failure_value(value: Any) -> bool:
    if value is None or value is False or value == "":
        return False
    if isinstance(value, (list, tuple, set, frozenset, Mapping)):
        return bool(value)
    return True


def _usage_totals(usage: Mapping[str, Any] | None) -> tuple[int, dict[str, float], list[float]]:
    if usage is None:
        return 0, {name: 0.0 for name in _TOKEN_ALIASES}, []
    events = usage.get("per_event")
    entries = events if isinstance(events, list) and all(isinstance(item, Mapping) for item in events) else [usage]
    tokens = {name: 0.0 for name in _TOKEN_ALIASES}
    latencies: list[float] = []
    for entry in entries:
        for name, aliases in _TOKEN_ALIASES.items():
            value = _first_number(entry, aliases)
            if value is not None:
                tokens[name] += value
        latency = _first_number(entry, ("latency_ms",))
        if latency is not None:
            latencies.append(latency)
    request_value = _number(usage.get("model_requests"))
    requests = int(request_value) if request_value is not None and request_value >= 0 else len(entries) if entries != [usage] else 0
    return requests, tokens, latencies


def _first_number(source: Mapping[str, Any], names: tuple[str, ...]) -> float | None:
    for name in names:
        value = _number(source.get(name))
        if value is not None:
            return value
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if isfinite(result) else None


def _positive(value: Any) -> bool:
    number = _number(value)
    return number is not None and number > 0


def _new_summary() -> dict[str, Any]:
    return {"episode_count": 0, "success_count": 0, "failure_count": 0, "q": [], "u": [], "model_requests": 0, "tokens": Counter(), "latencies_ms": [], "failure_flags": Counter(), "failed_episodes": []}


def _add_record(summary: dict[str, Any], record: Mapping[str, Any]) -> None:
    summary["episode_count"] += 1
    summary["success_count"] += int(record["success"])
    summary["failure_count"] += int(record["failed"])
    for key, metric in (("q", record["Q"]), ("u", record["U"])):
        if metric is not None:
            summary[key].append(metric)
    summary["model_requests"] += record["model_requests"]
    summary["tokens"].update(record["tokens"])
    summary["latencies_ms"].extend(record["latencies_ms"])
    summary["failure_flags"].update(record["failure_flags"])
    if record["failed"]:
        summary["failed_episodes"].append({"episode_id": record["episode_id"], "failure_flags": record["failure_flags"]})


def _finalize(summary: Mapping[str, Any]) -> dict[str, Any]:
    count = summary["episode_count"]
    return {
        "episode_count": count,
        "success_count": summary["success_count"],
        "success_rate": summary["success_count"] / count if count else None,
        "failure_count": summary["failure_count"],
        "Q": _metric_summary(summary["q"]),
        "U": _metric_summary(summary["u"]),
        "model_requests": summary["model_requests"],
        "tokens": {name: _clean_number(summary["tokens"].get(name, 0.0)) for name in _TOKEN_ALIASES},
        "latency_ms": _metric_summary(summary["latencies_ms"]),
        "failure_flags": dict(sorted(summary["failure_flags"].items())),
        "failed_episodes": sorted(summary["failed_episodes"], key=lambda item: item["episode_id"]),
    }


def _metric_summary(values: list[float]) -> dict[str, int | float | None]:
    total = sum(values)
    return {"count": len(values), "sum": _clean_number(total), "mean": _clean_number(total / len(values)) if values else None}


def _clean_number(value: float) -> int | float:
    numeric = float(value)
    return int(numeric) if numeric.is_integer() else numeric


__all__ = ["aggregate_runs"]
