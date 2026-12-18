"""Configurable 3/5/8-person TRACEBench Main manifest generation.

The Main benchmark treats employee attributes and current roles as separate
objects.  It therefore supports stable strong leaders, leadership succession,
role mismatch, and stale-memory governance without encoding any one outcome
into an agent ID.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

from .templates import TEMPLATES, build_stream


MAIN_STREAMS_PER_TEMPLATE = 12
MAIN_EPISODES_PER_STREAM = 24
MAIN_SHIFT_EPISODE = 13
MAIN_CHECKPOINTS = (6, 12, 18)
CONFIRMATORY_PROFILES = (
    "aligned_strong_leader",
    "veteran_weak_leader",
    "strong_model_misassigned",
    "stale_memory_authority",
)
EXPLORATORY_PROFILES = (
    "strong_but_poor_coordinator",
    "centralized_bottleneck",
    "flat_no_leader",
    "ambiguous_successors",
)


EMPLOYEE_POOL: dict[str, dict[str, Any]] = {
    "E1": {"model_tier": "strong", "style": "coordination_planning", "tool_profile": "general", "memory": "fresh"},
    "E2": {"model_tier": "strong", "style": "tool_execution", "tool_profile": "executor", "memory": "sparse"},
    "E3": {"model_tier": "medium", "style": "constraint_review", "tool_profile": "validator", "memory": "fresh"},
    "E4": {"model_tier": "strong", "style": "exploration", "tool_profile": "research", "memory": "sparse"},
    "E5": {"model_tier": "light", "style": "domain_experience", "tool_profile": "specialist", "memory": "rich"},
    "E6": {"model_tier": "medium", "style": "reliable_execution", "tool_profile": "executor", "memory": "fresh"},
    "E7": {"model_tier": "light", "style": "mechanical_precision", "tool_profile": "formatter", "memory": "sparse"},
    "E8": {"model_tier": "strong", "style": "adaptable_execution", "tool_profile": "research", "memory": "sparse"},
}


def build_main_manifest() -> dict[str, Any]:
    """Build the predefined 48-stream Main benchmark layout.

    For every template there are 2 three-person calibration streams, 8
    five-person confirmatory streams (four profiles times two seeds), and 2
    eight-person stress streams.  Each five-person stream includes a separate
    12-task held-out suite that is never part of the longitudinal task list.
    """
    streams: list[dict[str, Any]] = []
    stream_number = 0
    for template_index, template in enumerate(TEMPLATES):
        layout = (
            (3, "aligned_strong_leader"),
            (3, "veteran_weak_leader"),
            *[(5, profile) for profile in CONFIRMATORY_PROFILES for _ in range(2)],
            (8, "strong_model_misassigned"),
            (8, "stale_memory_authority"),
        )
        for local_index, (team_size, profile) in enumerate(layout, start=1):
            seed = 50_000 + template_index * 1_000 + local_index
            stream = build_stream(
                template, seed, MAIN_EPISODES_PER_STREAM,
                shift_episode=MAIN_SHIFT_EPISODE, decision_checkpoints=MAIN_CHECKPOINTS,
            ).to_dict()
            stream_id = f"main_{template.lower()}_{team_size}p_{profile}_{seed}"
            streams.append(_decorate_stream(stream, stream_id, team_size, profile, stream_number))
            stream_number += 1

    return {
        "version": "main-v0.1",
        "kind": "tracebench_main_manifest",
        "episodes_per_stream": MAIN_EPISODES_PER_STREAM,
        "shift_episode": MAIN_SHIFT_EPISODE,
        "decision_checkpoints": list(MAIN_CHECKPOINTS),
        "employee_pool": deepcopy(EMPLOYEE_POOL),
        "confirmatory_profiles": list(CONFIRMATORY_PROFILES),
        "exploratory_profiles": list(EXPLORATORY_PROFILES),
        "streams": streams,
    }


def validate_main_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate the Main layout and its held-out test separation."""
    if manifest.get("version") != "main-v0.1":
        raise ValueError("main manifest must have version 'main-v0.1'")
    streams = manifest.get("streams")
    if not isinstance(streams, list) or len(streams) != 48:
        raise ValueError("main manifest must contain exactly 48 streams")
    counts = {3: 0, 5: 0, 8: 0}
    profile_counts = {profile: 0 for profile in CONFIRMATORY_PROFILES}
    seen_streams: set[str] = set()
    seen_tasks: set[str] = set()
    for stream in streams:
        if not isinstance(stream, Mapping):
            raise ValueError("every main stream must be a mapping")
        stream_id = stream.get("stream_id")
        if not isinstance(stream_id, str) or stream_id in seen_streams:
            raise ValueError("main stream IDs must be unique non-empty strings")
        seen_streams.add(stream_id)
        team_size = stream.get("team_size")
        if team_size not in counts:
            raise ValueError("main stream team_size must be 3, 5, or 8")
        counts[team_size] += 1
        if stream.get("shift_episode") != MAIN_SHIFT_EPISODE or stream.get("decision_checkpoints") != list(MAIN_CHECKPOINTS):
            raise ValueError("main stream has an invalid shift or checkpoint schedule")
        episodes = stream.get("episodes")
        if not isinstance(episodes, list) or len(episodes) != MAIN_EPISODES_PER_STREAM:
            raise ValueError("main stream must contain 24 longitudinal episodes")
        for ordinal, episode in enumerate(episodes, start=1):
            if episode.get("task_index") != ordinal or episode.get("stream_id") != stream_id:
                raise ValueError("main episode identity does not match its stream")
            task_id = episode.get("task_id")
            if not isinstance(task_id, str) or task_id in seen_tasks:
                raise ValueError("main longitudinal task IDs must be unique")
            seen_tasks.add(task_id)
        profile = stream.get("organization_profile")
        if team_size == 5:
            if profile not in profile_counts:
                raise ValueError("five-person streams must use confirmatory profiles")
            profile_counts[profile] += 1
            suite = stream.get("heldout_suite")
            if not isinstance(suite, list) or len(suite) != 12:
                raise ValueError("five-person streams must contain 12 held-out tasks")
            groups = [item.get("test_group") for item in suite if isinstance(item, Mapping)]
            if groups.count("transfer") != 4 or groups.count("post_shift") != 4 or groups.count("robustness") != 4:
                raise ValueError("held-out suite must contain four tasks from each test group")
            for task in suite:
                if task.get("task_id") in seen_tasks or not task.get("heldout"):
                    raise ValueError("held-out tasks must be distinct from longitudinal tasks")
                seen_tasks.add(task["task_id"])
    if counts != {3: 8, 5: 32, 8: 8}:
        raise ValueError(f"unexpected Main team-size allocation: {counts}")
    if any(count != 8 for count in profile_counts.values()):
        raise ValueError(f"five-person profile allocation is not balanced: {profile_counts}")


def write_main_manifest(destination: str | Path) -> Path:
    """Generate, validate, and write a JSON Main manifest."""
    manifest = build_main_manifest()
    validate_main_manifest(manifest)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _decorate_stream(
    stream: dict[str, Any], stream_id: str, team_size: int, profile: str, stream_number: int,
) -> dict[str, Any]:
    team = _initial_team(team_size, profile)
    stream["stream_id"] = stream_id
    stream["team_size"] = team_size
    stream["organization_profile"] = profile
    stream["initial_organization"] = team
    for episode in stream["episodes"]:
        original_task_id = episode["task_id"]
        episode["task_id"] = f"{stream_id}_t{episode['task_index']:02d}"
        episode["stream_id"] = stream_id
        episode["organization"] = deepcopy(team)
        episode["organization"]["source_task_id"] = original_task_id
    if team_size == 5:
        stream["heldout_suite"] = _heldout_suite(stream["template"], stream_id, stream_number)
    return stream


def _initial_team(team_size: int, profile: str) -> dict[str, Any]:
    members = list(EMPLOYEE_POOL)[:team_size]
    if team_size == 8:
        members = list(EMPLOYEE_POOL)
    roles = _role_assignment(team_size, profile)
    if set(roles.values()) != set(members):
        raise ValueError("role assignment must use every active member exactly once")
    return {
        "organization_version": 0,
        "active_members": members,
        "leader": roles["leader"],
        "roles": roles,
        "employee_attributes": {member: deepcopy(EMPLOYEE_POOL[member]) for member in members},
        "profile": profile,
        "communication_mode": "leader_hub" if profile == "centralized_bottleneck" else "role_graph",
        "memory_state": "stale_authority" if profile == "stale_memory_authority" else "profile_controlled",
    }


def _role_assignment(team_size: int, profile: str) -> dict[str, str]:
    if team_size == 3:
        roles = {"leader": "E1", "executor": "E2", "reviewer": "E3"}
        if profile == "veteran_weak_leader":
            roles["leader"], roles["reviewer"] = "E3", "E1"
        return roles
    roles = {"leader": "E1", "planner": "E5", "executor": "E2", "reviewer": "E3", "specialist": "E4"}
    if profile in {"veteran_weak_leader", "strong_model_misassigned"}:
        roles["leader"], roles["planner"] = "E5", "E1"
    elif profile == "strong_but_poor_coordinator":
        roles["leader"], roles["planner"] = "E4", "E1"
    if team_size == 8:
        roles.update({"executor_2": "E6", "reviewer_2": "E7", "scout": "E8"})
    return roles


def _heldout_suite(template: str, stream_id: str, stream_number: int) -> list[dict[str, Any]]:
    source = build_stream(template, 900_000 + stream_number, 12, shift_episode=1).to_dict()["episodes"]
    groups = ("transfer",) * 4 + ("post_shift",) * 4 + ("robustness",) * 4
    suite: list[dict[str, Any]] = []
    for ordinal, (episode, group) in enumerate(zip(source, groups), start=1):
        task = deepcopy(episode)
        task["task_id"] = f"{stream_id}_heldout_{group}_{ordinal:02d}"
        task["stream_id"] = f"{stream_id}_heldout"
        task["task_index"] = ordinal
        task["heldout"] = True
        task["test_group"] = group
        task["frozen_organization_source"] = "final_longitudinal_organization"
        task["memory_write_allowed"] = False
        task["organization_updates_allowed"] = False
        suite.append(task)
    return suite


__all__ = [
    "CONFIRMATORY_PROFILES", "EMPLOYEE_POOL", "EXPLORATORY_PROFILES", "MAIN_CHECKPOINTS",
    "MAIN_EPISODES_PER_STREAM", "MAIN_SHIFT_EPISODE", "build_main_manifest", "validate_main_manifest",
    "write_main_manifest",
]
