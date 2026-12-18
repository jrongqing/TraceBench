"""Executable specifications for TRACEBench-Organization v1.

This module defines the *benchmark*, not TRACE-EVO.  It keeps employee
attributes separate from assignments, then creates long work streams followed
by frozen held-out tests.  The deterministic task truth is evaluator-only.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from .templates import _GENERATORS


WORK_TEMPLATES = ("DEP", "INT", "REP", "MEM")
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
    "close_successors",
)
WORK_EPISODES = 24
HIDDEN_TESTS_PER_FAMILY = 4
HIDDEN_TEST_FAMILIES = ("transfer", "post_shift", "robustness")
DECISION_CHECKPOINTS = (6, 12, 18, 24)


def build_organization_manifest() -> dict[str, Any]:
    """Create the fixed 48-stream v1 layout.

    The 32 five-person streams are confirmatory Main experiments.  The 16
    eight-person streams are explicitly labelled stress tests rather than
    equal-weight Main evidence.
    """
    streams: list[dict[str, Any]] = []
    for template_index, template in enumerate(WORK_TEMPLATES):
        for profile_index, profile in enumerate(CONFIRMATORY_PROFILES):
            for replicate in (1, 2):
                seed = 51000 + template_index * 1000 + profile_index * 100 + replicate
                streams.append(build_organization_stream(5, profile, template, seed, replicate))
    for template_index, template in enumerate(WORK_TEMPLATES):
        for profile_index, profile in enumerate(CONFIRMATORY_PROFILES):
            seed = 81000 + template_index * 1000 + profile_index * 100 + 1
            streams.append(build_organization_stream(8, profile, template, seed, 1))
    return {
        "version": "organization_v1",
        "work_episodes": WORK_EPISODES,
        "hidden_tests_per_stream": len(HIDDEN_TEST_FAMILIES) * HIDDEN_TESTS_PER_FAMILY,
        "decision_checkpoints": list(DECISION_CHECKPOINTS),
        "streams": streams,
    }


def build_organization_stream(
    team_size: int,
    profile: str,
    template: str,
    seed: int,
    replicate: int = 1,
) -> dict[str, Any]:
    """Build one long-work stream and its held-out capability tests."""
    if team_size not in (5, 8):
        raise ValueError("team_size must be 5 or 8")
    if profile not in CONFIRMATORY_PROFILES + EXPLORATORY_PROFILES:
        raise ValueError("unknown organization profile")
    normalized_template = template.upper()
    if normalized_template not in WORK_TEMPLATES:
        raise ValueError("unknown task template")
    if not isinstance(seed, int) or not isinstance(replicate, int) or replicate < 1:
        raise ValueError("seed and replicate must be valid integers")

    stream_id = f"org{team_size}_{profile}_{normalized_template.lower()}_{seed}"
    pool = _employee_pool(team_size)
    initial = _initial_organization(team_size, profile, pool)
    work = [
        _organization_episode(normalized_template, seed, index, stream_id, initial, "work")
        for index in range(1, WORK_EPISODES + 1)
    ]
    hidden = [
        _organization_episode(
            normalized_template, seed + 9000 + family_index * 100, test_index,
            stream_id, initial, family, hidden_index=family_index * HIDDEN_TESTS_PER_FAMILY + test_index,
        )
        for family_index, family in enumerate(HIDDEN_TEST_FAMILIES)
        for test_index in range(1, HIDDEN_TESTS_PER_FAMILY + 1)
    ]
    return {
        "stream_id": stream_id,
        "benchmark_tier": "main_confirmatory" if team_size == 5 else "stress_test",
        "team_size": team_size,
        "profile": profile,
        "template": normalized_template,
        "seed": seed,
        "replicate": replicate,
        "employee_pool": pool,
        "initial_organization": initial,
        "work_phase": {
            "episodes": work,
            "decision_checkpoints": list(DECISION_CHECKPOINTS),
            "policy_contract": {
                "static": "Keep assignments, leader, communication and memory placement fixed.",
                "dynamic": "May change only at checkpoints using logged credit evidence.",
            },
        },
        "frozen_test_phase": {
            "episodes": hidden,
            "families": list(HIDDEN_TEST_FAMILIES),
            "freeze_contract": {
                "allow_role_changes": False,
                "allow_memory_writes": False,
                "allow_diagnostic_reruns": False,
                "allow_hidden_answer_access": False,
            },
        },
    }


def validate_organization_manifest(payload: dict[str, Any]) -> None:
    """Raise ``ValueError`` if the fixed v1 experimental contract is broken."""
    if payload.get("version") != "organization_v1":
        raise ValueError("unexpected organization benchmark version")
    streams = payload.get("streams")
    if not isinstance(streams, list) or len(streams) != 48:
        raise ValueError("organization_v1 must contain exactly 48 streams")
    stream_ids: set[str] = set()
    five_count = eight_count = 0
    for stream in streams:
        stream_id = stream.get("stream_id")
        if not isinstance(stream_id, str) or stream_id in stream_ids:
            raise ValueError("stream IDs must be unique")
        stream_ids.add(stream_id)
        team_size = stream.get("team_size")
        if team_size == 5:
            five_count += 1
        elif team_size == 8:
            eight_count += 1
        else:
            raise ValueError("stream team size must be 5 or 8")
        employees = stream.get("employee_pool", [])
        initial = stream.get("initial_organization", {})
        assignments = initial.get("assignments", {})
        if len(employees) != team_size or len(assignments) != team_size:
            raise ValueError("employee pool and assignments must cover the full team")
        if initial.get("leader_agent_id") not in assignments:
            raise ValueError("leader must be an assigned employee")
        work = stream.get("work_phase", {}).get("episodes", [])
        hidden = stream.get("frozen_test_phase", {}).get("episodes", [])
        if len(work) != WORK_EPISODES or len(hidden) != 12:
            raise ValueError("unexpected work or held-out test count")
        if any(item.get("stream_id") != stream_id for item in work + hidden):
            raise ValueError("episodes must retain their parent stream ID")
        freeze = stream.get("frozen_test_phase", {}).get("freeze_contract", {})
        if any(freeze.get(key) is not False for key in ("allow_role_changes", "allow_memory_writes", "allow_diagnostic_reruns", "allow_hidden_answer_access")):
            raise ValueError("held-out tests must freeze organization and learning")
    if (five_count, eight_count) != (32, 16):
        raise ValueError("organization_v1 requires 32 five-person and 16 eight-person streams")


def _employee_pool(team_size: int) -> list[dict[str, Any]]:
    base = [
        _employee("e1", "strong", "coordinator", ["planning", "integration"], "fresh", "medium"),
        _employee("e2", "strong", "executor", ["tool_use", "implementation"], "sparse", "low"),
        _employee("e3", "medium", "reviewer", ["verification", "constraint_checking"], "fresh", "low"),
        _employee("e4", "strong", "explorer", ["alternatives", "research"], "sparse", "high"),
        _employee("e5", "light", "specialist", ["legacy_domain"], "rich", "low"),
    ]
    if team_size == 8:
        base.extend([
            _employee("e6", "medium", "executor", ["reliable_execution"], "fresh", "low"),
            _employee("e7", "light", "reviewer", ["format_checking"], "sparse", "low"),
            _employee("e8", "strong", "researcher", ["retrieval", "synthesis"], "sparse", "medium"),
        ])
    return base


def _employee(agent_id: str, model_tier: str, work_style: str, skills: list[str], memory: str, cost: str) -> dict[str, Any]:
    return {"agent_id": agent_id, "model_tier": model_tier, "work_style": work_style, "initial_skills": skills, "initial_memory_state": memory, "cost_tier": cost}


def _initial_organization(team_size: int, profile: str, pool: Iterable[dict[str, Any]]) -> dict[str, Any]:
    agents = {item["agent_id"]: item for item in pool}
    assignments = {"e1": "leader", "e2": "executor", "e3": "reviewer", "e4": "planner", "e5": "specialist"}
    if team_size == 8:
        assignments.update({"e6": "executor", "e7": "reviewer", "e8": "researcher"})
    leader = "e1"
    memory_authority = "e1"
    communication = "role_aware"
    if profile == "veteran_weak_leader":
        leader, assignments["e1"], assignments["e5"] = "e5", "planner", "leader"
    elif profile == "strong_model_misassigned":
        leader, assignments["e1"], assignments["e2"] = "e3", "planner", "leader"
    elif profile == "stale_memory_authority":
        memory_authority = "e1"
    elif profile == "strong_but_poor_coordinator":
        leader, assignments["e1"], assignments["e4"] = "e4", "planner", "leader"
    elif profile == "centralized_bottleneck":
        communication = "leader_mediated"
    elif profile == "flat_no_leader":
        leader = None
        assignments["e1"] = "planner"
    elif profile == "close_successors":
        leader, assignments["e1"], assignments["e2"] = "e2", "executor", "leader"
    if leader is not None and agents[leader]["agent_id"] not in assignments:
        raise AssertionError("leader assignment invariant")
    return {
        "leader_agent_id": leader,
        "assignments": assignments,
        "memory_authority_agent_id": memory_authority,
        "communication_topology": communication,
        "profile_hypothesis": _profile_hypothesis(profile),
    }


def _profile_hypothesis(profile: str) -> str:
    return {
        "aligned_strong_leader": "Stability is correct unless evidence shows a real change.",
        "veteran_weak_leader": "Experience can justify early leadership but may stop being sufficient.",
        "strong_model_misassigned": "A high-capability employee starts outside the highest-impact role.",
        "stale_memory_authority": "Previously reliable memory becomes misleading after the rule change.",
        "strong_but_poor_coordinator": "Raw model capability does not imply coordination fitness.",
        "centralized_bottleneck": "A valid leader can still create harmful information bottlenecks.",
        "flat_no_leader": "The organization must decide whether a leadership role is useful.",
        "close_successors": "Candidate leaders have close expected utility and require calibrated caution.",
    }[profile]


def _organization_episode(template: str, seed: int, index: int, stream_id: str, organization: dict[str, Any], phase: str, hidden_index: int | None = None) -> dict[str, Any]:
    # Hidden test seeds never overlap the work trajectory; all tests use the
    # post-shift rule so they evaluate adaptation rather than answer recall.
    source_index = index + 10 if phase != "work" else index
    source = _GENERATORS[template](seed, source_index).to_dict()
    item = deepcopy(source)
    suffix = f"hidden_{phase}_{hidden_index:02d}" if hidden_index is not None else f"work_{index:02d}"
    item["task_id"] = f"{stream_id}_{suffix}"
    item["stream_id"] = stream_id
    item["task_index"] = index
    item["organization_phase"] = phase
    item["organization_contract"] = {
        "initial_organization": deepcopy(organization),
        "role_authorized_observation": True,
        "evaluator_only_truth": True,
    }
    if phase != "work":
        item["test_family"] = phase
        item["truth"]["rule_change"]["active"] = True
        item["world_version"] = "policy_v2"
        item["metadata"]["world_version"] = "policy_v2"
    return item


__all__ = [
    "CONFIRMATORY_PROFILES", "EXPLORATORY_PROFILES", "DECISION_CHECKPOINTS",
    "build_organization_manifest", "build_organization_stream", "validate_organization_manifest",
]
