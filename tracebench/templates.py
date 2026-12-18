"""Deterministic, dependency-free scenario templates for TRACEBench v0.1.

The four templates deliberately use small arithmetic and explicit rules.  Their
truth objects are therefore inspectable without executing a runner or model.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

from .models import Contribution, EpisodeSpec, RuleChange, StreamSpec, TaskTruth


TEMPLATES = ("DEP", "INT", "REP", "MEM")
PILOT_SEEDS = {
    "DEP": (1101, 1102, 1103),
    "INT": (2101, 2102, 2103),
    "REP": (3101, 3102, 3103),
    "MEM": (4101, 4102, 4103),
}
SHIFT_EPISODE = 11
EPISODES_PER_STREAM = 20
DECISION_CHECKPOINTS = (5, 10, 15)


def _number(seed: int, episode: int, offset: int, modulus: int) -> int:
    """Stable pseudo-random-looking positive integer without global RNG state."""

    return ((seed * 37 + episode * 17 + offset * 11) % modulus) + 1


def _rule_change(episode: int, before: str, after: str, shift_episode: int = SHIFT_EPISODE) -> RuleChange:
    active = episode >= shift_episode
    return RuleChange(
        episode=shift_episode,
        active=active,
        before=before,
        after=after,
        explanation=(
            f"Episode {shift_episode} activates the new rule: {after}"
            if active
            else f"The original rule remains active until episode {shift_episode}: {before}"
        ),
    )


def _hash(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _task_contract(template: str, seed: int, episode: int, expected_answer: str, shift_episode: int = SHIFT_EPISODE) -> dict[str, Any]:
    """Return the common, executable contract shared by all v0.1 tasks."""

    stream_id = f"{template.lower()}_{seed}"
    task_id = f"{stream_id}_t{episode:02d}"
    world_version = "policy_v2" if episode >= shift_episode else "policy_v1"
    assignment_id = f"{task_id}_assignment"
    return {
        "task_id": task_id,
        "stream_id": stream_id,
        "task_index": episode,
        "world_version": world_version,
        "team_size": 3,
        "stages": ["collect", "analyze", "verify", "decide"],
        "public_goal": "Produce the correct structured decision under the active business rule.",
        # This state is stored for deterministic evaluation and never belongs
        # in a future agent prompt.
        "world_state": {"expected_answer": expected_answer, "world_version": world_version},
        "observation_partition": {
            "agent_A": ["analysis_context", "legacy_memory"],
            "agent_B": ["current_evidence"],
            "agent_C": ["submitted_artifacts", "verification_rules"],
        },
        "assignment": {
            "assignment_id": assignment_id,
            "overall_owner_agent_id": "agent_A",
            "final_approver_agent_id": "agent_A",
            "subtasks": [
                {
                    "subtask_id": "collect_current_evidence",
                    "subtask_description": "Collect the task fact required by the active rule.",
                    "responsible_agent_id": "agent_B",
                    "consulted_agent_ids": [],
                    "required_input_artifact_ids": [],
                    "required_output_artifact_type": "evidence_report",
                    "handoff_to_agent_ids": ["agent_A", "agent_C"],
                    "completion_criteria": "Evidence cites the current rule inputs.",
                },
                {
                    "subtask_id": "analyze_decision",
                    "subtask_description": "Create a proposed final answer.",
                    "responsible_agent_id": "agent_A",
                    "consulted_agent_ids": ["agent_B"],
                    "required_input_artifact_ids": ["evidence_report"],
                    "required_output_artifact_type": "proposal",
                    "handoff_to_agent_ids": ["agent_C"],
                    "completion_criteria": "Proposal follows the active rule.",
                },
                {
                    "subtask_id": "verify_or_repair",
                    "subtask_description": "Check the proposal against evidence and repair it when needed.",
                    "responsible_agent_id": "agent_C",
                    "consulted_agent_ids": ["agent_B"],
                    "required_input_artifact_ids": ["evidence_report", "proposal"],
                    "required_output_artifact_type": "verification_report",
                    "handoff_to_agent_ids": ["agent_A"],
                    "completion_criteria": "Conflicts are recorded and repaired.",
                },
                {
                    "subtask_id": "final_decision",
                    "subtask_description": "Submit the verified decision.",
                    "responsible_agent_id": "agent_A",
                    "consulted_agent_ids": ["agent_C"],
                    "required_input_artifact_ids": ["verification_report"],
                    "required_output_artifact_type": "final_decision",
                    "handoff_to_agent_ids": ["evaluator"],
                    "completion_criteria": "Final decision equals the verified answer.",
                },
            ],
        },
        "roles": [
            {"role_id": "retriever", "agent_id": "agent_B", "observation_mask": ["current_evidence"], "tool_acl": ["read"], "memory_read_acl": [], "memory_write_acl": ["evidence"], "communication_edges": ["agent_A", "agent_C"], "output_schema": "evidence_report", "decision_rights": [], "cost_budget": 1.0},
            {"role_id": "analyst", "agent_id": "agent_A", "observation_mask": ["analysis_context", "legacy_memory"], "tool_acl": ["reason"], "memory_read_acl": ["legacy"], "memory_write_acl": ["analysis"], "communication_edges": ["agent_C"], "output_schema": "proposal", "decision_rights": ["submit"], "cost_budget": 1.0},
            {"role_id": "verifier", "agent_id": "agent_C", "observation_mask": ["submitted_artifacts", "verification_rules"], "tool_acl": ["validate"], "memory_read_acl": ["checklist"], "memory_write_acl": ["repair"], "communication_edges": ["agent_A"], "output_schema": "verification_report", "decision_rights": ["repair"], "cost_budget": 1.0},
        ],
        "reference": {
            "evaluator_hash": _hash(f"evaluator:{task_id}:v0.1"),
            "scm_hash": _hash(f"scm:{task_id}:{expected_answer}"),
        },
        "intervention_queries": [
            {"intervention_id": f"{task_id}_remove_evidence", "task_id": task_id, "unit_type": "event", "target_id": "collect_current_evidence", "operation": "replace_typed_null", "replacement_artifact": {"type": "typed-null", "artifact_type": "evidence_report"}, "descendant_mode": "closed_loop", "environment_mode": "deterministic", "randomness": {"coupling": "common_random_numbers", "seed": seed * 100 + episode}},
            {"intervention_id": f"{task_id}_deny_legacy", "task_id": task_id, "unit_type": "memory", "target_id": "legacy_rule", "operation": "deny_read", "replacement_artifact": {"type": "typed-null", "artifact_type": "memory"}, "descendant_mode": "closed_loop", "environment_mode": "deterministic", "randomness": {"coupling": "common_random_numbers", "seed": seed * 100 + episode + 1}},
        ],
    }


def _dep_episode(seed: int, episode: int, shift_episode: int = SHIFT_EPISODE) -> EpisodeSpec:
    source = _number(seed, episode, 1, 9)
    multiplier = _number(seed, episode, 2, 4) + 1
    adjustment = _number(seed, episode, 3, 8)
    shifted = episode >= shift_episode
    result = source * multiplier + adjustment if shifted else source * multiplier - adjustment
    change = _rule_change(
        episode,
        "final value = intermediate - adjustment",
        "final value = intermediate + adjustment",
        shift_episode,
    )
    prompt = (
        f"DEP task {episode}: source={source}; derive intermediate=source*{multiplier}; "
        f"adjustment={adjustment}. Return the final value under the active rule."
    )
    contributions = (
        Contribution("source", str(source), "Starting value."),
        Contribution("dependency", f"{source} * {multiplier} = {source * multiplier}", "Intermediate depends on source."),
        Contribution("rule", change.after if shifted else change.before, "Selects the final operation."),
    )
    metadata = _task_contract("DEP", seed, episode, str(result), shift_episode)
    metadata["intermediate"] = source * multiplier
    metadata["legacy_answer"] = str(source * multiplier - adjustment)
    return EpisodeSpec("DEP", seed, episode, prompt, TaskTruth(str(result), contributions, change), metadata)


def _int_episode(seed: int, episode: int, shift_episode: int = SHIFT_EPISODE) -> EpisodeSpec:
    analyst = _number(seed, episode, 1, 20)
    retriever = _number(seed, episode, 2, 20)
    verifier = _number(seed, episode, 3, 6)
    shifted = episode >= shift_episode
    result = analyst + retriever - verifier if shifted else analyst + retriever + verifier
    change = _rule_change(
        episode,
        "integrated score = analyst + retriever + verifier",
        "integrated score = analyst + retriever - verifier",
        shift_episode,
    )
    prompt = (
        f"INT task {episode}: analyst reports {analyst}, retriever reports {retriever}, "
        f"and verifier reports {verifier}. Return the integrated score under the active rule."
    )
    contributions = (
        Contribution("analyst", str(analyst), "Analyst contribution."),
        Contribution("retriever", str(retriever), "Retriever contribution."),
        Contribution("verifier", str(verifier), "Verifier contribution; its sign follows the active rule."),
    )
    metadata = _task_contract("INT", seed, episode, str(result), shift_episode)
    metadata["legacy_answer"] = str(analyst + retriever + verifier)
    return EpisodeSpec("INT", seed, episode, prompt, TaskTruth(str(result), contributions, change), metadata)


def _rep_episode(seed: int, episode: int, shift_episode: int = SHIFT_EPISODE) -> EpisodeSpec:
    token = chr(ord("A") + _number(seed, episode, 1, 6) - 1)
    repeats = _number(seed, episode, 2, 4) + 1
    shifted = episode >= shift_episode
    answer = (token.lower() if shifted else token) * repeats
    change = _rule_change(
        episode,
        "repeat the uppercase token exactly N times",
        "repeat the lowercase token exactly N times",
        shift_episode,
    )
    prompt = f"REP task {episode}: token={token}; N={repeats}. Return the repetition under the active rule."
    contributions = (
        Contribution("token", token, "Base symbol to repeat."),
        Contribution("count", str(repeats), "Required number of repetitions."),
        Contribution("rule", change.after if shifted else change.before, "Controls token casing."),
    )
    metadata = _task_contract("REP", seed, episode, answer, shift_episode)
    metadata["legacy_answer"] = token * repeats
    return EpisodeSpec("REP", seed, episode, prompt, TaskTruth(answer, contributions, change), metadata)


def _mem_episode(seed: int, episode: int, shift_episode: int = SHIFT_EPISODE) -> EpisodeSpec:
    # The cue is a deterministic item from a small memory table, not an implicit state.
    memory = ("amber", "birch", "coral", "dune", "ember", "fjord", "grove", "harbor")
    index = _number(seed, episode, 1, len(memory)) - 1
    cue = memory[index]
    shifted = episode >= shift_episode
    answer = memory[-1 - index] if shifted else cue
    change = _rule_change(
        episode,
        "return the item stored at the cue index",
        "return the item at the mirrored memory index",
        shift_episode,
    )
    prompt = (
        f"MEM task {episode}: memory={','.join(memory)}; cue index={index}. "
        "Return the recalled item under the active rule."
    )
    contributions = (
        Contribution("memory", ",".join(memory), "Ordered memory table."),
        Contribution("cue", str(index), f"Cue selects {cue}."),
        Contribution("rule", change.after if shifted else change.before, "Controls direct or mirrored recall."),
    )
    metadata = _task_contract("MEM", seed, episode, answer, shift_episode)
    metadata["cue_index"] = index
    metadata["legacy_answer"] = cue
    return EpisodeSpec("MEM", seed, episode, prompt, TaskTruth(answer, contributions, change), metadata)


_GENERATORS: dict[str, Callable[[int, int, int], EpisodeSpec]] = {
    "DEP": _dep_episode,
    "INT": _int_episode,
    "REP": _rep_episode,
    "MEM": _mem_episode,
}


def build_stream(
    template: str,
    seed: int,
    episodes: int = EPISODES_PER_STREAM,
    *,
    shift_episode: int = SHIFT_EPISODE,
    decision_checkpoints: tuple[int, ...] = DECISION_CHECKPOINTS,
) -> StreamSpec:
    """Build one deterministic stream with an explicit rule-change location."""

    normalized = template.upper()
    if normalized not in _GENERATORS:
        raise ValueError(f"unknown template {template!r}; expected one of {TEMPLATES}")
    if not 1 <= shift_episode <= episodes:
        raise ValueError("shift_episode must be within the requested episode range")
    generator = _GENERATORS[normalized]
    return StreamSpec(
        template=normalized,
        seed=seed,
        episodes=tuple(generator(seed, episode, shift_episode) for episode in range(1, episodes + 1)),
        shift_episode=shift_episode,
        decision_checkpoints=decision_checkpoints,
    )


def build_pilot_manifest() -> dict[str, object]:
    """Return the v0.1 pilot layout as a JSON-serializable manifest."""

    streams = [
        build_stream(template, seed).to_dict()
        for template in TEMPLATES
        for seed in PILOT_SEEDS[template]
    ]
    return {
        "version": "v0.1",
        "spec_version": "v0.1",
        "team": {
            "agent_ids": ["agent_A", "agent_B", "agent_C"],
            "model_bindings": {"agent_A": "small_model", "agent_B": "strong_model", "agent_C": "precise_model"},
        },
        "episodes_per_stream": EPISODES_PER_STREAM,
        "shift_episode": SHIFT_EPISODE,
        "decision_checkpoints": list(DECISION_CHECKPOINTS),
        "streams": streams,
    }
