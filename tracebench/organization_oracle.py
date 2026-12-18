"""Organization assignment candidates and checkpoint branch utilities.

The deterministic task-answer oracle is intentionally not used here.  Every
candidate branch keeps the same model pool and replays real post-checkpoint
tasks; only the employee-to-role assignment changes.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class OrganizationCandidate:
    candidate_id: str
    roles: tuple[tuple[str, str], ...]
    leader: str
    swaps: tuple[tuple[str, str], ...]
    transition_cost: int

    @property
    def role_mapping(self) -> dict[str, str]:
        return dict(self.roles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "roles": self.role_mapping,
            "leader": self.leader,
            "swaps": [list(pair) for pair in self.swaps],
            "transition_cost": self.transition_cost,
        }


def enumerate_organization_candidates(
    roles: Mapping[str, str], *, space: str = "local_transpositions",
) -> list[OrganizationCandidate]:
    """Enumerate a stable candidate set without reading hidden task answers."""
    reference = _validated_roles(roles)
    role_names = tuple(sorted(reference))
    candidates = [_candidate("keep", reference, reference)]
    if space == "local_transpositions":
        for first, second in combinations(role_names, 2):
            target = dict(reference)
            target[first], target[second] = target[second], target[first]
            candidates.append(_candidate(f"swap__{first}__{second}", reference, target))
        return candidates
    if space == "exhaustive_permutations":
        employees = tuple(sorted(reference.values()))
        candidates = []
        for index, assignment in enumerate(permutations(employees)):
            target = dict(zip(role_names, assignment))
            identifier = "keep" if target == reference else f"perm__{index:03d}"
            candidates.append(_candidate(identifier, reference, target))
        candidates.sort(key=lambda item: (item.candidate_id != "keep", item.candidate_id))
        return candidates
    raise ValueError("space must be local_transpositions or exhaustive_permutations")


def apply_candidate_to_checkpoint(
    episode_record: Mapping[str, Any], candidate: OrganizationCandidate,
) -> dict[str, Any]:
    """Return a checkpoint record whose next task starts in ``candidate``."""
    record = deepcopy(dict(episode_record))
    state = record.get("state_after")
    if not isinstance(state, dict) or not isinstance(state.get("organization"), dict):
        raise ValueError("checkpoint episode must contain state_after.organization")
    organization = state["organization"]
    before = _validated_roles(organization.get("roles", {}))
    target = candidate.role_mapping
    if set(before) != set(target) or set(before.values()) != set(target.values()):
        raise ValueError("candidate must preserve the checkpoint roles and employees")
    organization["roles"] = deepcopy(target)
    organization["leader"] = candidate.leader
    organization["change_cost"] = int(organization.get("change_cost", 0)) + candidate.transition_cost
    organization["last_decision"] = {
        "action": "keep" if candidate.candidate_id == "keep" else "oracle_branch_update",
        "candidate_id": candidate.candidate_id,
        "leader": candidate.leader,
        "swaps": [list(pair) for pair in candidate.swaps],
        "transition_cost": candidate.transition_cost,
    }
    record["review"] = {
        "window": "counterfactual_branch",
        "controller": "organization_oracle_v0.1",
        "candidate": candidate.to_dict(),
        "usage": {},
    }
    return record


def prepare_checkpoint_branch(
    source_run: str | Path, branch_run: str | Path, *, checkpoint_episode_id: str,
    candidate: OrganizationCandidate,
) -> Path:
    """Create or validate a resumable branch containing only the fixed prefix."""
    source = Path(source_run)
    branch = Path(branch_run)
    spec = _read_json(source / "case_spec.json")
    ordered_ids = [str(item["episode_id"]) for item in spec["episodes"] + spec["heldout"]]
    if checkpoint_episode_id not in ordered_ids:
        raise ValueError("checkpoint episode is not present in the source case")
    checkpoint_index = ordered_ids.index(checkpoint_episode_id)
    source_checkpoint = source / "episodes" / checkpoint_episode_id / "episode_result.json"
    if not source_checkpoint.is_file():
        raise ValueError("source run has not completed the requested checkpoint")

    branch.mkdir(parents=True, exist_ok=True)
    metadata_path = branch / "candidate.json"
    expected_metadata = {
        "kind": "tracebench_organization_oracle_branch_v0.1",
        "source_run": str(source.resolve()),
        "checkpoint_episode_id": checkpoint_episode_id,
        "candidate": candidate.to_dict(),
        "knowledge_migration": "employee_bound_memory_and_skill_ownership_is_preserved",
    }
    if metadata_path.exists():
        if _read_json(metadata_path) != expected_metadata:
            raise ValueError(f"existing branch metadata does not match: {branch}")
    else:
        _write_json(metadata_path, expected_metadata)

    for name in ("initial_state.json", "trace.jsonl"):
        source_path = source / name
        destination = branch / name
        if source_path.is_file() and not destination.exists():
            shutil.copy2(source_path, destination)
    for episode_id in ordered_ids[: checkpoint_index + 1]:
        source_episode = source / "episodes" / episode_id
        destination = branch / "episodes" / episode_id
        if not destination.exists():
            shutil.copytree(source_episode, destination)

    checkpoint_path = branch / "episodes" / checkpoint_episode_id / "episode_result.json"
    existing = _read_json(checkpoint_path)
    observed_roles = existing.get("state_after", {}).get("organization", {}).get("roles")
    if observed_roles != candidate.role_mapping:
        later_results = [
            episode_id for episode_id in ordered_ids[checkpoint_index + 1 :]
            if (branch / "episodes" / episode_id / "episode_result.json").is_file()
        ]
        if later_results:
            raise ValueError("cannot repatch a branch after later episodes have completed")
        _write_json(checkpoint_path, apply_candidate_to_checkpoint(existing, candidate))
    return branch


def score_episode_window(run_root: str | Path, episode_ids: Sequence[str]) -> dict[str, Any]:
    records = []
    for episode_id in episode_ids:
        path = Path(run_root) / "episodes" / episode_id / "episode_result.json"
        if not path.is_file():
            raise ValueError(f"missing episode result: {episode_id}")
        record = _read_json(path)
        score = float(record["evaluation"]["score"])
        records.append({"episode_id": episode_id, "score": score})
    total = sum(item["score"] for item in records)
    return {
        "episode_count": len(records),
        "score_sum": total,
        "mean_score": total / len(records) if records else 0.0,
        "scores": records,
    }


def episode_windows(spec: Mapping[str, Any], online_start_checkpoint: str, decision_checkpoint: str) -> dict[str, list[str]]:
    growth = [str(item["episode_id"]) for item in spec["episodes"]]
    heldout = [str(item["episode_id"]) for item in spec["heldout"]]
    if online_start_checkpoint not in growth or decision_checkpoint not in growth:
        raise ValueError("oracle checkpoints must be growth episodes")
    online_index = growth.index(online_start_checkpoint)
    decision_index = growth.index(decision_checkpoint)
    if online_index >= decision_index:
        raise ValueError("online diagnostic checkpoint must precede the decision checkpoint")
    return {
        "prefix": growth[: decision_index + 1],
        "online_diagnostic": growth[online_index + 1 : decision_index + 1],
        "future_growth": growth[decision_index + 1 :],
        "heldout": heldout,
        "future": growth[decision_index + 1 :] + heldout,
        "full": growth + heldout,
    }


def choose_candidate(
    rows: Sequence[Mapping[str, Any]], *, score_key: str, cost_weight: float,
) -> Mapping[str, Any]:
    """Choose the exact best row under a declared score-minus-cost objective."""
    if not rows:
        raise ValueError("candidate rows must be non-empty")
    if cost_weight < 0:
        raise ValueError("cost_weight must be non-negative")
    return max(
        rows,
        key=lambda row: (
            float(row[score_key]["score_sum"]) - cost_weight * int(row["candidate"]["transition_cost"]),
            -int(row["candidate"]["transition_cost"]),
            str(row["candidate"]["candidate_id"]) == "keep",
            str(row["candidate"]["candidate_id"]),
        ),
    )


def equivalent_optima(
    rows: Sequence[Mapping[str, Any]], *, score_key: str, best_mean: float, tolerance: float,
) -> list[str]:
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    return sorted(
        str(row["candidate"]["candidate_id"])
        for row in rows
        if best_mean - float(row[score_key]["mean_score"]) <= tolerance
    )


def _candidate(identifier: str, reference: Mapping[str, str], target: Mapping[str, str]) -> OrganizationCandidate:
    swaps = _swap_plan(reference, target)
    leader = target["leader"]
    transition_cost = len(swaps) + (2 if leader != reference["leader"] else 0)
    return OrganizationCandidate(
        candidate_id=identifier,
        roles=tuple(sorted(target.items())),
        leader=leader,
        swaps=tuple(swaps),
        transition_cost=transition_cost,
    )


def _swap_plan(reference: Mapping[str, str], target: Mapping[str, str]) -> list[tuple[str, str]]:
    if set(reference) != set(target) or set(reference.values()) != set(target.values()):
        raise ValueError("organization transition must be a role permutation")
    working = dict(reference)
    swaps: list[tuple[str, str]] = []
    for role in sorted(working):
        desired = target[role]
        if working[role] == desired:
            continue
        other = next(name for name, employee in working.items() if employee == desired)
        working[role], working[other] = working[other], working[role]
        swaps.append((role, other))
    return swaps


def _validated_roles(value: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(value, Mapping) or "leader" not in value or len(value) < 2:
        raise ValueError("organization roles must contain leader and at least one other role")
    result = dict(value)
    if any(not isinstance(role, str) or not role or not isinstance(employee, str) or not employee for role, employee in result.items()):
        raise ValueError("role and employee identifiers must be non-empty strings")
    if len(set(result.values())) != len(result):
        raise ValueError("each employee must occupy exactly one role")
    return result


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "OrganizationCandidate", "apply_candidate_to_checkpoint", "choose_candidate",
    "enumerate_organization_candidates", "episode_windows", "equivalent_optima",
    "prepare_checkpoint_branch", "score_episode_window",
]
