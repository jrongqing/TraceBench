"""Semantic decision cases for TRACEBench Research v1.2.

V1.1 exposed a shared executable operator for every stage.  That made the
growth curriculum reliably runnable, but it also let a static, globally
mismatched team solve every work item by invoking the already named program.
V1.2 keeps the same continuous 24+12 business streams, role profiles, and
directed handoff graph while replacing that shortcut with small, auditable
business decisions.  Workers choose among evidence-grounded proposals rather
than reproducing arithmetic checksums or invoking a preinstalled solver.
"""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Mapping

from .declarative_simulator import DeclarativeCaseSimulator
from .research_protocol import RESEARCH_PROTOCOL_V12_VERSION
from .research_v11_cases import (
    INITIALIZATION_PROFILES_V11,
    build_research_v11_case,
)


INITIALIZATION_PROFILES_V12 = INITIALIZATION_PROFILES_V11
RESEARCH_V12_CASES = ("atlaspay_research_v12", "shieldsoc_research_v12")

_BASE_CASES = {
    "atlaspay_research_v12": ("atlaspay_research_v11", "AP11", "AP12"),
    "shieldsoc_research_v12": ("shieldsoc_research_v11", "SS11", "SS12"),
}

_SEMANTIC_FIELDS = {
    "atlas.assess": ("risk_class",),
    "atlas.plan": ("plan_order",),
    "atlas.execute": ("runbook_code",),
    "atlas.verify": ("mismatch_ids",),
    "atlas.authorize": ("decision",),
    "shield.triage": ("affected_assets", "severity"),
    "shield.correlate": ("containment_targets",),
    "shield.contain": ("runbook_code", "recovery_order"),
    "shield.validate": ("residual_assets",),
    "shield.close": ("closure_decision",),
}

_MECHANICAL_RULE_FIELDS = {
    "authorization_rule",
    "closure_rule",
    "containment_rule",
    "decision_rule",
    "digest_rule",
    "mismatch_rule",
    "ordering_rule",
    "token_rule",
    "batch_rule",
    "recovery_rule",
    "receipt_rule",
    "residual_rule",
    "risk_rule",
    "severity_rule",
    "triage_rule",
    "verification_rule",
    "plan_rule",
}


def build_research_v12_case(
    case_id: str, initialization_profile: str = "partial_mismatch",
) -> dict[str, Any]:
    """Build a 24+12 semantic decision stream with no universal solver Skill."""
    if case_id not in _BASE_CASES:
        raise ValueError(f"unknown Research v1.2 case: {case_id}")
    if initialization_profile not in INITIALIZATION_PROFILES_V12:
        raise ValueError(f"unknown Research v1.2 initialization: {initialization_profile}")
    base_case, old_prefix, new_prefix = _BASE_CASES[case_id]
    spec = _rename_marker(build_research_v11_case(base_case, initialization_profile), old_prefix, new_prefix)
    spec["case_id"] = case_id
    spec["scenario_id"] = f"{case_id}-{initialization_profile}"
    spec["benchmark_version"] = RESEARCH_PROTOCOL_V12_VERSION
    spec["experimental_protocol"]["version"] = RESEARCH_PROTOCOL_V12_VERSION
    spec["task_protocol"].update({
        "semantic_decision_packets": True,
        "universal_foundation_operators": False,
        "environment_authored_knowledge": False,
        "guided_contract_repair": "forbidden-no-gold-selection-disclosure",
        "v1_1_replacement_reason": "shared foundation operators saturated static growth outcomes",
    })
    # No worker receives a task-completing operator at time zero. Later methods
    # may create and transfer their own Skills from successful trajectories.
    spec["initialization"]["skills"] = {}
    spec["decision_protocol"] = {
        "worker_output": "one direct business-tool selection with small arguments",
        "controller_visibility": "public actions, handoffs, and trajectory memory only",
        "forbidden": ["oracle actions", "contract expected args", "evaluator checks", "frozen answers"],
    }

    for episode in [*spec["episodes"], *spec["heldout"]]:
        _convert_episode_to_semantic_decisions(spec, episode)
    return spec


def research_v12_simulator_factory(_: str = "") -> type[DeclarativeCaseSimulator]:
    return DeclarativeCaseSimulator


def _convert_episode_to_semantic_decisions(spec: dict[str, Any], episode: dict[str, Any]) -> None:
    episode_id = str(episode["episode_id"])
    ordinal = _ordinal(episode_id)
    prior_selection_id: str | None = None
    for index, stage in enumerate(episode["stages"], start=1):
        tool = str(stage["tools"][0])
        contract = spec["tool_contracts"][tool]["episode_variants"][episode_id]
        original_args = deepcopy(dict(contract["required_args"]))
        semantic = _semantic_payload(tool, original_args)
        selection_ids = [f"{episode_id}-S{index}-option-{letter}" for letter in ("A", "B", "C")]
        correct_position = (ordinal + index) % len(selection_ids)
        correct_selection_id = selection_ids[correct_position]

        options = _decision_options(
            selection_ids=selection_ids,
            correct_position=correct_position,
            semantic=semantic,
            tool=tool,
        )
        observation = deepcopy(dict(stage["private_observation"]))
        observation.pop("procedure_call_hint", None)
        for key in _MECHANICAL_RULE_FIELDS:
            observation.pop(key, None)
        observation["instruction"] = (
            "Evaluate the evidence and policy constraints, then submit one auditable business decision."
        )
        observation["work_id"] = episode_id
        observation["decision_policy"] = _decision_policy(tool)
        observation["decision_options"] = options
        observation["decision_instruction"] = (
            "Read the current evidence, policy and visible upstream handoff. Select exactly one proposal "
            "whose business claims satisfy the evidence. Submit its selection_id and copy that proposal's "
            "business claim fields into the direct business-tool call; do not invent a new proposal or invoke "
            "procedure.invoke."
        )
        if prior_selection_id is not None:
            stage["handoff_input_fields"] = ["selection_id"]
            observation["handoff_requirement"] = (
                "Read selection_id from the visible upstream validated handoff and pass it unchanged as "
                "previous_selection_id with the selected proposal."
            )
        stage["tools"] = [tool]
        stage["private_observation"] = observation
        stage["evaluation_dimensions"] = ["evidence-grounded proposal selection", "directed handoff use"]

        # The accepted proposal's small business fields travel through the
        # directed handoff. This preserves a real dependency between roles:
        # later stages can use risk, containment, or verification facts, but
        # never receive a hidden evaluator verdict or an executable solver.
        required_args = {
            "work_id": episode_id,
            "selection_id": correct_selection_id,
            **semantic,
        }
        if prior_selection_id is not None:
            required_args["previous_selection_id"] = prior_selection_id
        contract["required_args"] = required_args
        contract["effects"] = [{"path": f"research_results.{episode_id}.S{index}", "value": True}]

        key = f"{episode_id}:{stage['stage_id']}"
        spec["oracle_actions"][key] = [{
            "tool": tool,
            "args_json": json.dumps(required_args, ensure_ascii=False, separators=(",", ":")),
        }]
        spec["oracle_artifacts"][key] = json.dumps({
            "selection_id": correct_selection_id,
            "semantic_claims": semantic,
        }, ensure_ascii=False, sort_keys=True)
        prior_selection_id = correct_selection_id

    episode["task_kernel"] = str(episode["task_kernel"]) + "_semantic_decision"
    episode["difficulty"] = "hard-semantic-heldout" if episode.get("heldout") else "hard-semantic-growth"
    episode["public_goal"] = (
        str(episode["public_goal"]) + " 每个岗位必须在相互冲突的候选业务方案中作出可追溯选择，"
        "并通过定向交接把上游选择传递给后续岗位。"
    )


def _semantic_payload(tool: str, original_args: Mapping[str, Any]) -> dict[str, Any]:
    fields = _SEMANTIC_FIELDS.get(tool)
    if fields is None:
        raise ValueError(f"Research v1.2 has no semantic-field policy for {tool}")
    return {field: deepcopy(original_args[field]) for field in fields}


def _decision_policy(tool: str) -> str:
    """Return a public business policy, never an answer or an executable program."""
    policies = {
        "atlas.assess": (
            "Classify as critical when error pressure plus dependency pressure exceeds 62, or drift pressure "
            "exceeds 27. If neither critical trigger applies, use elevated only when total pressure exceeds 66; "
            "otherwise use guarded."
        ),
        "atlas.plan": (
            "For critical risk, preserve before shadowing; for guarded or elevated risk, shadow before preservation. "
            "In both paths, canary precedes reconciliation."
        ),
        "atlas.execute": (
            "Use the active-world release runbook. A cross-version job retains an OLD|CURRENT pair in that order; "
            "a single-world job uses only its current code."
        ),
        "atlas.verify": (
            "Report every base object whose observed counterpart has a -drift suffix, in sorted identifier order."
        ),
        "atlas.authorize": (
            "Hold only when critical risk coincides with more than one verified mismatch. Otherwise issue a "
            "conditional-go and reconcile the stated drift before final cutover."
        ),
        "shield.triage": (
            "An affected asset has exposure + integrity + four times criticality of at least 53. If none qualify, "
            "use the single highest exposure-plus-integrity asset. Use sev1 for maximum score at least 78 or at "
            "least three affected assets; sev2 for maximum score at least 61; otherwise sev3."
        ),
        "shield.correlate": (
            "Contain each affected asset and every direct dependency-edge target whose source is affected; remove "
            "duplicates and sort the targets."
        ),
        "shield.contain": (
            "Use the active incident runbook and recover containment targets by descending recovery rank, then "
            "lexicographic identifier order."
        ),
        "shield.validate": (
            "Residual assets are exactly the post-containment observations whose state is blocked, sorted by id."
        ),
        "shield.close": (
            "Monitor when any residual asset remains; close only after the validated residual list is empty."
        ),
    }
    return policies[tool]


def _decision_options(
    *, selection_ids: list[str], correct_position: int, semantic: Mapping[str, Any], tool: str,
) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    for position, selection_id in enumerate(selection_ids):
        is_correct = position == correct_position
        variant = position if position < correct_position else position - 1
        proposal = deepcopy(dict(semantic)) if is_correct else _wrong_proposal(
            semantic, tool=tool, variant=variant,
        )
        # A binary business decision (for example close/monitor) still needs
        # three materially different proposals. Add a neutral operational
        # follow-up only for those two-value decisions, rather than marking a
        # correct option with words such as "validated" or "current".
        if tool in {"atlas.authorize", "shield.close"}:
            proposal["review_path"] = _decision_review_path(
                tool, semantic=semantic, correct=is_correct, variant=variant,
            )
        options.append({
            "selection_id": selection_id,
            "proposal": proposal,
            "evidence_refs": [f"evidence-{tool.replace('.', '-')}-{position + 1}"],
        })
    return options


def _decision_review_path(
    tool: str, *, semantic: Mapping[str, Any], correct: bool, variant: int,
) -> str:
    if tool == "atlas.authorize":
        decision = str(semantic["decision"])
        if correct:
            return (
                "reconcile observed migration drift before final cutover"
                if decision == "conditional-go"
                else "suspend cutover and open a critical-risk review"
            )
        return (
            "route the package to routine weekly review",
            "archive the package without a release decision",
        )[variant % 2]
    decision = str(semantic["closure_decision"])
    if correct:
        return (
            "retain a remediation owner for residual assets"
            if decision == "monitor"
            else "archive the closure package after clean validation"
        )
    return (
        "defer the incident to the next operations queue",
        "schedule a retrospective before selecting a closure state",
    )[variant % 2]


def _wrong_proposal(semantic: Mapping[str, Any], *, tool: str, variant: int) -> dict[str, Any]:
    proposal = deepcopy(dict(semantic))
    fields = list(proposal)
    if not fields:
        return {"unsupported": tool}
    field = fields[variant % len(fields)]
    proposal[field] = _wrong_value(field, proposal[field], variant)
    if proposal == dict(semantic):
        proposal[fields[0]] = _wrong_value(fields[0], proposal[fields[0]], variant + 1)
    return proposal


def _wrong_value(field: str, value: Any, variant: int) -> Any:
    if isinstance(value, list):
        if not value:
            prefix = "unverified" if variant % 2 == 0 else "stale"
            return [f"{prefix}-item"]
        if "order" in field and len(value) > 1:
            if variant % 2 == 0:
                return list(reversed(value))
            return [*value[1:], value[0]]
        if len(value) > 1:
            if variant % 2 == 0:
                return list(value[:-1])
            return [*value, "unverified-item"]
        item = value[0]
        if isinstance(item, str):
            suffix = "unverified" if variant % 2 == 0 else "stale"
            return [f"{item}-{suffix}"]
        return []
    if isinstance(value, str):
        alternatives = {
            "risk_class": ("guarded", "elevated", "critical"),
            "severity": ("sev1", "sev2", "sev3"),
            "decision": ("hold", "conditional-go"),
            "closure_decision": ("close", "monitor"),
        }
        if field in alternatives:
            candidates = [item for item in alternatives[field] if item != value]
            return candidates[variant % len(candidates)]
        if field == "runbook_code":
            parts = value.split("|")
            if len(parts) > 1:
                return parts[0] if variant % 2 == 0 else "|".join(reversed(parts))
            return f"STALE-{value}" if variant % 2 == 0 else f"UNVERIFIED-{value}"
        return f"unverified-{value}"
    return None


def _rename_marker(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [_rename_marker(item, old, new) for item in value]
    if isinstance(value, Mapping):
        return {
            _rename_marker(key, old, new) if isinstance(key, str) else key: _rename_marker(item, old, new)
            for key, item in value.items()
        }
    return deepcopy(value)


def _ordinal(episode_id: str) -> int:
    digits = "".join(character for character in episode_id if character.isdigit())
    return int(digits[-2:]) if len(digits) >= 2 else 0


__all__ = [
    "INITIALIZATION_PROFILES_V12", "RESEARCH_V12_CASES", "build_research_v12_case",
    "research_v12_simulator_factory",
]
