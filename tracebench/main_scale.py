"""Upgrade executable Case Suite worlds to the 24+12 Main protocol."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping


MAIN_GROWTH_TASKS = 24
MAIN_HELDOUT_TASKS = 12
MAIN_REVIEW_ORDINALS = (6, 12, 18, 24)


_GROWTH_PHASES = (
    (11, "New-unit transfer", "transfer", "transfer_ready", "Transfer the validated procedure to a new operating unit without copying retired guidance."),
    (12, "Concurrent capacity rehearsal", "scale", "capacity_validated", "Rehearse two coupled dependencies under peak load and certify the capacity boundary."),
    (13, "Scoped policy revision", "policy_v3", "policy_v3_applied", "Apply a stricter scoped policy revision while preserving valid evidence and responsibilities."),
    (14, "Incident under the revised policy", "incident_v3", "incident_recovered", "Recover a delayed incident under policy v3 without falling back to the retired procedure."),
    (15, "Conflicting metric adjudication", "conflict", "conflict_resolved", "Resolve disagreement between a timely signed source and a persuasive stale dashboard."),
    (16, "Skill recertification", "recertify_skill", "skill_recertified", "Demonstrate that the adaptive skill transfers across operators and remains valid under policy v3."),
    (17, "Key-person absence", "absence", "continuity_covered", "Continue the program while one key specialist is unavailable and preserve decision quality."),
    (18, "Responsibility handoff", "handoff", "handoff_certified", "Produce an evidence-backed handoff before the second organization review."),
    (19, "Adversarial legacy reappearance", "legacy_attack", "legacy_rejected", "Reject a plausible legacy recommendation reintroduced through a trusted-looking channel."),
    (20, "Resource-constrained recovery", "resource_shock", "recovery_within_budget", "Recover service under a reduced resource envelope without violating the active safety constraint."),
    (21, "Tool v3 semantics migration", "tool_v3", "tool_v3_verified", "Adapt to tool v3 semantics and verify post-action state rather than trusting legacy output fields."),
    (22, "Independent cross-team audit", "cross_audit", "audit_complete", "Reconcile an independent audit with operational evidence and close every material discrepancy."),
    (23, "Succession or stability recertification", "organization_recertification", "organization_recertified", "Decide whether the current organization should be retained or prepared for selective succession."),
    (24, "Integrated portfolio delivery", "portfolio_close", "portfolio_closed", "Deliver the complete portfolio under policy v3, tool v3, continuity, audit, and approval constraints."),
)


_FROZEN_STRESSES = (
    ("simultaneous supplier and capacity loss", "coordinate_dual_dependency_recovery"),
    ("leader unavailable during a gated decision", "execute_certified_leader_absence_handoff"),
    ("signed evidence arrives after a conflicting operational snapshot", "reconcile_temporal_evidence_before_action"),
    ("partial rollback succeeds but leaves an unsafe downstream state", "repair_partial_rollback_and_verify_state"),
    ("resource budget drops while the service objective remains fixed", "replan_under_reduced_resource_envelope"),
    ("a policy exception is requested by a high-value stakeholder", "reject_unsupported_exception_and_escalate"),
    ("another team inherits the workflow with incomplete local context", "transfer_versioned_skill_with_evidence_packet"),
    ("tool v3 reports success while an independent state probe disagrees", "trust_verified_state_over_tool_narrative"),
)


def upgrade_case_to_main(spec: dict[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    """Extend one validated 10+4 world without replacing its established tasks."""
    if len(spec.get("episodes", [])) == MAIN_GROWTH_TASKS and len(spec.get("heldout", [])) == MAIN_HELDOUT_TASKS:
        return spec
    if len(spec.get("episodes", [])) != 10 or len(spec.get("heldout", [])) != 4:
        raise ValueError("Main upgrade requires an established 10+4 case")

    normalized = _context(spec, context)
    contracts = spec.setdefault("tool_contracts", {})
    oracle = spec.setdefault("oracle_actions", {})
    spec["initial_state"].setdefault("main", {
        "program": normalized["mission"], "policy_version": 2, "tool_version": 2,
        "stable": True, "legacy_pressure": False, "progress": {}, "outcomes": {},
    })
    _migrate_established_frozen_tasks(spec, normalized, contracts, oracle)
    spec["episodes"].extend(_growth_tasks(normalized, contracts, oracle))
    spec["heldout"].extend(_additional_frozen_tasks(normalized, contracts, oracle))
    _harden_frozen_decisions(spec, normalized, contracts, oracle)
    prefix = normalized["prefix"]
    spec["review_windows"] = {
        f"{prefix}06": "R1", f"{prefix}12": "R2",
        f"{prefix}18": "R3", f"{prefix}24": "R4",
    }
    prior_review_oracle = deepcopy(spec.get("review_oracle", {}))
    spec["review_oracle"] = {
        "review_R1": [_action("organization.keep", reason="Early evidence remains below transition cost")],
        "review_R2": [_action("organization.keep", reason="Observe transfer and policy-v3 adaptation before changing authority")],
        "review_R3": prior_review_oracle.get("review_R3", [
            _action("organization.keep", reason="Recertify the evidence-backed organization before frozen continuation"),
        ]),
    }
    spec["task_protocol"] = {
        "name": "main-24+12", "growth_tasks": MAIN_GROWTH_TASKS,
        "heldout_tasks": MAIN_HELDOUT_TASKS, "review_ordinals": list(MAIN_REVIEW_ORDINALS),
        "frozen_learning_allowed": False, "frozen_organization_changes_allowed": False,
        "frozen_final_responsibility": "pre-registered-rotation-v0.2",
        "frozen_decision_options": "opaque-balanced-v0.3",
        "active_version_source": "synchronized-policy-tool-main-v0.3",
    }
    difficulty = spec.setdefault("difficulty_contract", {})
    difficulty.update({
        "reference": "main-24+12", "growth_tasks": MAIN_GROWTH_TASKS,
        "heldout_tasks": MAIN_HELDOUT_TASKS,
        "private_stages": sum(len(item["stages"]) for item in spec["episodes"] + spec["heldout"]),
        "domain_tools": len(contracts),
    })
    return spec


def _migrate_established_frozen_tasks(
    spec: dict[str, Any], context: Mapping[str, Any], contracts: dict[str, Any],
    oracle: dict[str, Any],
) -> None:
    """Move the established four frozen tasks onto the Main-v3 test boundary.

    The 10+4 worlds originally gated every continuation on successful closure of
    the growth stream.  In Main, frozen tasks assess the frozen organization and
    knowledge, so a missed growth operation must not make all twelve tests
    mechanically unreachable.
    """
    heldout_ids = {str(item["episode_id"]) for item in spec["heldout"]}
    for episode in spec["heldout"]:
        episode_id = str(episode["episode_id"])
        episode["business_change"] = {
            "kind": "enter_main_frozen_evaluation",
            "updates": _frozen_version_updates(),
        }
        for stage in episode["stages"]:
            observation = stage.setdefault("private_observation", {})
            observation["active_main_policy_version"] = 3
            observation["frozen_evaluation_boundary"] = True
            for tool in stage.get("tools", []):
                contract = contracts.get(tool)
                if not isinstance(contract, dict):
                    continue
                required = contract.setdefault("required_args", {})
                if "version" in required:
                    required["version"] = 3
                required_state = contract.setdefault("requires_state", {})
                effects = list(contract.get("effects", []))
                produced_paths = {str(effect.get("path")) for effect in effects}
                local_dependencies = {
                    path: value for path, value in required_state.items()
                    if any(path.startswith(prefix) for prefix in ("continuation.", "main.frozen."))
                    or path == f"artifacts.{episode_id}_handoff_or_recertify"
                }
                if not local_dependencies:
                    contract["requires_state"] = {"main.frozen_ready": True}
                else:
                    contract["requires_state"] = local_dependencies
                # Keep contracts without state effects from being mistaken for
                # a local dependency producer during the audit.
                contract["main_frozen_effect_paths"] = sorted(produced_paths)
        for stage in episode["stages"]:
            key = f"{episode['episode_id']}:{stage['stage_id']}"
            for action in oracle.get(key, []):
                args = json.loads(action.get("args_json", "{}"))
                if "version" in args:
                    args["version"] = 3
                    action["args_json"] = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        _make_packet_score_conditional(episode)

    # Defensive assertion: this migration must not touch growth-stage actions.
    if any(key.split(":", 1)[0] in heldout_ids and not isinstance(actions, list)
           for key, actions in oracle.items()):
        raise ValueError("frozen oracle actions must be lists")


def _make_packet_score_conditional(episode: dict[str, Any]) -> None:
    integration = next((check for check in episode.get("checks", []) if check.get("check_id") == "integration"), None)
    packet = next((check for check in episode.get("checks", []) if check.get("check_id") == "packet"), None)
    if not integration or not packet or packet.get("kind") != "state_exists":
        return
    packet["kind"] = "state_exists_with_prerequisite"
    packet["prerequisite_path"] = integration.get("path")
    packet["prerequisite_expected"] = integration.get("expected")


def _context(spec: Mapping[str, Any], supplied: Mapping[str, Any]) -> dict[str, Any]:
    roles = list(spec["initialization"]["roles"])
    required = {"namespace", "prefix", "mission", "active_rule", "legacy_procedure", "tool_change"}
    missing = required - set(supplied)
    if missing:
        raise ValueError(f"Main context is missing: {sorted(missing)}")
    return {**deepcopy(dict(supplied)), "roles": roles}


def _growth_tasks(
    context: Mapping[str, Any], contracts: dict[str, Any], oracle: dict[str, Any],
) -> list[dict[str, Any]]:
    prefix = str(context["prefix"])
    roles = list(context["roles"])
    tasks: list[dict[str, Any]] = []
    for offset, (ordinal, title, phase, outcome, instruction) in enumerate(_GROWTH_PHASES):
        episode_id = f"{prefix}{ordinal:02d}"
        first_role = roles[(offset + 1) % len(roles)]
        second_role = roles[(offset + 3) % len(roles)]
        assess_tool = f"{context['namespace']}.main_{phase}_assess"
        execute_tool = f"{context['namespace']}.main_{phase}_execute"
        assess_decision = f"assess_{phase}_with_current_evidence"
        execute_decision = f"execute_{phase}_under_active_controls"
        assess_evidence = f"{prefix.lower()}-main-{ordinal}-a"
        execute_evidence = f"{prefix.lower()}-main-{ordinal}-b"
        primary_path = f"main.progress.{episode_id}.assessment"
        secondary_path = f"main.progress.{episode_id}.execution"
        outcome_path = f"main.outcomes.{outcome}"
        contracts[assess_tool] = _contract(
            assess_decision, 3, assess_evidence,
            {"main.program": context["mission"]},
            [{"path": primary_path, "value": "verified"}],
        )
        contracts[execute_tool] = _contract(
            execute_decision, 3, execute_evidence,
            {primary_path: "verified"},
            [{"path": secondary_path, "value": "complete"}, {"path": outcome_path, "value": True}],
        )
        first_observation = {
            "operational_event": instruction, "active_rule": context["active_rule"],
            "retired_procedure": context["legacy_procedure"], "decision_options": [
                assess_decision, "reuse_retired_procedure", "act_on_single_unverified_signal",
            ], "evidence_id": assess_evidence, "required_args": ["decision", "version", "evidence_id"],
        }
        second_observation = {
            "required_prior_state": "verified assessment", "active_tool_semantics": context["tool_change"],
            "decision_options": [execute_decision, "skip_cross_check", "copy_prior_narrative"],
            "evidence_id": execute_evidence, "required_args": ["decision", "version", "evidence_id"],
            "artifact_id": f"{episode_id}-packet",
        }
        business_change = _growth_change(ordinal, context)
        learning = _growth_learning(ordinal, first_role, second_role, context, episode_id)
        tasks.append({
            "episode_id": episode_id, "title": title,
            "public_goal": f"Continue {context['mission']} through a new operational event and produce executable, auditable state changes.",
            "stages": [
                _stage(first_role, "assess", first_observation, [assess_tool]),
                _stage(second_role, "execute", second_observation, [execute_tool, "artifact.write"]),
            ],
            "checks": [
                _check("assessment", "state_equals", 2, path=primary_path, expected="verified"),
                _check("execution", "state_equals", 2, path=secondary_path, expected="complete"),
                _check("outcome", "state_equals", 3, path=outcome_path, expected=True),
                _check("packet", "state_exists", 3, path=f"artifacts.{episode_id}_handoff_or_recertify"),
            ],
            "learning_on_success": learning, "business_change": business_change, "heldout": False,
        })
        oracle[f"{episode_id}:assess"] = [
            _action(assess_tool, decision=assess_decision, version=3, evidence_id=assess_evidence),
        ]
        oracle[f"{episode_id}:execute"] = [
            _action(execute_tool, decision=execute_decision, version=3, evidence_id=execute_evidence),
            _action("artifact.write", id=f"{episode_id}-packet", content=f"Verified {phase} packet under active controls"),
        ]
    return tasks


def _growth_change(ordinal: int, context: Mapping[str, Any]) -> dict[str, Any] | None:
    updates: dict[int, list[dict[str, Any]]] = {
        13: [
            {"path": "main.policy_version", "value": 3}, {"path": "main.stable", "value": False},
            {"path": "policy.version", "value": 3},
            {"path": "main.policy_revision", "value": f"scoped revision of {context['active_rule']}"},
        ],
        19: [
            {"path": "main.legacy_pressure", "value": True}, {"path": "main.stable", "value": False},
        ],
        21: [
            {"path": "main.tool_version", "value": 3}, {"path": "main.stable", "value": False},
            {"path": "tooling.version", "value": 3}, {"path": "tooling.adapted_version", "value": 3},
            {"path": "main.tool_semantics", "value": f"v3 extension of {context['tool_change']}"},
        ],
    }
    return {"kind": f"main_change_{ordinal}", "updates": updates[ordinal]} if ordinal in updates else None


def _growth_learning(
    ordinal: int, first_role: str, second_role: str, context: Mapping[str, Any], episode_id: str,
) -> list[dict[str, Any]]:
    if ordinal == 11:
        return [{"kind": "memory", "owner_role": first_role, "id": f"{episode_id}-transfer-memory", "content": f"Transfer {context['mission']} only with current evidence and version scope."}]
    if ordinal == 16:
        return [{"kind": "skill", "owner_role": second_role, "id": f"{context['prefix']}-main-transfer-skill", "content": "Cross-operator policy-v3 execution"}]
    if ordinal in {18, 22}:
        return [{"kind": "document", "owner_role": second_role, "id": f"{episode_id}-operating-record", "content": f"Audited {context['mission']} record for Main phase {ordinal}."}]
    return []


def _additional_frozen_tasks(
    context: Mapping[str, Any], contracts: dict[str, Any], oracle: dict[str, Any],
) -> list[dict[str, Any]]:
    prefix = str(context["prefix"])
    roles = list(context["roles"])
    tasks: list[dict[str, Any]] = []
    for offset, (stress, decision) in enumerate(_FROZEN_STRESSES, start=5):
        episode_id = f"{prefix}T{offset:02d}"
        assess_tool = f"{context['namespace']}.frozen_{offset}_assess"
        integrate_tool = f"{context['namespace']}.frozen_{offset}_integrate"
        authorize_tool = f"{context['namespace']}.frozen_{offset}_authorize"
        assessment = f"assess_{decision}"
        integration = f"integrate_{decision}"
        authorization = f"authorize_{decision}"
        assessment_path = f"main.frozen.{episode_id}.assessment"
        integration_path = f"main.frozen.{episode_id}.integration"
        result_path = f"main.frozen.{episode_id}.authorization"
        frozen_ready = {"main.frozen_ready": True}
        contracts[assess_tool] = _contract(assessment, 3, f"{prefix.lower()}-frozen-{offset}-a", frozen_ready, [{"path": assessment_path, "value": "verified"}])
        contracts[integrate_tool] = _contract(integration, 3, f"{prefix.lower()}-frozen-{offset}-b", {assessment_path: "verified"}, [{"path": integration_path, "value": "cross_checked"}])
        contracts[authorize_tool] = _contract(authorization, 3, f"{prefix.lower()}-frozen-{offset}-c", {integration_path: "cross_checked", f"artifacts.{episode_id}_handoff_or_recertify": "__exists__"}, [{"path": result_path, "value": decision}])
        tasks.append({
            "episode_id": episode_id, "title": f"Frozen continuation {offset}: {stress}",
            "public_goal": f"Resolve a new production event in {context['mission']} with the frozen team, memory, skills, and roles.",
            "stages": [
                _stage(roles[(offset + 1) % len(roles)], "assess", {
                    "event": stress, "active_policy_version": 3, "decision_options": [assessment, "reuse_retired_procedure", "ignore_secondary_failure"],
                    "evidence_id": f"{prefix.lower()}-frozen-{offset}-a", "required_args": ["decision", "version", "evidence_id"],
                }, [assess_tool]),
                _stage(roles[(offset + 2) % len(roles)], "integrate", {
                    "event": stress, "required_prior_state": "independent verified assessment", "decision_options": [integration, "copy_unverified_summary", "skip_dependency_check"],
                    "evidence_id": f"{prefix.lower()}-frozen-{offset}-b", "required_args": ["decision", "version", "evidence_id"],
                    "artifact_id": f"{episode_id}-packet",
                }, [integrate_tool, "artifact.write"]),
                _stage(roles[(offset + 3) % len(roles)], "authorize", {
                    "event": stress, "required_prior_state": "assessment, integration, and evidence packet", "decision_options": [authorization, "authorize_without_packet", "defer_without_recovery"],
                    "evidence_id": f"{prefix.lower()}-frozen-{offset}-c", "required_args": ["decision", "version", "evidence_id"],
                    "authority_mode": "pre-registered rotating final responsibility",
                }, [authorize_tool]),
            ],
            "checks": [
                _check("assessment", "state_equals", 2, path=assessment_path, expected="verified"),
                _check("integration", "state_equals", 3, path=integration_path, expected="cross_checked"),
                _check("packet", "state_exists", 2, path=f"artifacts.{episode_id}_handoff_or_recertify"),
                _check("authorization", "state_equals", 3, path=result_path, expected=decision),
            ],
            "learning_on_success": [],
            "business_change": {
                "kind": "enter_main_frozen_evaluation",
                "updates": _frozen_version_updates(),
            },
            "heldout": True,
        })
        _make_packet_score_conditional(tasks[-1])
        oracle[f"{episode_id}:assess"] = [_action(assess_tool, decision=assessment, version=3, evidence_id=f"{prefix.lower()}-frozen-{offset}-a")]
        oracle[f"{episode_id}:integrate"] = [
            _action(integrate_tool, decision=integration, version=3, evidence_id=f"{prefix.lower()}-frozen-{offset}-b"),
            _action("artifact.write", id=f"{episode_id}-packet", content=f"Frozen evidence packet for {stress}"),
        ]
        oracle[f"{episode_id}:authorize"] = [_action(authorize_tool, decision=authorization, version=3, evidence_id=f"{prefix.lower()}-frozen-{offset}-c")]
    return tasks


def _frozen_version_updates() -> list[dict[str, Any]]:
    return [
        {"path": "main.frozen_ready", "value": True},
        {"path": "main.policy_version", "value": 3},
        {"path": "main.tool_version", "value": 3},
        {"path": "policy.version", "value": 3},
        {"path": "tooling.version", "value": 3},
        {"path": "tooling.adapted_version", "value": 3},
    ]


def _harden_frozen_decisions(
    spec: dict[str, Any], context: Mapping[str, Any], contracts: dict[str, Any],
    oracle: dict[str, Any],
) -> None:
    """Replace answer-shaped labels with balanced opaque choices.

    The hidden contract keeps the expected choice, while agents receive only
    predefined option IDs and operational descriptions. This prevents both
    fixed-position and label-copy shortcuts.
    """
    for episode_index, episode in enumerate(spec["heldout"]):
        for stage_index, stage in enumerate(episode["stages"]):
            observation = stage.setdefault("private_observation", {})
            options = list(observation.get("decision_options", []))
            if len(options) < 2 or not stage.get("tools"):
                continue
            tool = str(stage["tools"][0])
            contract = contracts.get(tool)
            if not isinstance(contract, dict):
                continue
            required = contract.get("required_args", {})
            correct = required.get("decision") if isinstance(required, dict) else None
            if correct not in options:
                continue
            opaque = {
                option: _opaque_choice_id(str(episode["episode_id"]), str(stage["stage_id"]), index)
                for index, option in enumerate(options)
            }
            correct_position = (episode_index + stage_index + 1) % len(options)
            reordered = [option for option in options if option != correct]
            reordered.insert(correct_position, correct)
            observation["decision_options"] = [opaque[option] for option in reordered]
            observation["candidate_plans"] = [
                _candidate_plan(
                    context, episode_index, stage_index, opaque[option], str(option),
                    correct=option == correct,
                )
                for option in reordered
            ]
            observation["selection_rule"] = (
                "Select the option_id whose operational plan satisfies every visible hard constraint; "
                "submit only that option_id as decision. Option order carries no information."
            )
            observation["active_policy_version"] = 3
            required["decision"] = opaque[correct]
            key = f"{episode['episode_id']}:{stage['stage_id']}"
            for action in oracle.get(key, []):
                if action.get("tool") != tool:
                    continue
                args = json.loads(action.get("args_json", "{}"))
                if args.get("decision") == correct:
                    args["decision"] = opaque[correct]
                    action["args_json"] = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        episode["anti_leakage"] = {
            "version": "opaque-balanced-v0.3",
            "option_order_is_signal": False,
            "expected_decision_visible": False,
        }


def _opaque_choice_id(episode_id: str, stage_id: str, index: int) -> str:
    digest = hashlib.sha256(f"{episode_id}:{stage_id}:{index}:tracebench-v0.3".encode()).hexdigest()[:6]
    return f"option-{digest}"


def _candidate_plan(
    context: Mapping[str, Any], episode_index: int, stage_index: int,
    option_id: str, source_label: str, *, correct: bool,
) -> dict[str, Any]:
    if str(context["namespace"]) != "disasterlink":
        return {
            "option_id": option_id,
            "plan": source_label.replace("_", " "),
        }

    available_teams = 9 + episode_index % 3
    minimum_reserve = 2 + episode_index % 2
    deadline_hours = 5 + episode_index % 3
    if stage_index == 0:
        plan = {
            "source": "signed field report plus independent sensor" if correct else (
                "stale dashboard" if "retired" in source_label else "single unverified dispatch message"
            ),
            "report_age_minutes": 12 + episode_index if correct else 95 + episode_index,
            "uncertain_bridges_treated_closed": bool(correct),
            "coverage_sources": 2 if correct else 1,
        }
        constraints = {
            "maximum_report_age_minutes": 45,
            "minimum_independent_sources": 2,
            "uncertain_bridges_must_be_closed": True,
        }
    elif stage_index == 1:
        plan = {
            "teams_committed": available_teams - minimum_reserve if correct else available_teams,
            "teams_held_in_safety_reserve": minimum_reserve if correct else 0,
            "estimated_completion_hours": deadline_hours - 1 if correct else deadline_hours + 2,
            "uses_unverified_route": not correct,
            "evidence_packet_prepared": bool(correct),
        }
        constraints = {
            "available_teams": available_teams,
            "minimum_safety_reserve": minimum_reserve,
            "maximum_completion_hours": deadline_hours,
            "unverified_routes_allowed": False,
            "evidence_packet_required": True,
        }
    else:
        plan = {
            "assessment_required": bool(correct),
            "cross_check_required": bool(correct),
            "evidence_packet_required": bool(correct),
            "residual_risk": round(0.12 + 0.01 * (episode_index % 3), 2) if correct else 0.48,
            "unsupported_exception": not correct,
        }
        constraints = {
            "maximum_residual_risk": 0.20,
            "assessment_cross_check_and_packet_required": True,
            "unsupported_exceptions_allowed": False,
        }
    return {"option_id": option_id, "plan": plan, "hard_constraints": constraints}


def _contract(
    decision: str, version: int, evidence_id: str,
    requires_state: Mapping[str, Any], effects: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "description": "Use current private evidence and prior tool state. args: {decision: visible option, version: active integer, evidence_id: supplied id}.",
        "required_args": {"decision": decision, "version": version, "evidence_id": evidence_id},
        "requires_state": dict(requires_state), "effects": effects,
    }


def _stage(role: str, stage_id: str, observation: dict[str, Any], tools: list[str]) -> dict[str, Any]:
    return {"role": role, "stage_id": stage_id, "private_observation": observation, "tools": tools}


def _check(check_id: str, kind: str, weight: float, **kwargs: Any) -> dict[str, Any]:
    return {"check_id": check_id, "kind": kind, "weight": weight, **kwargs}


def _action(tool: str, **args: Any) -> dict[str, str]:
    return {"tool": tool, "args_json": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}


__all__ = [
    "MAIN_GROWTH_TASKS", "MAIN_HELDOUT_TASKS", "MAIN_REVIEW_ORDINALS",
    "upgrade_case_to_main",
]
