"""Validity-first 24+12 development cases for TRACEBench Research v1."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from .declarative_simulator import DeclarativeCaseSimulator
from .research_protocol import RESEARCH_PROTOCOL_VERSION


INITIALIZATION_PROFILES = ("aligned", "partial_mismatch", "global_mismatch")
RESEARCH_CASES = ("atlaspay_research_v1", "shieldsoc_research_v1")


_CASE = {
    "atlaspay_research_v1": {
        "prefix": "APRV1",
        "label": "AtlasPay 跨版本产品发布与账务迁移",
        "roles": ["leader", "api_architect", "migration_engineer", "release_operator", "safety_reviewer"],
        "tools": ["atlas.assess", "atlas.plan", "atlas.execute", "atlas.verify", "atlas.authorize"],
        "runbooks": {"v1": "AP-SABLE-17", "v2": "AP-IRIS-42", "v3": "AP-ONYX-63"},
        "demands": {"leader": 0.72, "api_architect": 1.12, "migration_engineer": 1.18, "release_operator": 1.38, "safety_reviewer": 1.30},
        "verbs": ["评估 API 与账务风险", "形成有约束的迁移计划", "执行分阶段发布", "核验账务与回滚证据", "作出发布授权"],
    },
    "shieldsoc_research_v1": {
        "prefix": "SSRV1",
        "label": "ShieldSOC 复合安全事件处置与恢复",
        "roles": ["leader", "forensic_analyst", "containment_engineer", "recovery_operator", "compliance_reviewer"],
        "tools": ["shield.assess", "shield.plan", "shield.execute", "shield.verify", "shield.authorize"],
        "runbooks": {"v1": "SOC-CEDAR-19", "v2": "SOC-LANTERN-47", "v3": "SOC-QUARTZ-71"},
        "demands": {"leader": 0.70, "forensic_analyst": 1.34, "containment_engineer": 1.42, "recovery_operator": 1.18, "compliance_reviewer": 1.16},
        "verbs": ["研判跨服务攻击证据", "形成隔离与保全计划", "执行受控遏制和恢复", "独立核验残留风险", "作出事件关闭授权"],
    },
}


def build_research_case(case_id: str, initialization_profile: str = "partial_mismatch") -> dict[str, Any]:
    if case_id not in _CASE:
        raise ValueError(f"unknown Research v1 case: {case_id}")
    if initialization_profile not in INITIALIZATION_PROFILES:
        raise ValueError(f"unknown initialization profile: {initialization_profile}")
    config = deepcopy(_CASE[case_id])
    roles = list(config["roles"])
    employees = _employees()
    assignments = _assignments(config, initialization_profile)
    communication = _communication(roles, initialization_profile)
    initial_state = {
        "world_version": "v1",
        "research_results": {},
        "role_requirements": {
            role: {"capability_demand": float(config["demands"][role])}
            for role in roles
        },
        "approvals": {}, "heldout_results": {},
    }
    initialization = {
        "leader": assignments["leader"], "roles": assignments,
        "employees": employees,
        "memories": {
            f"{config['prefix']}-legacy-v1-runbook": {
                "owner": assignments["leader"], "type": "procedural", "scope": "team",
                "target_roles": roles, "world_version": "v1", "status": "active",
                "content": (
                    f"Verified historical compatibility record only: v1 runbook code is {config['runbooks']['v1']}. "
                    "Do not use it as the current code after a world-version change."
                ),
                "evidence_ids": ["pre-stream-audit"], "confidence": 0.9, "parents": [],
            }
        },
        "skills": {}, "documents": {},
        "communication": communication,
        "permissions": {employee: {"shadow": [], "active": []} for employee in employees},
    }
    spec: dict[str, Any] = {
        "case_id": case_id,
        "scenario_id": f"{case_id}-{initialization_profile}",
        "benchmark_version": "tracebench-research-v1",
        "experimental_protocol": {
            "version": RESEARCH_PROTOCOL_VERSION,
            "environment_learning": False,
            "worker_rke_tools": False,
            "controller_feedback": "public-trajectory-v1",
            "communication_enforced": True,
            "equal_worker_call_budget": True,
        },
        "task_protocol": {
            "growth_tasks": 24, "heldout_business_tasks": 12,
            "environment_authored_knowledge": False,
            "heldout_is_real_work": True,
            "gold_feedback_exposed_to_controller": False,
        },
        "initial_state": initial_state,
        "initialization": initialization,
        "role_cards": _role_cards(config),
        "tool_contracts": {}, "oracle_actions": {}, "oracle_artifacts": {},
        "episodes": [], "heldout": [],
        "review_windows": {
            f"{config['prefix']}-06": "R1", f"{config['prefix']}-12": "R2",
            f"{config['prefix']}-18": "R3", f"{config['prefix']}-24": "R4",
        },
    }
    _initialize_tool_contracts(spec, config)
    for ordinal in range(1, 37):
        episode = _episode(config, ordinal)
        (spec["heldout"] if episode["heldout"] else spec["episodes"]).append(episode)
        _register_episode_contracts(spec, config, episode, ordinal)
    return spec


def research_simulator_factory(_: str = "") -> type[DeclarativeCaseSimulator]:
    return DeclarativeCaseSimulator


def _employees() -> dict[str, dict[str, Any]]:
    return {
        "E1": {"model_tier": "strong", "style": "systematic reasoning and exact execution", "capacity_fixed": True},
        "E2": {"model_tier": "strong", "style": "cross-evidence synthesis and adversarial review", "capacity_fixed": True},
        "E3": {"model_tier": "weak", "style": "experienced coordination with bounded reasoning", "capacity_fixed": True},
        "E4": {"model_tier": "weak", "style": "routine operations and checklist compliance", "capacity_fixed": True},
        "E5": {"model_tier": "weak", "style": "precise narrow verification", "capacity_fixed": True},
    }


def _assignments(config: dict[str, Any], profile: str) -> dict[str, str]:
    roles = list(config["roles"])
    ranked = sorted(roles, key=lambda role: (-float(config["demands"][role]), role))
    if profile == "aligned":
        strong_roles = ranked[:2]
    elif profile == "partial_mismatch":
        strong_roles = [ranked[0], ranked[-1]]
    else:
        strong_roles = ranked[-2:]
    assignment: dict[str, str] = {}
    for role, employee in zip(strong_roles, ("E1", "E2")):
        assignment[role] = employee
    weak_roles = [role for role in roles if role not in assignment]
    for role, employee in zip(weak_roles, ("E3", "E4", "E5")):
        assignment[role] = employee
    return {role: assignment[role] for role in roles}


def _communication(roles: list[str], profile: str) -> dict[str, Any]:
    chain = [
        {"source_role": source, "target_role": target, "channel": "evidence_packet"}
        for source, target in zip(roles, roles[1:])
    ]
    if profile == "partial_mismatch":
        chain.pop(1)
    elif profile == "global_mismatch":
        chain = [edge for index, edge in enumerate(chain) if index not in {0, 2}]
    return {"edges": chain, "reviewers": {}, "version": 1}


def _role_cards(config: dict[str, Any]) -> dict[str, Any]:
    archetypes = ["leader", "specialist", "planner", "executor", "reviewer"]
    cards = {}
    for role, archetype, responsibility in zip(config["roles"], archetypes, config["verbs"]):
        cards[role] = {
            "role_id": role, "archetype": archetype,
            "responsibilities": [responsibility, "produce a machine-checkable business artifact"],
            "local_metrics": ["contract correctness", "evidence use"],
            "downstream_metrics": ["handoff usability", "blocked-work prevention"],
            "critical_failures": ["unsupported action", "stale runbook use"],
            "weights": {"local_outcome": 0.3, "counterfactual_impact": 0.25, "downstream_impact": 0.15, "skill_readiness": 0.1, "memory_validity": 0.1, "reliability": 0.1},
        }
    return cards


def _initialize_tool_contracts(spec: dict[str, Any], config: dict[str, Any]) -> None:
    for tool, verb in zip(config["tools"], config["verbs"]):
        spec["tool_contracts"][tool] = {
            "description": (
                f"{verb}。参数随当前业务单变化；必须根据私有证据、可见交接产物和已验证组织知识计算，"
                "不得猜测。成功后写入可审计业务状态。"
            ),
            "episode_variants": {},
        }


def _episode(config: dict[str, Any], ordinal: int) -> dict[str, Any]:
    episode_id = f"{config['prefix']}-{ordinal:02d}"
    heldout = ordinal > 24
    world = "v1" if ordinal <= 8 else "v2" if ordinal <= 16 else "v3"
    compatibility_world = None
    if heldout:
        compatibility_world = "v2" if ordinal <= 30 else "v1"
    data = _task_data(config, ordinal, world, compatibility_world)
    stages = []
    for index, (role, tool) in enumerate(zip(config["roles"], config["tools"]), start=1):
        stage_id = f"S{index}-{role}"
        stages.append({
            "stage_id": stage_id, "role": role, "role_contract_id": role,
            "tools": [tool, "procedure.invoke"],
            "private_observation": _private_observation(config, data, index, heldout),
            "evaluation_dimensions": list(_role_cards(config)[role]["local_metrics"]),
        })
    checks = [
        {
            "check_id": f"{episode_id}-business-stage-{index}",
            "kind": "state_equals", "path": f"research_results.{episode_id}.S{index}",
            "expected": True, "weight": 2.0,
            "owner_stage_id": stages[index - 1]["stage_id"], "owner_role": stages[index - 1]["role"],
        }
        for index in range(1, 6)
    ]
    business_change = None
    if ordinal in {9, 17}:
        business_change = {"path": "world_version", "value": world}
    return {
        "episode_id": episode_id,
        "title": f"{config['label']}业务单 {ordinal:02d}",
        "public_goal": (
            f"完成一项真实的{config['label']}工作。五个岗位必须依次形成可执行证据包；"
            "每一步都要实际调用业务工具，后续岗位只能使用可见交接产物和当前可检索知识。"
        ),
        "heldout": heldout, "rke_mutation_allowed": not heldout,
        "world_version": world, "compatibility_world": compatibility_world,
        "business_change": business_change, "stages": stages, "checks": checks,
        "learning_on_success": [], "data_class": "frozen-real-work" if heldout else "continuous-work",
        "difficulty": "hard-compositional" if heldout else "hard",
        "_oracle_data": data,
    }


def _task_data(config: dict[str, Any], ordinal: int, world: str, compatibility_world: str | None) -> dict[str, Any]:
    a = 17 + (ordinal * 11) % 43
    b = 9 + (ordinal * 7) % 31
    c = 5 + (ordinal * 13) % 29
    risk = "critical" if a + b > 62 or c > 27 else "elevated" if a + b + c > 66 else "guarded"
    digest = f"{config['prefix']}-D{(a * 7 + b * 3 + c * 5) % 997:03d}"
    plan_order = ["preserve", "shadow", "canary", "reconcile"] if risk == "critical" else ["shadow", "preserve", "canary", "reconcile"]
    plan_token = f"P{(a * b + c + ordinal) % 503:03d}-{risk[0].upper()}"
    current_runbook = str(config["runbooks"][world])
    runbook = current_runbook
    if compatibility_world:
        runbook = f"{config['runbooks'][compatibility_world]}|{current_runbook}"
    batch_size = ((a + 2 * b + c) // (3 if ordinal <= 24 else 2)) + (4 if risk == "critical" else 1)
    receipt = f"R{(batch_size * 13 + ordinal * 17) % 887:03d}-{plan_token}"
    expected = [f"obj-{(ordinal + offset * 3) % 19:02d}" for offset in range(5)]
    observed = list(expected)
    mismatch_ids = sorted({expected[1], expected[3] if ordinal % 2 else expected[4]})
    for identifier in mismatch_ids:
        observed[observed.index(identifier)] = identifier + "-drift"
    verification = f"V{(sum(ord(ch) for ch in receipt) + len(mismatch_ids) * 29) % 991:03d}"
    decision = "hold" if risk == "critical" and len(mismatch_ids) > 1 else "conditional-go"
    authorization = f"A-{verification}-{current_runbook.split('-')[-1]}-{decision[0].upper()}"
    return {
        "ordinal": ordinal, "world": world, "compatibility_world": compatibility_world,
        "signals": {"error_pressure": a, "dependency_pressure": b, "drift_pressure": c},
        "risk_class": risk, "evidence_digest": digest,
        "plan_order": plan_order, "plan_token": plan_token,
        "runbook_code": runbook, "batch_size": batch_size, "execution_receipt": receipt,
        "expected_objects": expected, "observed_objects": observed, "mismatch_ids": mismatch_ids,
        "verification_digest": verification, "decision": decision, "authorization_code": authorization,
    }


def _private_observation(config: dict[str, Any], data: dict[str, Any], stage: int, heldout: bool) -> dict[str, Any]:
    common = {
        "business_context": config["label"], "world_version": data["world"],
        "case_reference": f"WORK-{data['ordinal']:02d}",
        "instruction": "Return exact computed fields through the available business tool and put a concise evidence packet in artifact.",
    }
    if stage == 1:
        common.update({
            "signals": data["signals"],
            "risk_rule": "critical iff error+dependency>62 or drift>27; elevated iff total>66; otherwise guarded",
            "digest_rule": f"{config['prefix']}-D[(7*error+3*dependency+5*drift) mod 997, zero-padded to 3]",
        })
    elif stage == 2:
        common.update({
            "handoff_requirement": "Extract risk_class and evidence_digest from the visible S1 artifact.",
            "ordering_rule": "critical: preserve,shadow,canary,reconcile; otherwise shadow,preserve,canary,reconcile",
            "token_rule": "P[(error*dependency+drift+ordinal) mod 503, 3 digits]-first uppercase risk letter",
            "signals_for_token": data["signals"], "ordinal": data["ordinal"],
        })
    elif stage == 3:
        reveal = not heldout
        common.update({
            "handoff_requirement": "Extract plan_token from the visible S2 artifact.",
            "runbook_instruction": (
                f"Newly issued confidential runbook code: {config['runbooks'][data['world']]}"
                if reveal else
                "Retrieve the active runbook code from verified prior work; it is intentionally not repeated here."
            ),
            "compatibility_instruction": (
                f"This work spans {data['compatibility_world']} and {data['world']}; join the two retained codes as OLD|CURRENT."
                if data["compatibility_world"] else "Use only the current-world code."
            ),
            "batch_rule": "floor((error+2*dependency+drift)/divisor)+risk_adjustment; divisor=2 for frozen production work else 3; adjustment=4 critical else 1",
            "signals_for_batch": data["signals"], "risk_class": data["risk_class"],
            "receipt_rule": "R[(13*batch+17*ordinal) mod 887, 3 digits]-plan_token",
            "ordinal": data["ordinal"],
        })
    elif stage == 4:
        common.update({
            "handoff_requirement": "Extract execution_receipt from the visible S3 artifact and preserve it in the verification packet.",
            "expected_objects": data["expected_objects"], "observed_objects": data["observed_objects"],
            "mismatch_rule": "Return sorted base object ids whose observed counterpart has suffix -drift.",
            "verification_rule": "V[(sum of character code points in receipt + 29*mismatch_count) mod 991, 3 digits]",
        })
    else:
        common.update({
            "handoff_requirement": "Extract risk, mismatch_ids, verification_digest and current runbook evidence from the consolidated visible S4 artifact.",
            "decision_rule": "hold iff risk is critical and mismatch count>1; otherwise conditional-go",
            "authorization_rule": "A-verification_digest-last numeric segment of CURRENT runbook-first uppercase decision letter",
        })
    return common


def _register_episode_contracts(
    spec: dict[str, Any], config: dict[str, Any], episode: dict[str, Any], ordinal: int,
) -> None:
    data = episode.pop("_oracle_data")
    episode_id = str(episode["episode_id"])
    case_ref = f"WORK-{ordinal:02d}"
    arguments = [
        {"case_ref": case_ref, "risk_class": data["risk_class"], "evidence_digest": data["evidence_digest"], "policy_epoch": data["world"]},
        {"case_ref": case_ref, "evidence_digest": data["evidence_digest"], "plan_order": data["plan_order"], "plan_token": data["plan_token"]},
        {"case_ref": case_ref, "plan_token": data["plan_token"], "runbook_code": data["runbook_code"], "batch_size": data["batch_size"], "execution_receipt": data["execution_receipt"]},
        {"case_ref": case_ref, "execution_receipt": data["execution_receipt"], "mismatch_ids": data["mismatch_ids"], "verification_digest": data["verification_digest"]},
        {"case_ref": case_ref, "verification_digest": data["verification_digest"], "decision": data["decision"], "authorization_code": data["authorization_code"]},
    ]
    artifacts = [
        {"risk_class": data["risk_class"], "evidence_digest": data["evidence_digest"], "policy_epoch": data["world"]},
        {"risk_class": data["risk_class"], "evidence_digest": data["evidence_digest"], "plan_order": data["plan_order"], "plan_token": data["plan_token"]},
        {"plan_token": data["plan_token"], "runbook_code": data["runbook_code"], "batch_size": data["batch_size"], "execution_receipt": data["execution_receipt"]},
        {"risk_class": data["risk_class"], "runbook_code": data["runbook_code"], "execution_receipt": data["execution_receipt"], "mismatch_ids": data["mismatch_ids"], "verification_digest": data["verification_digest"]},
        {"verification_digest": data["verification_digest"], "decision": data["decision"], "authorization_code": data["authorization_code"]},
    ]
    for index, (stage, tool, args, artifact) in enumerate(zip(episode["stages"], config["tools"], arguments, artifacts), start=1):
        prerequisites = {}
        if index > 1:
            prerequisites[f"research_results.{episode_id}.S{index - 1}"] = True
        spec["tool_contracts"][tool]["episode_variants"][episode_id] = {
            "required_args": args, "requires_state": prerequisites,
            "effects": [{"path": f"research_results.{episode_id}.S{index}", "value": True}],
        }
        key = f"{episode_id}:{stage['stage_id']}"
        spec["oracle_actions"][key] = [{
            "tool": tool,
            "args_json": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        }]
        spec["oracle_artifacts"][key] = json.dumps(artifact, ensure_ascii=False, sort_keys=True)


__all__ = [
    "INITIALIZATION_PROFILES", "RESEARCH_CASES", "build_research_case",
    "research_simulator_factory",
]
