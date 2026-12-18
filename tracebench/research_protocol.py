"""Validity boundaries for the predefined TRACEBench research protocol.

The legacy benchmark exposed several method-specific controls inside worker
tasks and returned hidden evaluator details to controllers.  Research v1 keeps
those mechanisms in a separate controller phase and exposes only trajectory
evidence that a real organization could observe.
"""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Mapping


RESEARCH_PROTOCOL_VERSION = "tracebench-research-v1"
RESEARCH_PROTOCOL_V11_VERSION = "tracebench-research-v1.1"
RESEARCH_PROTOCOL_V12_VERSION = "tracebench-research-v1.2"
RESEARCH_PROTOCOL_V13_VERSION = "tracebench-research-v1.3"
RESEARCH_PROTOCOL_V14_VERSION = "tracebench-research-v1.4"
RESEARCH_PROTOCOL_V15_VERSION = "tracebench-research-v1.5"
RESEARCH_PROTOCOL_VERSIONS = frozenset({
    RESEARCH_PROTOCOL_VERSION,
    RESEARCH_PROTOCOL_V11_VERSION,
    RESEARCH_PROTOCOL_V12_VERSION,
    RESEARCH_PROTOCOL_V13_VERSION,
    RESEARCH_PROTOCOL_V14_VERSION,
    RESEARCH_PROTOCOL_V15_VERSION,
})


def is_research_v1(spec: Mapping[str, Any]) -> bool:
    protocol = spec.get("experimental_protocol", {})
    return isinstance(protocol, Mapping) and protocol.get("version") in RESEARCH_PROTOCOL_VERSIONS


def protocol_settings(spec: Mapping[str, Any]) -> dict[str, Any]:
    defaults = {
        "version": None,
        "environment_learning": True,
        "worker_rke_tools": True,
        "controller_feedback": "legacy-full-evaluator",
        "communication_enforced": False,
        "equal_worker_call_budget": False,
    }
    configured = spec.get("experimental_protocol", {})
    if isinstance(configured, Mapping):
        defaults.update(deepcopy(dict(configured)))
    return defaults


def public_controller_feedback(
    episode: Mapping[str, Any], evaluation: Mapping[str, Any],
    stage_records: list[dict[str, Any]], *, world_version: str,
) -> dict[str, Any]:
    """Build controller feedback without hidden checks or per-role gold scores."""
    public_stages: list[dict[str, Any]] = []
    total_actions = 0
    successful_actions = 0
    for stage in stage_records:
        actions = list(stage.get("actions", []))
        results = list(stage.get("tool_results", []))
        all_public_actions: list[dict[str, Any]] = []
        for index, action in enumerate(actions):
            result = results[index] if index < len(results) and isinstance(results[index], Mapping) else {}
            parsed_args: dict[str, Any] = {}
            if isinstance(action, Mapping):
                try:
                    candidate = json.loads(str(action.get("args_json", "{}")))
                    if isinstance(candidate, Mapping):
                        parsed_args = deepcopy(dict(candidate))
                except (TypeError, ValueError, json.JSONDecodeError):
                    parsed_args = {}
            ok = bool(result.get("ok"))
            all_public_actions.append({
                "tool": str(action.get("tool", "")) if isinstance(action, Mapping) else "",
                "args": parsed_args,
                "ok": ok,
                "error_category": None if ok else str(result.get("error", "unknown_error")),
            })
        declared_business_tools = stage.get("business_tools", [])
        interactive_tools = stage.get("interactive_tools", [])
        if isinstance(declared_business_tools, list) and declared_business_tools:
            business_tool_names = {str(item) for item in declared_business_tools}
            public_actions = [
                item for item in all_public_actions if str(item.get("tool", "")) in business_tool_names
            ]
        else:
            # Older stages do not populate business_tools. Excluding retrieval
            # still prevents a successful document read from counting as work.
            interactive_names = {str(item) for item in interactive_tools} if isinstance(interactive_tools, list) else set()
            public_actions = [
                item for item in all_public_actions if str(item.get("tool", "")) not in interactive_names
            ]
        total_actions += len(public_actions)
        successful_actions += sum(int(bool(item.get("ok"))) for item in public_actions)
        public_stages.append({
            "stage_id": str(stage.get("stage_id", "")),
            "role": str(stage.get("role", "")),
            "agent_id": str(stage.get("agent_id", "")),
            "actions": public_actions,
            "retrieval_action_count": len(all_public_actions) - len(public_actions),
            "artifact_produced": bool(str(stage.get("artifact", "")).strip()),
            "visible_artifact_ids": list(stage.get("visible_artifact_ids", [])),
            "knowledge_context": deepcopy(stage.get("knowledge_context", {})),
            "stage_execution_valid": not bool(stage.get("error")),
            "observation_status": _stage_observation_status(stage, public_actions),
            "public_summary": deepcopy(stage.get("summary", {})),
        })
    maximum = float(evaluation.get("max_score", 10.0) or 10.0)
    score = float(evaluation.get("score", 0.0))
    return {
        "episode_id": str(episode.get("episode_id", "")),
        "title": str(episode.get("title", "")),
        "public_goal": str(episode.get("public_goal", "")),
        "world_version": world_version,
        "task_success": bool(evaluation.get("success")),
        "task_score_band": _score_band(score / maximum if maximum else 0.0),
        "operation_success_rate": successful_actions / total_actions if total_actions else 0.0,
        "stages": public_stages,
    }


def controller_history(history: list[dict[str, Any]], *, research_v1: bool) -> list[dict[str, Any]]:
    if not research_v1:
        return deepcopy(history)
    return [
        deepcopy(item["controller_feedback"])
        for item in history
        if isinstance(item.get("controller_feedback"), Mapping)
    ]


def visible_artifacts_for_role(
    artifacts: Mapping[str, Any], *, role: str, state: Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce directed role-to-role communication for in-flight artifacts."""
    edges = state.get("communication", {}).get("edges", [])
    allowed_sources = {role}
    for edge in edges if isinstance(edges, list) else []:
        if isinstance(edge, Mapping) and str(edge.get("target_role")) == role:
            allowed_sources.add(str(edge.get("source_role")))
    return {
        str(artifact_id): deepcopy(payload)
        for artifact_id, payload in artifacts.items()
        if isinstance(payload, Mapping) and str(payload.get("role")) in allowed_sources
        and (
            bool(str(payload.get("artifact", "")).strip())
            or isinstance(payload.get("validated_handoff"), Mapping)
        )
    }


def worker_public_state(state: Mapping[str, Any], *, research_v1: bool) -> dict[str, Any]:
    public = deepcopy(dict(state))
    if research_v1:
        # In-flight content and controller-only audit state have dedicated,
        # access-controlled channels in Research v1.
        public.pop("artifacts", None)
        public.pop("role_capsules", None)
        public.pop("rke_audit", None)
        if public.get("document_access_controlled"):
            public.pop("documents", None)
        # The demand-weighted personnel/role reference is controller-only.
        # Workers receive their own fixed identity and the current team, not
        # an internal staffing target.
        public.pop("organization_alignment_reference", None)
        # A controller decision and its rationale are audit/control-plane
        # state, not an operational input for workers. In particular, a
        # no-op ``organization.keep`` must not create a different worker
        # prompt than the static baseline when roles have not changed. Keep a
        # stable null field rather than removing it so legacy static caches
        # remain an exact prompt match after this control-plane isolation.
        organization = public.get("organization")
        if isinstance(organization, Mapping):
            public["organization"] = deepcopy(dict(organization))
            public["organization"]["last_decision"] = None
    return public


def controller_runtime_state(state: Mapping[str, Any], *, research_v1: bool) -> dict[str, Any]:
    """Return the operational state a Research controller may inspect.

    Controllers may see their organization, accepted knowledge, communication
    graph, and fixed role requirements.  They must not receive source
    documents, private state-transition flags, hidden-test results, or an
    audit log that could reconstruct those facts.  This applies at runtime,
    not only to the initial configuration view.
    """
    controller_state = deepcopy(dict(state))
    if not research_v1:
        return controller_state
    for key in (
        "documents", "research_results", "heldout_results", "artifacts",
        "rke_audit", "_v15_runtime", "_retrieval_world_versions",
    ):
        controller_state.pop(key, None)
    return controller_state


def controller_configuration_view(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return the only pre-stream configuration visible to a V1.5 controller.

    Method configuration needs fixed employee/role profiles and stage tool
    names, but never source documents, private task runtime, business
    contracts, Oracle actions, evaluator checks, or frozen values.  The live
    controller later receives only ``public_controller_feedback`` and state.
    """
    if not is_research_v1(spec):
        return deepcopy(dict(spec))
    initialization = spec.get("initialization", {})
    initial_state = spec.get("initial_state", {})
    safe_initialization = {
        key: deepcopy(initialization[key])
        for key in (
            "employees", "leader", "roles", "fixed_role_assignment", "profile_manifest",
            "employee_profile_manifest", "initial_match_audit", "communication",
        )
        if isinstance(initialization, Mapping) and key in initialization
    }
    safe_initial_state = {
        key: deepcopy(initial_state[key])
        for key in ("world_version", "role_requirements")
        if isinstance(initial_state, Mapping) and key in initial_state
    }

    def episode_view(episode: Mapping[str, Any]) -> dict[str, Any]:
        stages = episode.get("stages", [])
        return {
            "episode_id": str(episode.get("episode_id", "")),
            "heldout": bool(episode.get("heldout")),
            "stages": [
                {
                    "stage_id": str(stage.get("stage_id", "")),
                    "role": str(stage.get("role", "")),
                    "tools": list(stage.get("tools", [])),
                }
                for stage in stages if isinstance(stage, Mapping)
            ],
        }

    return {
        "case_id": str(spec.get("case_id", "")),
        "scenario_id": str(spec.get("scenario_id", "")),
        "benchmark_version": str(spec.get("benchmark_version", "")),
        "experimental_protocol": deepcopy(dict(spec.get("experimental_protocol", {}))),
        "initialization": safe_initialization,
        "initial_state": safe_initial_state,
        "episodes": [episode_view(item) for item in spec.get("episodes", []) if isinstance(item, Mapping)],
        "heldout": [episode_view(item) for item in spec.get("heldout", []) if isinstance(item, Mapping)],
    }


def _score_band(normalized: float) -> str:
    if normalized >= 0.8:
        return "pass"
    if normalized >= 0.5:
        return "partial"
    return "fail"


def _stage_observation_status(
    stage: Mapping[str, Any], public_actions: list[dict[str, Any]],
) -> str:
    # A downstream worker may still be called for a fixed-budget fair run even
    # when its required named handoff inputs are absent. Its unsuccessful call
    # remains in the trace, but it is evidence of an upstream break rather than
    # evidence that this role should be penalized or reassigned.
    missing_handoff = stage.get("missing_handoff_input_fields", [])
    direct_success = any(bool(item.get("ok")) for item in public_actions)
    if isinstance(missing_handoff, list) and missing_handoff and not direct_success:
        return "blocked_by_upstream"
    if stage.get("error"):
        return "invalid_execution"
    results = [item for item in stage.get("tool_results", []) if isinstance(item, Mapping)]
    if any(item.get("error_reason") == "tool prerequisite is not satisfied" for item in results):
        return "blocked_by_upstream"
    summary = stage.get("summary", {})
    limitations = summary.get("limitations", []) if isinstance(summary, Mapping) else []
    if any("missing_directed_upstream_artifact" in str(item) for item in limitations):
        return "blocked_by_upstream"
    if not public_actions or not direct_success:
        return "observed_no_action"
    return "observed"


__all__ = [
    "RESEARCH_PROTOCOL_VERSION", "RESEARCH_PROTOCOL_V11_VERSION", "RESEARCH_PROTOCOL_V12_VERSION",
    "RESEARCH_PROTOCOL_V13_VERSION", "RESEARCH_PROTOCOL_V14_VERSION", "RESEARCH_PROTOCOL_V15_VERSION",
    "RESEARCH_PROTOCOL_VERSIONS",
    "controller_history", "is_research_v1",
    "protocol_settings", "public_controller_feedback", "controller_configuration_view", "controller_runtime_state",
    "visible_artifacts_for_role", "worker_public_state",
]
