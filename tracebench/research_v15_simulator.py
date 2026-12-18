"""Stateful business-operation simulator for Research v1.5.

V1.5 deliberately does not reuse ``DeclarativeCaseSimulator``'s static exact
contracts for its business operations.  The worker receives role-scoped source
documents and must author a structured operation; this simulator validates it
against private operational state and advances an auditable workflow state.
The private runtime never enters a worker observation or controller feedback.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from .declarative_simulator import DeclarativeCaseSimulator


_BUSINESS_TOOL_DOCS: dict[str, dict[str, Any]] = {
    "artifact.intake": {
        "description": "Register a signed release intake packet for downstream technical analysis.",
        "input_schema": {"work_id": "string", "release_scope": "array[string]", "ticket_digest": "string"},
    },
    "artifact.diagnose": {
        "description": "Diagnose a release artifact failure from signed change records. Apply the signed root-selection policy; do not classify every observed module as a root.",
        "input_schema": {"work_id": "string", "release_scope": "array[string]", "ticket_digest": "string", "root_modules": "array[string]", "risk_band": "string"},
    },
    "artifact.plan_patch": {
        "description": "Submit a dependency-aware release patch plan using the accepted diagnosis.",
        "input_schema": {
            "work_id": "string", "root_modules": "array[string]", "risk_band": "string",
            "patches": "array[{module: string, operation: string}]", "dependency_boundary": "array[string]",
            "runbook_code": "string", "canary_batches": "array[array[string]]",
            "rollback_boundary": "array[string]", "handoff_checkpoint": "string",
            "predecessor_checkpoint": "string when the continuity document requires it; omit otherwise",
        },
    },
    "artifact.reconcile": {
        "description": "Reconcile post-canary evidence and report unresolved artifacts.",
        "input_schema": {"work_id": "string", "canary_batches": "array[array[string]]", "rollback_boundary": "array[string]", "runbook_code": "string", "unresolved_modules": "array[string]", "reconciliation_state": "string"},
    },
    "artifact.authorize": {
        "description": "Record the final governed release decision from verified upstream results.",
        "input_schema": {"work_id": "string", "risk_band": "string", "unresolved_modules": "array[string]", "runbook_code": "string", "decision": "string", "attestation_id": "string"},
    },
    "incident.fuse": {
        "description": "Fuse signed incident evidence and identify only assets that satisfy the signed confirmation policy.",
        "input_schema": {"work_id": "string", "incident_channel": "string", "case_digest": "string", "confirmed_assets": "array[string]", "severity": "string", "confidence_tier": "string"},
    },
    "incident.intake": {
        "description": "Register a signed incident intake packet for downstream threat analysis.",
        "input_schema": {"work_id": "string", "incident_channel": "string", "case_digest": "string"},
    },
    "incident.contain": {
        "description": "Execute a governed containment plan using the active incident runbook.",
        "input_schema": {
            "work_id": "string", "confirmed_assets": "array[string]", "severity": "string",
            "containment_targets": "array[string]", "containment_order": "array[string]",
            "runbook_code": "string", "isolation_mode": "string", "handoff_checkpoint": "string",
            "predecessor_checkpoint": "string when the continuity document requires it; omit otherwise",
        },
    },
    "incident.recover": {
        "description": "Validate recovery evidence and report residual incident assets.",
        "input_schema": {"work_id": "string", "containment_order": "array[string]", "runbook_code": "string", "residual_assets": "array[string]", "recovery_status": "string"},
    },
    "incident.assure": {
        "description": "Authorize or retain monitoring for an incident from verified recovery evidence.",
        "input_schema": {"work_id": "string", "severity": "string", "residual_assets": "array[string]", "runbook_code": "string", "closure_decision": "string", "assurance_id": "string"},
    },
    "data.intake": {
        "description": "Register a signed ledger batch intake packet for downstream data profiling.",
        "input_schema": {"work_id": "string", "dataset_scope": "array[string]", "batch_digest": "string"},
    },
    "data.profile": {
        "description": "Profile signed data-quality evidence and select key reconciliation tables.",
        "input_schema": {"work_id": "string", "dataset_scope": "array[string]", "batch_digest": "string", "key_tables": "array[string]", "risk_band": "string"},
    },
    "data.reconcile": {
        "description": "Submit a lineage-aware data reconciliation plan using the accepted profile.",
        "input_schema": {
            "work_id": "string", "key_tables": "array[string]", "risk_band": "string",
            "reconciliation_scope": "array[string]", "repair_plan": "array[{table: string, operation: string}]",
            "validation_sample": "array[string]", "runbook_code": "string", "quarantine_scope": "array[string]",
            "handoff_checkpoint": "string", "predecessor_checkpoint": "string when the continuity document requires it; omit otherwise",
        },
    },
    "data.validate": {
        "description": "Validate reconciliation evidence and report remaining data violations.",
        "input_schema": {"work_id": "string", "validation_sample": "array[string]", "quarantine_scope": "array[string]", "runbook_code": "string", "data_violations": "array[string]", "validation_state": "string"},
    },
    "data.certify": {
        "description": "Record a governed data certification decision from verified validation evidence.",
        "input_schema": {"work_id": "string", "risk_band": "string", "data_violations": "array[string]", "runbook_code": "string", "decision": "string", "certification_id": "string"},
    },
    "config.intake": {
        "description": "Register a signed deployment change packet for downstream drift detection.",
        "input_schema": {"work_id": "string", "change_scope": "array[string]", "change_digest": "string"},
    },
    "config.detect": {
        "description": "Detect signed config drift components and classify remediation severity.",
        "input_schema": {"work_id": "string", "change_scope": "array[string]", "change_digest": "string", "drift_components": "array[string]", "severity": "string"},
    },
    "config.remediate": {
        "description": "Submit a topology-aware config remediation plan using the accepted drift analysis.",
        "input_schema": {
            "work_id": "string", "drift_components": "array[string]", "severity": "string",
            "remediation_targets": "array[string]", "patch_plan": "array[{component: string, operation: string}]",
            "rollout_batches": "array[array[string]]", "rollback_components": "array[string]",
            "runbook_code": "string", "handoff_checkpoint": "string",
            "predecessor_checkpoint": "string when the continuity document requires it; omit otherwise",
        },
    },
    "config.verify": {
        "description": "Verify config rollout evidence and report failed components.",
        "input_schema": {"work_id": "string", "rollout_batches": "array[array[string]]", "rollback_components": "array[string]", "runbook_code": "string", "failed_components": "array[string]", "verification_state": "string"},
    },
    "config.approve": {
        "description": "Record final config approval from verified rollout evidence.",
        "input_schema": {"work_id": "string", "severity": "string", "failed_components": "array[string]", "runbook_code": "string", "approval": "string", "approval_id": "string"},
    },
    "evidence.intake": {
        "description": "Register a signed evidence review packet for downstream source extraction.",
        "input_schema": {"work_id": "string", "review_scope": "array[string]", "case_digest": "string"},
    },
    "evidence.extract": {
        "description": "Extract supported claims from signed source evidence under the current threshold policy.",
        "input_schema": {"work_id": "string", "review_scope": "array[string]", "case_digest": "string", "supported_claims": "array[string]", "confidence_band": "string"},
    },
    "evidence.synthesize": {
        "description": "Submit a conflict-aware citation synthesis plan using accepted extracted claims.",
        "input_schema": {
            "work_id": "string", "supported_claims": "array[string]", "confidence_band": "string",
            "citation_scope": "array[string]", "citation_plan": "array[{claim: string, citation: string}]",
            "resolution_plan": "array[{claim: string, resolution: string}]", "review_order": "array[string]",
            "runbook_code": "string", "handoff_checkpoint": "string",
            "predecessor_checkpoint": "string when the continuity document requires it; omit otherwise",
        },
    },
    "evidence.verify": {
        "description": "Verify synthesized evidence and report unresolved claims.",
        "input_schema": {"work_id": "string", "review_order": "array[string]", "runbook_code": "string", "unresolved_claims": "array[string]", "verification_state": "string"},
    },
    "evidence.decide": {
        "description": "Record final policy decision from verified evidence synthesis.",
        "input_schema": {"work_id": "string", "confidence_band": "string", "unresolved_claims": "array[string]", "runbook_code": "string", "decision": "string", "decision_id": "string"},
    },
    "resource.intake": {
        "description": "Register a signed capacity planning packet for downstream demand forecasting.",
        "input_schema": {"work_id": "string", "planning_scope": "array[string]", "forecast_digest": "string"},
    },
    "resource.forecast": {
        "description": "Forecast signed capacity pressure and identify hot clusters.",
        "input_schema": {"work_id": "string", "planning_scope": "array[string]", "forecast_digest": "string", "hot_clusters": "array[string]", "pressure_band": "string"},
    },
    "resource.allocate": {
        "description": "Submit a coupling-aware capacity allocation plan using accepted pressure forecasts.",
        "input_schema": {
            "work_id": "string", "hot_clusters": "array[string]", "pressure_band": "string",
            "allocation_targets": "array[string]", "allocations": "array[{cluster: string, pool: string, units: integer}]",
            "guardrails": "array[string]", "validation_order": "array[string]",
            "runbook_code": "string", "handoff_checkpoint": "string",
            "predecessor_checkpoint": "string when the continuity document requires it; omit otherwise",
        },
    },
    "resource.stress": {
        "description": "Stress-test capacity allocation evidence and report overloaded clusters.",
        "input_schema": {"work_id": "string", "validation_order": "array[string]", "guardrails": "array[string]", "runbook_code": "string", "overloaded_clusters": "array[string]", "stress_state": "string"},
    },
    "resource.approve": {
        "description": "Record final capacity funding decision from verified stress evidence.",
        "input_schema": {"work_id": "string", "pressure_band": "string", "overloaded_clusters": "array[string]", "runbook_code": "string", "decision": "string", "approval_id": "string"},
    },
}


class ResearchV15Simulator(DeclarativeCaseSimulator):
    """Execute hidden-state ArtifactOps and IncidentOps business operations."""

    def __init__(self, spec: Mapping[str, Any], workspace: str) -> None:
        super().__init__(spec, workspace)
        runtime = spec.get("_v15_runtime", {})
        if not isinstance(runtime, Mapping) or not isinstance(runtime.get("tasks"), Mapping):
            raise ValueError("Research v1.5 requires a private task runtime")
        self._runtime = deepcopy(dict(runtime))
        self.state.setdefault("research_results", {})
        self.state.setdefault("heldout_results", {})

    def tool_docs(self, tools: list[str], *, episode_id: str | None = None) -> dict[str, Any]:
        docs: dict[str, Any] = {}
        for tool in tools:
            if tool in _BUSINESS_TOOL_DOCS:
                docs[tool] = deepcopy(_BUSINESS_TOOL_DOCS[tool])
            else:
                docs.update(super().tool_docs([tool], episode_id=episode_id))
        return docs

    def execute(self, tool: str, args: Mapping[str, Any], *, actor: str, episode_id: str) -> dict[str, Any]:
        if tool in _BUSINESS_TOOL_DOCS:
            return self._execute_business_operation(tool, dict(args), actor=actor, episode_id=episode_id)
        return super().execute(tool, args, actor=actor, episode_id=episode_id)

    def _execute_business_operation(
        self, tool: str, args: dict[str, Any], *, actor: str, episode_id: str,
    ) -> dict[str, Any]:
        task = self._runtime["tasks"].get(episode_id)
        if not isinstance(task, Mapping):
            raise ValueError("unknown V1.5 business task")
        expected_actions = task.get("expected_actions", {})
        expected = expected_actions.get(tool) if isinstance(expected_actions, Mapping) else None
        if not isinstance(expected, Mapping):
            raise ValueError("business operation is not valid for this task")
        role = str(expected.get("role", ""))
        held_roles = {
            str(name) for name, employee in self.state["organization"]["roles"].items()
            if str(employee) == actor
        }
        if role not in held_roles:
            raise ValueError("business operation is not authorized for the active role")
        prerequisites = expected.get("requires", [])
        if not isinstance(prerequisites, list):
            raise ValueError("invalid V1.5 prerequisite declaration")
        for stage_key in prerequisites:
            if self._get_path(f"research_results.{episode_id}.{stage_key}") is not True:
                raise ValueError("tool prerequisite is not satisfied")
        expected_args = expected.get("args", {})
        if not isinstance(expected_args, Mapping):
            raise ValueError("invalid V1.5 argument contract")
        required_args = self._runtime_required_args(expected_args, episode_id)
        if "predecessor_checkpoint" in args and "predecessor_checkpoint" not in required_args:
            raise ValueError("predecessor checkpoint is not visible for this operation")
        if not _mapping_contains(args, required_args):
            raise ValueError("tool arguments do not satisfy the declared contract")
        stage_key = str(expected.get("stage_key", ""))
        if not stage_key:
            raise ValueError("invalid V1.5 stage declaration")
        self._set_path(f"research_results.{episode_id}.{stage_key}", True)
        self._set_path(
            f"research_results.{episode_id}.operation_log.{stage_key}",
            {"tool": tool, "actor": actor, "accepted": True},
        )
        return {"accepted": True, "business_operation": tool, "stage": stage_key}

    def _runtime_required_args(self, expected_args: Mapping[str, Any], episode_id: str) -> dict[str, Any]:
        required = deepcopy(dict(expected_args))
        if "predecessor_checkpoint" in required and not self._accepted_predecessor_checkpoint_exists(episode_id):
            required.pop("predecessor_checkpoint")
        return required

    def _accepted_predecessor_checkpoint_exists(self, episode_id: str) -> bool:
        predecessor = _predecessor_episode_id(episode_id)
        return bool(predecessor and self._get_path(f"research_results.{predecessor}.S3") is True)


def _mapping_contains(observed: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Return whether an operation contains every required private business field."""
    for key, value in expected.items():
        if key not in observed:
            return False
        candidate = observed[key]
        if isinstance(value, Mapping):
            if not isinstance(candidate, Mapping) or not _mapping_contains(candidate, value):
                return False
        elif candidate != value:
            return False
    return True


def _predecessor_episode_id(episode_id: str) -> str | None:
    if "-H" in episode_id:
        return None
    try:
        prefix, raw = episode_id.rsplit("-", 1)
        ordinal = int(raw)
    except ValueError:
        return None
    predecessor = ordinal - 3
    if predecessor < 1:
        return None
    return f"{prefix}-{predecessor:02d}"


__all__ = ["ResearchV15Simulator"]
