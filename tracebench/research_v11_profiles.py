"""Versioned pre-stream employee and role profile registry for Research v1.1.

The registry is available to the organization controller, which is analogous to
an employer maintaining an internal personnel file. It is intentionally not
embedded in a worker's task observation: a worker must not receive numeric
profiles for itself or colleagues. The registry contains no case answer,
evaluator check, frozen-world fact, or post-stream outcome.
"""

from __future__ import annotations

from typing import Mapping


PROFILE_MANIFEST_VERSION = "research-v11-prestream-profile-v1"
# V1.3 v3 keeps the capacity-first matching rule and corrects the ShieldSOC
# root incident-triage profile: it is a high-propagation evidence-calculation
# task rather than a low-demand coordination role. Employee profiles remain
# fixed throughout this calibration.
V13_PROFILE_MANIFEST_VERSION = "research-v13-task-aligned-profile-v3"
V15_PROFILE_MANIFEST_VERSION = "research-v15-stateful-kernel-profile-v1"


_EMPLOYEE_CAPABILITY_PROFILES: dict[str, dict[str, float]] = {
    "E1": {"reasoning": 0.98, "evidence_synthesis": 0.76, "coordination": 0.70, "operational_execution": 0.90, "precision_review": 0.74},
    "E2": {"reasoning": 0.88, "evidence_synthesis": 0.98, "coordination": 0.88, "operational_execution": 0.72, "precision_review": 0.94},
    "E3": {"reasoning": 0.56, "evidence_synthesis": 0.62, "coordination": 0.80, "operational_execution": 0.67, "precision_review": 0.64},
    "E4": {"reasoning": 0.50, "evidence_synthesis": 0.56, "coordination": 0.58, "operational_execution": 0.90, "precision_review": 0.68},
    "E5": {"reasoning": 0.54, "evidence_synthesis": 0.62, "coordination": 0.60, "operational_execution": 0.68, "precision_review": 0.95},
}


_ROLE_PROFILE_REQUIREMENTS: dict[str, dict[str, float]] = {
    # AtlasPay release leadership is primarily an evidence-conflict and
    # authorization role. ShieldSOC keeps a separate, coordination-heavy
    # leader profile below; this prevents every Case from assuming the same
    # model tier for its initial leader.
    "atlaspay.leader": {"reasoning": 0.10, "evidence_synthesis": 0.80, "coordination": 0.10},
    "atlaspay.api_architect": {"reasoning": 0.50, "evidence_synthesis": 0.30, "precision_review": 0.20},
    "atlaspay.migration_engineer": {"reasoning": 0.30, "operational_execution": 0.45, "precision_review": 0.25},
    "atlaspay.release_operator": {"coordination": 0.15, "operational_execution": 0.65, "precision_review": 0.20},
    "atlaspay.safety_reviewer": {"evidence_synthesis": 0.25, "precision_review": 0.75},
    "shieldsoc.leader": {"reasoning": 0.25, "evidence_synthesis": 0.35, "coordination": 0.40},
    "shieldsoc.forensic_analyst": {"reasoning": 0.35, "evidence_synthesis": 0.45, "precision_review": 0.20},
    "shieldsoc.containment_engineer": {"reasoning": 0.25, "operational_execution": 0.55, "precision_review": 0.20},
    "shieldsoc.recovery_operator": {"coordination": 0.15, "operational_execution": 0.60, "precision_review": 0.25},
    "shieldsoc.compliance_reviewer": {"evidence_synthesis": 0.30, "precision_review": 0.70},
    # V1.3 workers synthesize direct business actions from evidence rather
    # than selecting a proposal menu. These profiles are intentionally tied to
    # that new task mechanism. In particular, AtlasPay's first stage is a
    # threshold-and-policy calculation, so it favors systematic reasoning over
    # the V1.1 leader's evidence-arbitration preference.
    "trace_v13.atlaspay.leader": {"reasoning": 0.70, "operational_execution": 0.15, "precision_review": 0.15},
    "trace_v13.atlaspay.api_architect": {"reasoning": 0.35, "evidence_synthesis": 0.40, "precision_review": 0.25},
    "trace_v13.atlaspay.migration_engineer": {"reasoning": 0.25, "operational_execution": 0.45, "precision_review": 0.30},
    "trace_v13.atlaspay.release_operator": {"operational_execution": 0.60, "precision_review": 0.40},
    "trace_v13.atlaspay.safety_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.65},
    "trace_v13.shieldsoc.leader": {"reasoning": 0.35, "evidence_synthesis": 0.25, "coordination": 0.40},
    "trace_v13.shieldsoc.leader_v3": {"reasoning": 0.60, "evidence_synthesis": 0.25, "coordination": 0.15},
    "trace_v13.shieldsoc.forensic_analyst": {"reasoning": 0.40, "evidence_synthesis": 0.40, "precision_review": 0.20},
    "trace_v13.shieldsoc.containment_engineer": {"reasoning": 0.25, "operational_execution": 0.45, "precision_review": 0.30},
    "trace_v13.shieldsoc.recovery_operator": {"coordination": 0.20, "operational_execution": 0.55, "precision_review": 0.25},
    "trace_v13.shieldsoc.compliance_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.65},
    # Research v1.5 uses independent stateful task kernels. These profiles are
    # fixed personnel/role priors, available only to the organization layer;
    # they encode no task answer, future state, or preferred leader.
    "trace_v15.atlaspay.release_director": {"reasoning": 0.30, "evidence_synthesis": 0.35, "coordination": 0.35},
    "trace_v15.atlaspay.dependency_analyst": {"reasoning": 0.55, "evidence_synthesis": 0.30, "precision_review": 0.15},
    "trace_v15.atlaspay.migration_engineer": {"reasoning": 0.35, "operational_execution": 0.45, "precision_review": 0.20},
    "trace_v15.atlaspay.reliability_engineer": {"operational_execution": 0.45, "precision_review": 0.40, "reasoning": 0.15},
    "trace_v15.atlaspay.governance_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.65},
    "trace_v15.shieldsoc.incident_commander": {"reasoning": 0.25, "evidence_synthesis": 0.35, "coordination": 0.40},
    "trace_v15.shieldsoc.threat_analyst": {"reasoning": 0.45, "evidence_synthesis": 0.35, "precision_review": 0.20},
    "trace_v15.shieldsoc.containment_engineer": {"reasoning": 0.30, "operational_execution": 0.50, "precision_review": 0.20},
    "trace_v15.shieldsoc.recovery_engineer": {"operational_execution": 0.50, "precision_review": 0.35, "coordination": 0.15},
    "trace_v15.shieldsoc.assurance_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.65},
    "trace_v15.ledgerguard.data_product_owner": {"reasoning": 0.20, "evidence_synthesis": 0.30, "coordination": 0.50},
    "trace_v15.ledgerguard.schema_analyst": {"reasoning": 0.50, "evidence_synthesis": 0.25, "precision_review": 0.25},
    "trace_v15.ledgerguard.reconciliation_engineer": {"reasoning": 0.35, "operational_execution": 0.45, "precision_review": 0.20},
    "trace_v15.ledgerguard.quality_engineer": {"operational_execution": 0.45, "precision_review": 0.40, "reasoning": 0.15},
    "trace_v15.ledgerguard.compliance_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.65},
    "trace_v15.cloudlane.change_coordinator": {"reasoning": 0.25, "evidence_synthesis": 0.20, "coordination": 0.55},
    "trace_v15.cloudlane.drift_analyst": {"reasoning": 0.50, "evidence_synthesis": 0.20, "precision_review": 0.30},
    "trace_v15.cloudlane.remediation_engineer": {"reasoning": 0.35, "operational_execution": 0.45, "precision_review": 0.20},
    "trace_v15.cloudlane.rollout_validator": {"operational_execution": 0.45, "precision_review": 0.40, "coordination": 0.15},
    "trace_v15.cloudlane.audit_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.65},
    "trace_v15.policyhub.review_coordinator": {"reasoning": 0.20, "evidence_synthesis": 0.35, "coordination": 0.45},
    "trace_v15.policyhub.source_analyst": {"reasoning": 0.35, "evidence_synthesis": 0.40, "precision_review": 0.25},
    "trace_v15.policyhub.synthesis_engineer": {"reasoning": 0.45, "evidence_synthesis": 0.40, "precision_review": 0.15},
    "trace_v15.policyhub.verification_editor": {"evidence_synthesis": 0.30, "precision_review": 0.55, "operational_execution": 0.15},
    "trace_v15.policyhub.policy_reviewer": {"evidence_synthesis": 0.40, "precision_review": 0.45, "coordination": 0.15},
    "trace_v15.capacitygrid.capacity_lead": {"reasoning": 0.25, "evidence_synthesis": 0.20, "coordination": 0.55},
    "trace_v15.capacitygrid.demand_analyst": {"reasoning": 0.45, "evidence_synthesis": 0.35, "precision_review": 0.20},
    "trace_v15.capacitygrid.allocation_engineer": {"reasoning": 0.40, "operational_execution": 0.45, "precision_review": 0.15},
    "trace_v15.capacitygrid.resilience_validator": {"operational_execution": 0.45, "precision_review": 0.40, "reasoning": 0.15},
    "trace_v15.capacitygrid.finance_reviewer": {"evidence_synthesis": 0.35, "precision_review": 0.55, "coordination": 0.10},
}


def role_profile_fit(employee: str, profile_id: str) -> float:
    """Return a fixed, normalized pre-stream compatibility score."""
    traits = _EMPLOYEE_CAPABILITY_PROFILES.get(employee)
    requirements = _ROLE_PROFILE_REQUIREMENTS.get(profile_id)
    if traits is None or requirements is None:
        return 0.5
    total = sum(requirements.values())
    if total <= 0:
        return 0.5
    return sum(weight * traits.get(dimension, 0.0) for dimension, weight in requirements.items()) / total


__all__ = [
    "PROFILE_MANIFEST_VERSION", "V13_PROFILE_MANIFEST_VERSION", "V15_PROFILE_MANIFEST_VERSION",
    "role_profile_fit",
]
