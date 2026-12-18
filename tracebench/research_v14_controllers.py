"""Research v1.4 controllers for document-grounded, equal-matching streams."""

from __future__ import annotations

from typing import Any

from .research_protocol import RESEARCH_PROTOCOL_V14_VERSION
from .research_v13_controllers import (
    SharedWorkflowMemoryV13Controller,
    SkillLibraryTransferV13Controller,
    StaticGrowthV13Controller,
    TraceEvoV13Controller,
)


RESEARCH_V14_METHODS = (
    "static_growth_v14",
    "shared_workflow_memory_v14",
    "skill_library_transfer_v14",
    "trace_evo_v14",
)


class StaticGrowthV14Controller(StaticGrowthV13Controller):
    """Fixed organization with the same bounded local growth as TRACE-EVO."""

    name = "static_growth_v14"
    protocol_version = RESEARCH_PROTOCOL_V14_VERSION
    knowledge_prefix = "RV14"
    method_label = "v1.4"


class SharedWorkflowMemoryV14Controller(SharedWorkflowMemoryV13Controller):
    name = "shared_workflow_memory_v14"
    protocol_version = RESEARCH_PROTOCOL_V14_VERSION
    knowledge_prefix = "RV14"
    method_label = "v1.4"


class SkillLibraryTransferV14Controller(SkillLibraryTransferV13Controller):
    name = "skill_library_transfer_v14"
    protocol_version = RESEARCH_PROTOCOL_V14_VERSION
    knowledge_prefix = "RV14"
    method_label = "v1.4"


class TraceEvoV14Controller(TraceEvoV13Controller):
    """Observed-impact alignment without a precomputed staffing target.

    The controller may combine fixed employee/role profiles with public work
    failures, but it never receives an oracle assignment.  All five roles
    enter the same equal-weight matching objective; direct trajectory evidence
    is required before a reversible cycle is proposed.
    """

    name = "trace_evo_v14"
    protocol_version = RESEARCH_PROTOCOL_V14_VERSION
    knowledge_prefix = "RV14"
    method_label = "v1.4"
    # V1.4 has no registered target mapping, so a full preset five-role move
    # is prohibited.  The inherited planner can only propose an evidence-gated
    # two- or three-role reversible cycle.
    allow_registered_global_reconfiguration = False
    registered_global_min_distance = 99
    priority_catastrophic_failure_rate_floor = 0.25
    priority_catastrophic_propagation_floor = 0.50
    priority_profile_failure_rate_floor = 0.25
    priority_profile_min_fit_gain = 0.05
    priority_protected_loss_budget = 0.0

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "role_policy": "five-role-equal-profile-plus-public-impact-v1_4",
            "matching_weights": "all_roles_equal",
            "staffing_target": "not-precomputed; infer only from declared profiles and public trajectory",
            "global_reconfiguration_gate": "disabled",
            "document_interaction": "bounded-retrieve-then-act",
            "knowledge_namespace": self.knowledge_prefix,
        })


__all__ = [
    "RESEARCH_V14_METHODS", "SharedWorkflowMemoryV14Controller",
    "SkillLibraryTransferV14Controller", "StaticGrowthV14Controller",
    "TraceEvoV14Controller",
]
