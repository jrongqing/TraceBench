"""V1.2 semantic-decision controllers.

These classes reuse the audited organization logic from V1.1, but bind it to
the V1.2 protocol and a separate knowledge namespace.  V1.2 deliberately
does not permit an executable task-solving program to be distilled or copied:
Skills are concise, verified operating guidance and workers must still select
an evidence-grounded business proposal themselves.
"""

from __future__ import annotations

from typing import Any

from .research_protocol import RESEARCH_PROTOCOL_V12_VERSION
from .research_v11_controllers import (
    SharedWorkflowMemoryV11Controller,
    SkillLibraryTransferV11Controller,
    StaticGrowthV11Controller,
    TraceEvoV11Controller,
)


RESEARCH_V12_METHODS = (
    "static_growth_v12",
    "shared_workflow_memory_v12",
    "skill_library_transfer_v12",
    "trace_evo_v12",
)


class _V12ControllerMixin:
    protocol_version = RESEARCH_PROTOCOL_V12_VERSION
    knowledge_prefix = "RV12"
    method_label = "v1.2"
    executable_skill_programs = False


class StaticGrowthV12Controller(_V12ControllerMixin, StaticGrowthV11Controller):
    """Static organization with bounded, private semantic work experience."""

    name = "static_growth_v12"


class SharedWorkflowMemoryV12Controller(_V12ControllerMixin, SharedWorkflowMemoryV11Controller):
    """Static organization plus team-visible, bounded workflow memory."""

    name = "shared_workflow_memory_v12"


class SkillLibraryTransferV12Controller(_V12ControllerMixin, SkillLibraryTransferV11Controller):
    """Static organization plus verified, non-executable Skill transfer."""

    name = "skill_library_transfer_v12"


class TraceEvoV12Controller(_V12ControllerMixin, TraceEvoV11Controller):
    """Capability-first role alignment with recertified semantic knowledge handoff."""

    name = "trace_evo_v12"

    def configure_spec(self, spec: dict[str, Any]) -> None:
        super().configure_spec(spec)
        spec["method_profile"].update({
            "role_policy": "capability-first-observed-impact-alignment-v1_2",
            "skill_execution": "guidance-only-no-preinstalled-or-distilled-solver",
            "knowledge_namespace": self.knowledge_prefix,
        })


__all__ = [
    "RESEARCH_V12_METHODS", "SharedWorkflowMemoryV12Controller",
    "SkillLibraryTransferV12Controller", "StaticGrowthV12Controller",
    "TraceEvoV12Controller",
]
