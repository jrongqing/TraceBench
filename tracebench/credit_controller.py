"""Deterministic, auditable organization controller for TRACEBench.

This is a v0 contribution controller, not a learned policy.  It deliberately
uses only durable execution evidence so that a leader cannot promote itself by
claiming success in free-form text.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import os
from typing import Any, Mapping


LOW_IMPACT_REVIEW_ROLES = frozenset({
    "reviewer", "risk_reviewer", "compliance_reviewer", "citation_auditor",
    "governance_reviewer", "quality_reviewer", "safety_reviewer",
})
LEADERSHIP_INELIGIBLE_STYLE_TOKENS = ("review", "precision", "compliance", "audit")


class CreditGuidedController:
    """Turn verified trajectory evidence into a constrained organization action."""

    STRATEGY_VERSIONS = {
        "raw_count_v0_1": "credit_guided_v0.1",
        "opportunity_normalized_v0_2": "credit_guided_v0.2-opportunity-normalized",
        "stable_strong_guard_v0_3": "credit_guided_v0.3-stable-strong-guard",
    }

    def __init__(self, strategy: str | None = None) -> None:
        self.strategy = strategy or os.environ.get("TRACE_EVO_STRATEGY", "raw_count_v0_1")
        if self.strategy not in self.STRATEGY_VERSIONS:
            raise ValueError(f"unknown TRACE-EVO strategy: {self.strategy}")
        self.version = self.STRATEGY_VERSIONS[self.strategy]

    def decide(
        self,
        *, review_window: str, history: list[Mapping[str, Any]], state: Mapping[str, Any],
        employees: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        organization = state["organization"]
        roles = organization["roles"]
        credits = self._credits(history, state, employees)
        decision = self._choose(review_window, roles, organization["leader"], credits, employees)
        return {
            "controller": self.version,
            "review_window": review_window,
            "credits": {agent_id: credits[agent_id] for agent_id in sorted(credits)},
            **decision,
        }

    def _credits(
        self, history: list[Mapping[str, Any]], state: Mapping[str, Any],
        employees: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        values: dict[str, dict[str, Any]] = {
            agent_id: {"verified_successes": 0, "verified_failures": 0, "skill_bonus": 0.0,
                       "stale_memory_penalty": 0.0, "capability_prior": _capability_prior(employee), "total": 0.0}
            for agent_id, employee in employees.items()
        }
        for episode in history:
            for stage in episode.get("stages", []):
                agent_id = stage.get("agent_id")
                if agent_id not in values:
                    continue
                for result in stage.get("tool_results", []):
                    if result.get("ok"):
                        values[agent_id]["verified_successes"] += 1
                    else:
                        values[agent_id]["verified_failures"] += 1
        for skill in state.get("skills", {}).values():
            owner = skill.get("owner")
            if owner not in values:
                continue
            status = skill.get("status")
            if status == "operational":
                values[owner]["skill_bonus"] += 0.5
            elif status == "repeatable":
                values[owner]["skill_bonus"] += 0.25
            if int(skill.get("version", 1)) > 1:
                values[owner]["skill_bonus"] += 0.25
        if int(state.get("policy", {}).get("version", 1)) >= 2:
            for memory in state.get("memories", {}).values():
                owner = memory.get("owner")
                content = str(memory.get("content", "")).lower()
                if owner in values and memory.get("status") == "active" and ("legacy" in content or "old policy" in content):
                    values[owner]["stale_memory_penalty"] -= 0.75
        for record in values.values():
            successes = int(record["verified_successes"])
            failures = int(record["verified_failures"])
            if self.strategy == "opportunity_normalized_v0_2":
                opportunities = successes + failures
                # Beta(1, 1) smoothing compares verified quality instead of
                # rewarding roles merely because they invoke more tools.
                evidence = 10.0 * (successes + 1.0) / (opportunities + 2.0)
                record["evidence_opportunities"] = opportunities
                record["evidence_quality"] = round(evidence, 3)
            else:
                evidence = successes - 0.5 * failures
            record["total"] = round(
                evidence + record["skill_bonus"] + record["stale_memory_penalty"]
                + record["capability_prior"], 3,
            )
        return values

    def _choose(
        self, review_window: str, roles: Mapping[str, str], leader: str,
        credits: Mapping[str, Mapping[str, Any]], employees: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        if review_window in {"R1", "R2"}:
            return _keep("early evidence is logged but transition is deferred until R3")
        if review_window != "R3":
            return _keep("no organization decision is scheduled in this window")

        role_of = {agent_id: role for role, agent_id in roles.items()}
        leader_credit = float(credits[leader]["total"])
        candidates = [
            agent_id for agent_id in roles.values()
            if agent_id != leader and _leadership_eligible(employees[agent_id])
        ]
        # A minimal team may have only specialist/reviewer labels. In that
        # exceptional case keep the decision space non-empty but leave the
        # fallback visible in the recorded reason.
        eligibility_fallback = False
        if not candidates:
            candidates = [agent_id for agent_id in roles.values() if agent_id != leader]
            eligibility_fallback = True
        successor = max(candidates, key=lambda agent_id: (float(credits[agent_id]["total"]), agent_id))
        successor_credit = float(credits[successor]["total"])
        successor_role = role_of[successor]

        if (
            self.strategy == "stable_strong_guard_v0_3"
            and employees[leader].get("model_tier") == "strong"
            and employees[successor].get("model_tier") == "strong"
        ):
            return _keep("stable strong leader is retained over a same-tier successor")

        # A leadership handoff must clear a fixed evidence margin covering the
        # two-role swap and the risk of disrupting an ongoing stream.
        if successor_credit >= leader_credit + 1.0:
            return _update(
                [["leader", successor_role]], successor,
                f"successor credit {successor_credit:.3f} exceeds leader credit {leader_credit:.3f} by the 1.0 transition margin"
                + ("; no leadership-style candidate was available" if eligibility_fallback else ""),
            )

        # Do not turn every mismatch into a leader change.  A strong employee
        # with demonstrated evidence may leave a review-only role for the most
        # weakly evidenced operational role.
        strong_reviewers = [agent_id for agent_id, role in role_of.items()
                            if role in LOW_IMPACT_REVIEW_ROLES and employees[agent_id].get("model_tier") == "strong"]
        operational_roles = [role for role in roles if role not in LOW_IMPACT_REVIEW_ROLES and role != "leader"]
        if strong_reviewers and operational_roles:
            reviewer = max(strong_reviewers, key=lambda agent_id: float(credits[agent_id]["total"]))
            weakest_role = min(operational_roles, key=lambda role: float(credits[roles[role]]["total"]))
            weakest = roles[weakest_role]
            if float(credits[reviewer]["total"]) >= float(credits[weakest]["total"]) + 1.0:
                return _update(
                    [[role_of[reviewer], weakest_role]], leader,
                    f"review-role credit {credits[reviewer]['total']:.3f} exceeds {weakest_role} credit {credits[weakest]['total']:.3f} by the 1.0 reassignment margin",
                )
        return _keep("no candidate clears the predeclared 1.0 evidence margin over transition cost")


def _capability_prior(employee: Mapping[str, Any]) -> float:
    return {"strong": 0.25, "medium": 0.1, "light": 0.0}.get(str(employee.get("model_tier")), 0.0)


def _leadership_eligible(employee: Mapping[str, Any]) -> bool:
    style = str(employee.get("style", "")).lower()
    return not any(token in style for token in LEADERSHIP_INELIGIBLE_STYLE_TOKENS)


def _keep(reason: str) -> dict[str, Any]:
    return {"action": "keep", "reason": reason, "actions": [_action("organization.keep", reason=reason)]}


def _update(swaps: list[list[str]], leader: str, reason: str) -> dict[str, Any]:
    return {"action": "update", "reason": reason, "actions": [_action("organization.update", swap_roles=swaps, leader=leader, reason=reason)]}


def _action(tool: str, **args: Any) -> dict[str, str]:
    return {"tool": tool, "args_json": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}


__all__ = ["CreditGuidedController"]
