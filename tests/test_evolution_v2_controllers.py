from __future__ import annotations

import unittest

from tracebench.method_controllers import build_method_controller


METHODS = (
    "safe_gate", "regime_aware", "knowledge_portfolio", "role_optimizer",
    "counterfactual_critic", "workflow_graph", "fast_slow_evolution",
)


def _state() -> dict:
    roles = {"leader": "E1", "engineer": "E2", "reviewer": "E3", "planner": "E4", "specialist": "E5"}
    return {
        "organization": {"roles": roles, "leader": "E1", "change_cost": 0},
        "policy": {"version": 2}, "tooling": {"version": 3},
        "main": {"policy_version": 2, "tool_version": 3},
        "role_cards": {
            "leader": {"archetype": "leader"}, "engineer": {"archetype": "executor"},
            "reviewer": {"archetype": "reviewer"}, "planner": {"archetype": "planner"},
            "specialist": {"archetype": "specialist"},
        },
        "communication": {"edges": [], "reviewers": {}}, "rke_audit": [],
        "skills": {}, "memories": {},
    }


def _employees() -> dict:
    return {
        "E1": {"model_tier": "light", "style": "coordination"},
        "E2": {"model_tier": "strong", "style": "engineering"},
        "E3": {"model_tier": "light", "style": "precision review"},
        "E4": {"model_tier": "strong", "style": "broad planning"},
        "E5": {"model_tier": "light", "style": "specialist"},
    }


def _history(count: int = 18) -> list[dict]:
    rows = []
    role_order = ("leader", "engineer", "reviewer", "planner", "specialist")
    role_employee = _state()["organization"]["roles"]
    for index in range(count):
        selected = role_order[index % len(role_order):] + role_order[: index % len(role_order)]
        active = selected[:3]
        scores = {role: {"normalized_score": 3.0 if role == "leader" else 8.0} for role in active}
        rows.append({
            "score": 5.0 + index % 3,
            "per_role": {"roles": scores},
            "stages": [
                {"role": role, "agent_id": role_employee[role], "tool_results": [{"ok": role != "leader"}] * 4}
                for role in active
            ],
        })
    return rows


class EvolutionV2ControllerTests(unittest.TestCase):
    def test_seven_methods_are_independent_controllers(self):
        controllers = [build_method_controller(name) for name in METHODS]
        self.assertEqual([controller.name for controller in controllers], list(METHODS))
        self.assertEqual(len({type(controller) for controller in controllers}), 7)

    def test_safe_gate_rejects_unproven_raw_count_change(self):
        uncertain = [{"stages": [
            {"role": "leader", "agent_id": "E1", "tool_results": [{"ok": False}] * 2},
            {"role": "engineer", "agent_id": "E2", "tool_results": [{"ok": True}] * 2},
        ]}]
        actions = build_method_controller("safe_gate").review(
            review_window="R3", history=uncertain, state=_state(), employees=_employees(),
        )
        self.assertEqual([action.tool for action in actions], ["organization.keep"])
        self.assertIn("SafeGate", actions[0].args["reason"])

    def test_regime_aware_quarantines_old_memory(self):
        state = _state()
        state["memories"]["old"] = {
            "owner": "E1", "status": "active", "world_version": "policy-v1-tool-v1",
            "scope": "private", "target_roles": [],
        }
        actions = build_method_controller("regime_aware").after_episode(
            episode={"episode_id": "X13", "stages": []},
            evaluation={"success": False, "checks": []}, state=state, employees=_employees(),
        )
        self.assertEqual(actions[0].tool, "memory.quarantine")
        self.assertEqual(actions[0].args["id"], "old")

    def test_knowledge_portfolio_limits_and_filters_context(self):
        state = _state()
        knowledge = {
            "skills": {
                "old": {"status": "operational", "world_version": "policy-v1-tool-v1", "target_roles": ["engineer"]},
                "current": {"status": "operational", "world_version": "policy-v2-tool-v3", "target_roles": ["engineer"]},
                "extra": {"status": "candidate", "world_version": "current", "target_roles": ["engineer"]},
            },
            "memories": {
                f"m{index}": {"status": "active", "world_version": "policy-v2-tool-v3", "scope": "role", "target_roles": ["engineer"], "type": kind, "confidence": 0.5 + index / 10}
                for index, kind in enumerate(("episodic", "constraint", "negative", "episodic"))
            },
        }
        selected = build_method_controller("knowledge_portfolio").select_knowledge(
            agent_id="E2", role="engineer", state=state, knowledge=knowledge,
        )
        self.assertEqual(list(selected["skills"]), ["current"])
        self.assertEqual(len(selected["memories"]), 2)
        self.assertNotIn("old", selected["skills"])

    def test_role_optimizer_searches_complete_assignment(self):
        actions = build_method_controller("role_optimizer").review(
            review_window="R3", history=_history(), state=_state(), employees=_employees(),
        )
        self.assertIn(actions[0].tool, {"organization.keep", "organization.update"})
        if actions[0].tool == "organization.update":
            self.assertIn("120-assignment", actions[0].args["reason"])

    def test_counterfactual_critic_returns_auditable_decision(self):
        actions = build_method_controller("counterfactual_critic").review(
            review_window="R3", history=_history(), state=_state(), employees=_employees(),
        )
        self.assertIn(actions[0].tool, {"organization.keep", "organization.update"})
        text = actions[0].args["reason"] if actions[0].tool == "organization.keep" else actions[0].reason
        self.assertTrue("CounterfactualCritic" in text or "Shapley" in text)

    def test_workflow_graph_filters_artifacts_after_graph_edit(self):
        state = _state()
        state["rke_audit"] = [{"tool": "communication.add_edge"}]
        state["communication"]["edges"] = [{"source_role": "engineer", "target_role": "reviewer", "channel": "evidence_packet"}]
        artifacts = {"a": {"role": "engineer"}, "b": {"role": "planner"}}
        visible = build_method_controller("workflow_graph").select_artifacts(
            role="reviewer", state=state, artifacts=artifacts,
        )
        self.assertEqual(set(visible), {"a"})

    def test_fast_slow_waits_until_r3(self):
        actions = build_method_controller("fast_slow_evolution").review(
            review_window="R2", history=_history(12), state=_state(), employees=_employees(),
        )
        self.assertEqual(actions[0].tool, "organization.keep")
        self.assertIn("slow", actions[0].args["reason"].lower())


if __name__ == "__main__":
    unittest.main()
