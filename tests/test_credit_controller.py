from __future__ import annotations

import json
import unittest

from tracebench.credit_controller import CreditGuidedController
from tracebench.scenario_suite import build_suite_case
from tracebench.declarative_simulator import DeclarativeCaseSimulator


class CreditGuidedControllerTests(unittest.TestCase):
    def test_defers_early_decision_and_promotes_verified_successor_at_r3(self):
        spec = build_suite_case("shieldsoc", initialization_profile="veteran_light_leader")
        simulator = DeclarativeCaseSimulator(spec, "/tmp/tracebench-credit-controller-test")
        state = simulator.snapshot()
        state["policy"]["version"] = 2
        history = [{"stages": [
            {"agent_id": "SS2", "tool_results": [{"ok": True}, {"ok": True}]},
            {"agent_id": "SS1", "tool_results": [{"ok": False}]},
        ]}]
        controller = CreditGuidedController()
        early = controller.decide(review_window="R1", history=history, state=state, employees=spec["initialization"]["employees"])
        final = controller.decide(review_window="R3", history=history, state=state, employees=spec["initialization"]["employees"])
        self.assertEqual(early["action"], "keep")
        self.assertEqual(final["action"], "update")
        self.assertEqual(final["actions"][0]["tool"], "organization.update")
        self.assertEqual(json.loads(final["actions"][0]["args_json"])["leader"], "SS2")
        self.assertIn("SS2", final["credits"])

    def test_opportunity_normalization_removes_role_exposure_advantage(self):
        spec = build_suite_case("shieldsoc", initialization_profile="veteran_light_leader")
        simulator = DeclarativeCaseSimulator(spec, "/tmp/tracebench-credit-normalized-test")
        history = [{"stages": [
            {"agent_id": "SS1", "tool_results": [{"ok": True}] * 4},
            {"agent_id": "SS2", "tool_results": [{"ok": True}] * 12 + [{"ok": False}] * 4},
        ]}]
        decision = CreditGuidedController("opportunity_normalized_v0_2").decide(
            review_window="R3", history=history, state=simulator.snapshot(),
            employees=spec["initialization"]["employees"],
        )
        self.assertEqual(decision["action"], "keep")
        self.assertEqual(decision["controller"], "credit_guided_v0.2-opportunity-normalized")
        self.assertEqual(decision["credits"]["SS2"]["evidence_opportunities"], 16)

    def test_stable_strong_guard_keeps_same_tier_leader(self):
        spec = build_suite_case("shieldsoc", role_seed=71602)
        simulator = DeclarativeCaseSimulator(spec, "/tmp/tracebench-credit-strong-guard-test")
        leader = spec["initialization"]["leader"]
        employees = spec["initialization"]["employees"]
        strong_successor = next(
            agent_id for agent_id, employee in employees.items()
            if agent_id != leader and employee["model_tier"] == "strong"
        )
        history = [{"stages": [
            {"agent_id": leader, "tool_results": [{"ok": True}]},
            {"agent_id": strong_successor, "tool_results": [{"ok": True}] * 8},
        ]}]
        decision = CreditGuidedController("stable_strong_guard_v0_3").decide(
            review_window="R3", history=history, state=simulator.snapshot(), employees=employees,
        )
        self.assertEqual(decision["action"], "keep")
        self.assertIn("same-tier successor", decision["reason"])


if __name__ == "__main__":
    unittest.main()
