from __future__ import annotations

import json
from pathlib import Path
import unittest

from tracebench.model_allocations import MODEL_ALLOCATIONS, apply_model_allocation
from tracebench.scenario_suite import CASE_SUITE_IDS, build_suite_case


ROOT = Path(__file__).resolve().parents[1]


class ModelAllocationTests(unittest.TestCase):
    def test_ten_primary_pairs_and_two_bounds_cover_five_agents(self):
        self.assertEqual(len(MODEL_ALLOCATIONS), 12)
        self.assertEqual(MODEL_ALLOCATIONS["M00"], ())
        self.assertEqual(MODEL_ALLOCATIONS["M11"], (0, 1, 2, 3, 4))
        self.assertEqual(
            {positions for name, positions in MODEL_ALLOCATIONS.items() if name not in {"M00", "M11"}},
            {(a, b) for a in range(5) for b in range(a + 1, 5)},
        )

    def test_allocation_updates_profile_tiers_without_changing_roles_or_knowledge(self):
        original = build_suite_case("shieldsoc", role_seed=71602)
        updated = apply_model_allocation(original, "M03")
        employees = sorted(updated["initialization"]["employees"])
        self.assertEqual(updated["initialization"]["strong_agent_ids"], [employees[0], employees[3]])
        self.assertEqual(updated["initialization"]["roles"], original["initialization"]["roles"])
        self.assertEqual(updated["initialization"]["memories"], original["initialization"]["memories"])
        self.assertEqual(original["scenario_id"], "veteran_leader__role_seed_71602")

    def test_fixed_three_initializations_match_default_case_roles(self):
        registry = json.loads(
            (ROOT / "trace_evo" / "fixed_three_initializations_12case_v01.json").read_text()
        )
        self.assertFalse(registry["seed_variation"])
        self.assertEqual(set(registry["cases"]), set(CASE_SUITE_IDS))
        for case_id, states in registry["cases"].items():
            self.assertEqual(
                list(states), ["reasonable", "moderate_mismatch", "severe_mismatch"],
            )
            spec = build_suite_case(case_id)
            agents = sorted(spec["initialization"]["employees"])
            agent_roles = {
                agent: role for role, agent in spec["initialization"]["roles"].items()
            }
            allocations = []
            for state in states.values():
                allocation = state["allocation"]
                allocations.append(allocation)
                actual_roles = [agent_roles[agents[index]] for index in MODEL_ALLOCATIONS[allocation]]
                self.assertEqual(actual_roles, state["pro_roles"])
            self.assertEqual(len(set(allocations)), 3)


if __name__ == "__main__":
    unittest.main()
