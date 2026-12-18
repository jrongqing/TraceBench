from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter
from tracebench.method_controllers import build_method_controller
from tracebench.research_protocol import (
    RESEARCH_PROTOCOL_V14_VERSION,
    worker_public_state,
)
from tracebench.research_v14_cases import (
    INITIALIZATION_PROFILES_V14,
    RESEARCH_V14_CASES,
    V14_PROFILE_MANIFEST_VERSION,
    build_research_v14_case,
    research_v14_simulator_factory,
)


class ResearchV14CaseTests(unittest.TestCase):
    def test_equal_initialization_changes_only_role_mapping(self):
        expected_distance = {"global_fit": 0, "partial_mismatch": 3, "global_mismatch": 5}
        for case_id in RESEARCH_V14_CASES:
            specs = {
                profile: build_research_v14_case(case_id, profile)
                for profile in INITIALIZATION_PROFILES_V14
            }
            reference = specs["global_fit"]
            for profile, spec in specs.items():
                with self.subTest(case=case_id, profile=profile):
                    audit = spec["initialization"]["initial_match_audit"]
                    self.assertEqual(spec["benchmark_version"], RESEARCH_PROTOCOL_V14_VERSION)
                    self.assertEqual(spec["initialization"]["profile_manifest"], V14_PROFILE_MANIFEST_VERSION)
                    self.assertEqual(audit["policy"], "five_role_equal_profile_matching_v1_4")
                    self.assertTrue(all(weight == 1.0 for weight in audit["role_weights"].values()))
                    self.assertEqual(audit["changed_roles_from_global_fit"], expected_distance[profile])
                    self.assertFalse(spec["initialization"]["skills"])
                    self.assertFalse(spec["initialization"]["memories"])
                    self.assertEqual(spec["initialization"]["documents"], reference["initialization"]["documents"])
                    self.assertNotIn("organization_alignment_reference", spec["initial_state"])
                    self.assertNotIn("capability_reference_assignment", spec["initialization"])
                    self.assertTrue(all(
                        requirement["capability_demand"] == 1.0
                        for requirement in spec["initial_state"]["role_requirements"].values()
                    ))

    def test_workers_receive_indexes_not_document_contents(self):
        for case_id in RESEARCH_V14_CASES:
            with self.subTest(case=case_id):
                spec = build_research_v14_case(case_id, "global_mismatch")
                stage = spec["episodes"][0]["stages"][0]
                observation = stage["private_observation"]
                self.assertEqual(stage["tools"][0], "document.read")
                self.assertEqual(stage["max_agent_rounds"], 2)
                self.assertTrue(observation["document_index"])
                self.assertNotIn("evidence_records", observation)
                self.assertNotIn("decision_policy", observation)
                self.assertFalse(any("content" in item for item in observation["document_index"]))
                public = worker_public_state(
                    {**spec["initial_state"], "documents": spec["initialization"]["documents"]},
                    research_v1=True,
                )
                self.assertNotIn("documents", public)

    def test_oracle_closes_document_grounded_streams(self):
        for case_id in RESEARCH_V14_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v14_case(case_id, "global_mismatch")
                controller = build_method_controller("static_growth_v14")
                controller.configure_spec(spec)
                oracle = GoldenOracleAdapter(case_id, spec)
                adapters = {employee: oracle for employee in spec["initialization"]["employees"]}
                result = GoldenCaseRunner(
                    spec, adapters, Path(temporary), method_controller=controller,
                    simulator_factory=research_v14_simulator_factory(),
                ).run()
                self.assertEqual(result.completed, 36)
                self.assertEqual(result.mean_score, 10.0)

    def test_trace_evo_does_not_receive_a_registered_target(self):
        spec = build_research_v14_case("shieldsoc_incidentops_v14", "global_mismatch")
        controller = build_method_controller("trace_evo_v14")
        controller.configure_spec(spec)
        profile = spec["method_profile"]
        self.assertEqual(profile["matching_weights"], "all_roles_equal")
        self.assertEqual(profile["staffing_target"], "not-precomputed; infer only from declared profiles and public trajectory")
        self.assertEqual(profile["global_reconfiguration_gate"], "disabled")


if __name__ == "__main__":
    unittest.main()
