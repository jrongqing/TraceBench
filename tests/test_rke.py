from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tracebench.declarative_simulator import DeclarativeCaseSimulator
from tracebench.golden_simulator import GoldenSimulator
from tracebench.rke import RKE_VERSION, RKE_MUTATING_TOOLS
from tracebench.scenario_suite import ANCHOR_CASE_IDS, CASE_SUITE_IDS, build_suite_case
from tracebench.suite_runner import run_suite_oracle


class RKEBenchmarkTests(unittest.TestCase):
    def test_all_12_cases_expose_role_and_knowledge_contracts(self):
        for case_id in CASE_SUITE_IDS:
            with self.subTest(case_id=case_id):
                spec = build_suite_case(case_id)
                roles = spec["initialization"]["roles"]
                self.assertEqual(spec["benchmark_version"], RKE_VERSION)
                self.assertEqual(set(spec["role_cards"]), set(roles))
                self.assertTrue(spec["task_protocol"]["per_role_evaluation"])
                self.assertEqual(spec["task_protocol"]["attribution_version"], "stage-grounded-v0.2")
                for episode in spec["episodes"] + spec["heldout"]:
                    self.assertTrue(all(check["owner_role"] in roles for check in episode["checks"]))
                    self.assertTrue(all(stage["role_contract_id"] == stage["role"] for stage in episode["stages"]))
                    stage_roles = {stage["stage_id"]: stage["role"] for stage in episode["stages"]}
                    self.assertTrue(all(
                        check["owner_role"] == stage_roles[check["owner_stage_id"]]
                        for check in episode["checks"]
                    ))
                for ordinal in (11, 13, 16, 18, 19, 21, 22, 23, 24):
                    self.assertIn("rke_objective", spec["episodes"][ordinal - 1])
                self.assertTrue(all(item["rke_mutation_allowed"] is False for item in spec["heldout"]))

    def test_oracles_satisfy_every_declared_rke_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for case_id in CASE_SUITE_IDS:
                with self.subTest(case_id=case_id):
                    result = run_suite_oracle(case_id, root / case_id)
                    scored = [
                        record["evaluation"]["rke"]["normalized_score"]
                        for record in result.episode_results
                        if record["evaluation"]["rke"]["max_score"] > 0
                    ]
                    self.assertEqual(len(scored), 9)
                    self.assertTrue(all(score == 10.0 for score in scored))
                    self.assertTrue(all("per_role" in record["evaluation"] for record in result.episode_results + result.heldout_results))

    def test_frozen_tasks_reject_every_rke_mutation(self):
        for case_id in ("atlaspay", "shieldsoc"):
            with self.subTest(case_id=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_suite_case(case_id)
                simulator_class = GoldenSimulator if case_id in ANCHOR_CASE_IDS else DeclarativeCaseSimulator
                simulator = simulator_class(spec, temporary)
                actor = next(iter(spec["initialization"]["employees"]))
                episode_id = spec["heldout"][0]["episode_id"]
                for tool in RKE_MUTATING_TOOLS:
                    with self.assertRaisesRegex(ValueError, "frozen"):
                        simulator.execute(tool, {}, actor=actor, episode_id=episode_id)

    def test_skill_transfer_requires_receiver_recertification(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec = build_suite_case("shieldsoc")
            simulator = DeclarativeCaseSimulator(spec, temporary)
            employees = list(spec["initialization"]["employees"])
            source, receiver = employees[0], employees[1]
            simulator.execute(
                "skill.create",
                {"id": "test-skill", "procedure": "verify state", "target_roles": ["leader"]},
                actor=source,
                episode_id=spec["episodes"][0]["episode_id"],
            )
            simulator.execute(
                "skill.transfer", {"id": "test-skill", "owner": receiver},
                actor=source, episode_id=spec["episodes"][0]["episode_id"],
            )
            skill = simulator.state["skills"]["test-skill"]
            self.assertEqual(skill["status"], "candidate")
            self.assertEqual(skill["certifications"], {})
            simulator.execute(
                "skill.recertify", {"id": "test-skill", "success": True, "evidence_id": "shadow-1"},
                actor=receiver, episode_id=spec["episodes"][1]["episode_id"],
            )
            self.assertEqual(skill["status"], "operational")
            self.assertTrue(skill["certifications"][receiver]["success"])


if __name__ == "__main__":
    unittest.main()
