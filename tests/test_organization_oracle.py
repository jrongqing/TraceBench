from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.organization_oracle import (
    apply_candidate_to_checkpoint,
    choose_candidate,
    enumerate_organization_candidates,
    episode_windows,
    prepare_checkpoint_branch,
)
from tracebench.golden_runner import GoldenCaseRunner
from tracebench.scenario_suite import build_suite_case
from tracebench.suite_runner import DeclarativeOracleAdapter, suite_simulator_factory


ROLES = {
    "leader": "E1",
    "engineer": "E2",
    "reviewer": "E3",
    "operator": "E4",
    "auditor": "E5",
}


class OrganizationOracleTests(unittest.TestCase):
    def test_local_and_exhaustive_candidate_spaces_are_complete(self):
        local = enumerate_organization_candidates(ROLES)
        exhaustive = enumerate_organization_candidates(ROLES, space="exhaustive_permutations")

        self.assertEqual(len(local), 11)
        self.assertEqual(len(exhaustive), 120)
        self.assertEqual(len({tuple(item.roles) for item in exhaustive}), 120)
        self.assertEqual(local[0].candidate_id, "keep")

    def test_transition_cost_separates_leader_and_nonleader_swaps(self):
        candidates = {item.candidate_id: item for item in enumerate_organization_candidates(ROLES)}

        self.assertEqual(candidates["swap__engineer__reviewer"].transition_cost, 1)
        self.assertEqual(candidates["swap__engineer__leader"].transition_cost, 3)
        self.assertEqual(candidates["swap__engineer__leader"].leader, "E2")

    def test_checkpoint_patch_preserves_employee_bound_knowledge(self):
        candidate = next(
            item for item in enumerate_organization_candidates(ROLES)
            if item.candidate_id == "swap__engineer__leader"
        )
        record = {
            "state_after": {
                "organization": {"roles": ROLES, "leader": "E1", "change_cost": 0},
                "memories": {"M1": {"owner": "E1", "status": "active"}},
                "skills": {"S1": {"owner": "E2", "status": "operational"}},
            }
        }

        patched = apply_candidate_to_checkpoint(record, candidate)

        self.assertEqual(patched["state_after"]["organization"]["leader"], "E2")
        self.assertEqual(patched["state_after"]["organization"]["change_cost"], 3)
        self.assertEqual(patched["state_after"]["memories"]["M1"]["owner"], "E1")
        self.assertEqual(patched["state_after"]["skills"]["S1"]["owner"], "E2")

    def test_branch_copies_only_prefix_and_is_resumable(self):
        candidate = enumerate_organization_candidates(ROLES)[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            branch = root / "branch"
            spec = {
                "episodes": [{"episode_id": "T1"}, {"episode_id": "T2"}],
                "heldout": [{"episode_id": "H1"}],
            }
            (source / "episodes" / "T1").mkdir(parents=True)
            (source / "episodes" / "T2").mkdir(parents=True)
            (source / "episodes" / "H1").mkdir(parents=True)
            (source / "case_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            for episode_id in ("T1", "T2", "H1"):
                record = {"state_after": {"organization": {"roles": ROLES, "leader": "E1", "change_cost": 0}}}
                (source / "episodes" / episode_id / "episode_result.json").write_text(json.dumps(record), encoding="utf-8")

            prepare_checkpoint_branch(source, branch, checkpoint_episode_id="T2", candidate=candidate)
            prepare_checkpoint_branch(source, branch, checkpoint_episode_id="T2", candidate=candidate)

            self.assertTrue((branch / "episodes" / "T1" / "episode_result.json").is_file())
            self.assertFalse((branch / "episodes" / "H1").exists())
            patched = json.loads((branch / "episodes" / "T2" / "episode_result.json").read_text(encoding="utf-8"))
            self.assertEqual(patched["state_after"]["organization"]["roles"], candidate.role_mapping)

    def test_online_and_clairvoyant_selection_use_different_windows(self):
        rows = [
            {"candidate": {"candidate_id": "keep", "transition_cost": 0}, "past": {"score_sum": 30}, "future": {"score_sum": 40}},
            {"candidate": {"candidate_id": "swap", "transition_cost": 1}, "past": {"score_sum": 35}, "future": {"score_sum": 60}},
            {"candidate": {"candidate_id": "costly", "transition_cost": 3}, "past": {"score_sum": 40}, "future": {"score_sum": 41}},
        ]

        online = choose_candidate(rows, score_key="past", cost_weight=2.0)
        clairvoyant = choose_candidate(rows, score_key="future", cost_weight=2.0)

        self.assertEqual(online["candidate"]["candidate_id"], "costly")
        self.assertEqual(clairvoyant["candidate"]["candidate_id"], "swap")

    def test_episode_windows_do_not_leak_future_into_online_diagnostic(self):
        spec = {
            "episodes": [{"episode_id": f"T{index}"} for index in range(1, 7)],
            "heldout": [{"episode_id": "H1"}, {"episode_id": "H2"}],
        }
        windows = episode_windows(spec, "T2", "T4")
        self.assertEqual(windows["online_diagnostic"], ["T3", "T4"])
        self.assertEqual(windows["future"], ["T5", "T6", "H1", "H2"])

    def test_runner_can_stop_at_a_durable_branch_checkpoint(self):
        spec = build_suite_case("shieldsoc", role_seed=71603)
        adapter = DeclarativeOracleAdapter(spec)
        adapters = {employee_id: adapter for employee_id in spec["initialization"]["employees"]}
        with tempfile.TemporaryDirectory() as temporary:
            runner = GoldenCaseRunner(
                spec, adapters, temporary,
                simulator_factory=suite_simulator_factory("shieldsoc"),
                stop_after_episode_id="SS06",
            )
            result = runner.run()
            metrics = json.loads((Path(temporary) / "metrics.json").read_text(encoding="utf-8"))

        self.assertEqual(result.completed, 6)
        self.assertFalse(metrics["protocol"]["full_stream_completed"])


if __name__ == "__main__":
    unittest.main()
