from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from tracebench.agents import AgentResponse, ScriptedAgentAdapter
from tracebench.mainbench import CONFIRMATORY_PROFILES, build_main_manifest, validate_main_manifest
from tracebench.organization_runner import run_organization_episode, write_organization_episode_run


class MainBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = build_main_manifest()

    def test_main_manifest_is_balanced_and_valid(self) -> None:
        validate_main_manifest(self.manifest)
        streams = self.manifest["streams"]
        self.assertEqual(len(streams), 48)
        self.assertEqual(sum(stream["team_size"] == 3 for stream in streams), 8)
        self.assertEqual(sum(stream["team_size"] == 5 for stream in streams), 32)
        self.assertEqual(sum(stream["team_size"] == 8 for stream in streams), 8)
        for profile in CONFIRMATORY_PROFILES:
            self.assertEqual(
                sum(stream["organization_profile"] == profile and stream["team_size"] == 5 for stream in streams),
                8,
            )

    def test_main_shift_and_heldout_suite_are_separate(self) -> None:
        stream = next(item for item in self.manifest["streams"] if item["team_size"] == 5)
        self.assertEqual(stream["episodes"][11]["world_version"], "policy_v1")
        self.assertEqual(stream["episodes"][12]["world_version"], "policy_v2")
        self.assertEqual(len(stream["heldout_suite"]), 12)
        self.assertTrue(all(item["heldout"] for item in stream["heldout_suite"]))
        self.assertTrue(all(not item["memory_write_allowed"] for item in stream["heldout_suite"]))

    def test_variable_team_runner_supports_five_and_eight_people(self) -> None:
        for team_size in (5, 8):
            stream = next(item for item in self.manifest["streams"] if item["team_size"] == team_size)
            episode = stream["episodes"][0]
            expected = episode["truth"]["expected_answer"]

            def handler(request, answer=expected):
                return AgentResponse(answer={"value": answer}, summary={"outcome": request.stage_id, "evidence": []})

            adapters = {member: ScriptedAgentAdapter(handler) for member in episode["organization"]["active_members"]}
            run = run_organization_episode(episode, adapters)
            self.assertEqual(run.answer, expected)
            self.assertEqual(run.evaluation.Q, 1.0)
            self.assertEqual(run.model_requests, team_size)

    def test_heldout_task_uses_explicit_frozen_organization(self) -> None:
        stream = next(item for item in self.manifest["streams"] if item["team_size"] == 5)
        episode = stream["heldout_suite"][0]
        expected = episode["truth"]["expected_answer"]

        def handler(request):
            return AgentResponse(answer={"value": expected}, summary={"outcome": request.stage_id, "evidence": []})

        organization = stream["episodes"][-1]["organization"]
        adapters = {member: ScriptedAgentAdapter(handler) for member in organization["active_members"]}
        run = run_organization_episode(episode, adapters, organization=organization)
        self.assertEqual(run.evaluation.Q, 1.0)
        self.assertEqual(episode["frozen_organization_source"], "final_longitudinal_organization")

    def test_full_five_and_eight_person_streams_complete_under_controlled_adapter(self) -> None:
        for team_size in (5, 8):
            stream = next(item for item in self.manifest["streams"] if item["team_size"] == team_size)
            answers = {episode["task_id"]: episode["truth"]["expected_answer"] for episode in stream["episodes"]}

            def handler(request, expected_answers=answers):
                return AgentResponse(
                    answer={"value": expected_answers[request.task_id]},
                    summary={"outcome": request.stage_id, "evidence": []},
                )

            organization = stream["episodes"][0]["organization"]
            adapters = {member: ScriptedAgentAdapter(handler) for member in organization["active_members"]}
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                runs = []
                for episode in stream["episodes"]:
                    run = run_organization_episode(episode, adapters)
                    write_organization_episode_run(run, root / episode["task_id"])
                    runs.append(run)
                self.assertTrue((root / stream["episodes"][12]["task_id"] / "event_graph.json").is_file())
                self.assertTrue((root / stream["episodes"][12]["task_id"] / "evaluation.json").is_file())
            self.assertEqual(len(runs), 24)
            self.assertTrue(all(run.evaluation.Q == 1.0 for run in runs))
            self.assertEqual(runs[11].events[-1]["provenance"]["task_index"], 12)
            self.assertEqual(runs[12].events[-1]["provenance"]["task_index"], 13)


if __name__ == "__main__":
    unittest.main()
