from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter
from tracebench.method_controllers import build_method_controller
from tracebench.scenario_suite import build_suite_case
from tracebench.suite_runner import suite_simulator_factory


class TeamMeetingTests(unittest.TestCase):
    def test_periodic_method_records_five_notes_after_task_six(self):
        spec = build_suite_case("atlaspay")
        controller = build_method_controller("periodic_team_experience_sharing_v0_1")
        controller.configure_spec(spec)
        adapter = GoldenOracleAdapter("atlaspay", spec)
        adapters = {agent: adapter for agent in spec["initialization"]["employees"]}

        with tempfile.TemporaryDirectory() as temporary:
            kwargs = {
                "model_assignments": {agent: "oracle" for agent in adapters},
                "organization_updates_enabled": False,
                "method_controller": controller,
                "stop_after_episode_id": str(spec["episodes"][5]["episode_id"]),
            }
            simulator_factory = suite_simulator_factory("atlaspay")
            if simulator_factory is not None:
                kwargs["simulator_factory"] = simulator_factory
            runner = GoldenCaseRunner(
                spec, adapters, temporary,
                **kwargs,
            )
            result = runner.run()
            episode_id = str(spec["episodes"][5]["episode_id"])
            record = json.loads(
                (Path(temporary) / "episodes" / episode_id / "episode_result.json").read_text()
            )

        self.assertEqual(result.completed, 6)
        self.assertEqual(record["team_meeting"]["completed_growth_tasks"], 6)
        self.assertEqual(len(record["team_meeting"]["notes"]), 5)
        self.assertEqual(record["team_meeting"]["failures"], [])
        self.assertEqual(controller.diagnostics()["team_meeting_note_count"], 5)
        self.assertEqual(result.final_state["organization"]["change_cost"], 0)


if __name__ == "__main__":
    unittest.main()
