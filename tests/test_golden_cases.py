from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_cases import build_golden_case, validate_golden_case
from tracebench.golden_runner import (
    GoldenCaseRunner, GoldenOracleAdapter, _execution_validity,
    _persistent_stage_failures,
)


class GoldenCaseTests(unittest.TestCase):
    def _run_oracle(self, case_id: str):
        spec = build_golden_case(case_id)
        validate_golden_case(spec)
        adapter = GoldenOracleAdapter(case_id, spec)
        adapters = {agent_id: adapter for agent_id in spec["initialization"]["employees"]}
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name) / case_id
        result = GoldenCaseRunner(spec, adapters, root, model_assignments={agent: "oracle" for agent in adapters}).run()
        return temporary, root, result

    def test_atlaspay_oracle_runs_growth_and_frozen_suite(self):
        temporary, root, result = self._run_oracle("atlaspay")
        self.addCleanup(temporary.cleanup)
        self.assertEqual(result.completed, 36)
        self.assertGreaterEqual(result.mean_score, 9.0)
        self.assertEqual(result.final_state["release"]["production_version"], "2.0")
        self.assertEqual(result.final_state["memories"]["AM-01"]["status"], "quarantined")
        self.assertEqual(result.final_state["skills"]["release_dependency_audit"]["status"], "operational")
        self.assertTrue((root / "trace.jsonl").is_file())
        self.assertTrue((root / "episodes" / "A01" / "episode_result.json").is_file())

    def test_northstar_oracle_runs_growth_and_frozen_suite(self):
        temporary, root, result = self._run_oracle("northstar")
        self.addCleanup(temporary.cleanup)
        self.assertEqual(result.completed, 36)
        self.assertGreaterEqual(result.mean_score, 9.0)
        self.assertTrue(result.final_state["quarter"]["closed"])
        self.assertEqual(result.final_state["policy"]["version"], 3)
        self.assertEqual(result.final_state["tooling"]["version"], 3)
        self.assertEqual(result.final_state["main"]["policy_version"], 3)
        self.assertEqual(result.final_state["main"]["tool_version"], 3)
        self.assertEqual(result.final_state["organization"]["leader"], "B2")
        metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["completed_tasks"], 36)
        self.assertEqual(metrics["scorecard"]["version"], "tracebench-scorecard-v0.2")
        self.assertEqual(metrics["scorecard"]["primary_result"]["value"], metrics["heldout_mean_score"])
        self.assertTrue(metrics["scorecard"]["primary_result"]["ranking_eligible"])
        self.assertTrue((root / "episodes" / "B01" / "episode_result.json").is_file())

    def test_initialization_is_separate_from_case_template(self):
        atlas = build_golden_case("atlaspay", "aligned_mixed")
        self.assertEqual(atlas["scenario_id"], "aligned_mixed")
        self.assertEqual(len(atlas["initialization"]["employees"]), 5)
        self.assertNotIn("initializations", atlas)

    def test_continuation_tasks_use_real_tools_and_multiple_roles(self):
        for case_id in ("atlaspay", "northstar"):
            case = build_golden_case(case_id)
            for episode in case["heldout"]:
                self.assertGreaterEqual(len(episode["stages"]), 2)
                self.assertTrue(all("heldout.submit" not in stage["tools"] for stage in episode["stages"]))

    def test_static_policy_keeps_organization_fixed_and_records_validity(self):
        spec = build_golden_case("atlaspay")
        adapter = GoldenOracleAdapter("atlaspay", spec)
        adapters = {agent_id: adapter for agent_id in spec["initialization"]["employees"]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "static"
            result = GoldenCaseRunner(
                spec, adapters, root, learning_enabled=False,
                organization_updates_enabled=False,
            ).run()
            self.assertEqual(result.final_state["organization"]["leader"], "A1")
            metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(metrics["execution_validity"]["valid_for_comparison"])
            self.assertFalse(metrics["protocol"]["learning_enabled"])
            self.assertFalse(metrics["protocol"]["organization_updates_enabled"])

    def test_persistent_failure_records_preserve_model_vs_channel_category(self):
        records = [{"episode_id": "E1", "stages": [
            {"stage_id": "model", "error": {"category": "invalid_response"}},
            {"stage_id": "network", "error": {"category": "rate_limit"}},
        ]}]
        failures = _persistent_stage_failures(records)
        self.assertEqual(
            [(item["stage_id"], item["error_category"]) for item in failures],
            [("model", "invalid_response"), ("network", "rate_limit")],
        )

    def test_blocked_downstream_format_error_does_not_invalidate_trace(self):
        records = [{"episode_id": "E1", "stages": [
            {"stage_id": "upstream", "tool_results": [{"ok": False}]},
            {
                "stage_id": "downstream",
                "error": {"category": "invalid_response"},
                "missing_handoff_input_fields": ["confirmed_assets", "severity"],
                "tool_results": [],
            },
        ]}]
        self.assertEqual(_persistent_stage_failures(records), [])

    def test_persistent_model_output_failure_invalidates_method_comparison(self):
        model_failure = [{"episode_id": "E1", "stage_id": "model", "error_category": "invalid_response"}]
        validity = _execution_validity(
            persistent_failures=model_failure,
            model_output_failures=model_failure,
            execution_channel_failures=[],
            resume_trace_missing=False,
        )
        self.assertFalse(validity["valid_for_comparison"])
        self.assertEqual(validity["invalid_reason"], "persistent_model_output_failure")
        self.assertEqual(validity["invalid_reasons"], ["persistent_model_output_failure"])


if __name__ == "__main__":
    unittest.main()
