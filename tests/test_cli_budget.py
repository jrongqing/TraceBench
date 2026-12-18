from __future__ import annotations

from copy import deepcopy
import unittest

from tracebench.cli import _paired_task_sha256, _required_worker_requests_for_run
from tracebench.method_controllers import build_method_controller
from tracebench.research_v11_cases import build_research_v11_case


class CliBudgetTests(unittest.TestCase):
    def test_bounded_research_v11_run_uses_only_the_selected_worker_call_floor(self):
        spec = build_research_v11_case("shieldsoc_research_v11", "global_mismatch")
        self.assertEqual(_required_worker_requests_for_run(spec, "SS11-08"), 40)
        self.assertEqual(_required_worker_requests_for_run(spec, None), 180)

    def test_unknown_bounded_stop_is_rejected_before_any_api_request(self):
        spec = build_research_v11_case("atlaspay_research_v11", "partial_mismatch")
        with self.assertRaisesRegex(ValueError, "stop_after_episode_id"):
            _required_worker_requests_for_run(spec, "AP11-99")

    def test_interactive_document_stage_reserves_its_follow_up_request(self):
        spec = {
            "episodes": [{
                "episode_id": "D01",
                "stages": [{"stage_id": "S1", "max_agent_rounds": 2}, {"stage_id": "S2"}],
            }],
            "heldout": [],
        }
        self.assertEqual(_required_worker_requests_for_run(spec, None), 3)

    def test_pairing_fingerprint_is_captured_before_method_metadata_diverges(self):
        base = build_research_v11_case("shieldsoc_research_v11", "global_mismatch")
        paired = _paired_task_sha256(base)
        static_spec = deepcopy(base)
        evo_spec = deepcopy(base)
        build_method_controller("static_growth_v11").configure_spec(static_spec)
        build_method_controller("trace_evo_v11").configure_spec(evo_spec)

        self.assertEqual(paired, _paired_task_sha256(base))
        self.assertNotEqual(static_spec["method_profile"], evo_spec["method_profile"])
        self.assertEqual(paired, _paired_task_sha256(build_research_v11_case("shieldsoc_research_v11", "global_mismatch")))


if __name__ == "__main__":
    unittest.main()
