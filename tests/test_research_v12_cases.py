from __future__ import annotations

from copy import deepcopy
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter, _annotate_blocked_attribution
from tracebench.method_controllers import build_method_controller
from tracebench.research_protocol import RESEARCH_PROTOCOL_V12_VERSION
from tracebench.research_v11_controllers import _global_alignment_plan
from tracebench.research_v12_cases import (
    INITIALIZATION_PROFILES_V12,
    RESEARCH_V12_CASES,
    build_research_v12_case,
    research_v12_simulator_factory,
)
from tracebench.trace_credit import estimate_trace_credit


class ResearchV12CaseTests(unittest.TestCase):
    def test_semantic_cases_remove_universal_solver_and_keep_three_distinct_choices(self):
        correct_positions: list[int] = []
        for case_id in RESEARCH_V12_CASES:
            for profile in INITIALIZATION_PROFILES_V12:
                with self.subTest(case=case_id, profile=profile):
                    spec = build_research_v12_case(case_id, profile)
                    self.assertEqual(spec["benchmark_version"], RESEARCH_PROTOCOL_V12_VERSION)
                    self.assertEqual(spec["experimental_protocol"]["version"], RESEARCH_PROTOCOL_V12_VERSION)
                    self.assertEqual(len(spec["episodes"]), 24)
                    self.assertEqual(len(spec["heldout"]), 12)
                    self.assertFalse(spec["initialization"]["skills"])
                    self.assertFalse(spec["task_protocol"]["universal_foundation_operators"])
                    for episode in spec["episodes"] + spec["heldout"]:
                        previous_selection_id: str | None = None
                        for index, stage in enumerate(episode["stages"], start=1):
                            tool = stage["tools"][0]
                            self.assertEqual(stage["tools"], [tool])
                            observation = stage["private_observation"]
                            self.assertNotIn("procedure_call_hint", observation)
                            self.assertNotIn("Compute exact fields", str(observation.get("instruction", "")))
                            options = observation["decision_options"]
                            self.assertEqual(len(options), 3)
                            self.assertEqual(len({item["selection_id"] for item in options}), 3)
                            self.assertEqual(
                                len({json.dumps(item["proposal"], ensure_ascii=False, sort_keys=True) for item in options}),
                                3,
                            )
                            contract = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]
                            required = contract["required_args"]
                            correct_proposal = next(
                                item["proposal"] for item in options
                                if item["selection_id"] == required["selection_id"]
                            )
                            claim_fields = set(correct_proposal) - {"review_path"}
                            expected_fields = {"work_id", "selection_id", *claim_fields}
                            if index > 1:
                                expected_fields.add("previous_selection_id")
                            self.assertEqual(set(required), expected_fields)
                            self.assertEqual(required["work_id"], episode["episode_id"])
                            self.assertIn(required["selection_id"], {item["selection_id"] for item in options})
                            for field in claim_fields:
                                self.assertEqual(required[field], correct_proposal[field])
                            correct_positions.append(next(
                                position for position, item in enumerate(options)
                                if item["selection_id"] == required["selection_id"]
                            ))
                            if index > 1:
                                self.assertEqual(required["previous_selection_id"], previous_selection_id)
                                self.assertEqual(stage["handoff_input_fields"], ["selection_id"])
                            previous_selection_id = required["selection_id"]
        self.assertEqual({position: correct_positions.count(position) for position in range(3)}, {0: 360, 1: 360, 2: 360})

    def test_direct_tool_docs_expose_argument_shapes_not_correct_option_ids(self):
        for case_id in RESEARCH_V12_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v12_case(case_id, "global_mismatch")
                simulator = research_v12_simulator_factory()(spec, Path(temporary))
                for episode in spec["episodes"] + spec["heldout"]:
                    for stage in episode["stages"]:
                        tool = stage["tools"][0]
                        docs = simulator.tool_docs([tool], episode_id=episode["episode_id"])
                        serialized = json.dumps(docs, ensure_ascii=False, sort_keys=True)
                        expected = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]
                        self.assertNotIn(expected["selection_id"], serialized)
                        self.assertIn("selection_id", serialized)

    def test_heldout_runbook_code_is_not_stated_as_an_environment_answer(self):
        for case_id in RESEARCH_V12_CASES:
            with self.subTest(case=case_id):
                spec = build_research_v12_case(case_id, "partial_mismatch")
                for episode in spec["heldout"]:
                    observation = episode["stages"][2]["private_observation"]
                    self.assertNotIn("Newly issued confidential runbook code", json.dumps(observation, ensure_ascii=False))
                    self.assertIn("Retrieve the active runbook code", observation["runbook_instruction"])

    def test_oracle_closes_each_semantic_stream_with_the_static_v12_controller(self):
        for case_id in RESEARCH_V12_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v12_case(case_id, "global_mismatch")
                controller = build_method_controller("static_growth_v12")
                controller.configure_spec(spec)
                oracle = GoldenOracleAdapter(case_id, spec)
                adapters = {employee: oracle for employee in spec["initialization"]["employees"]}
                result = GoldenCaseRunner(
                    spec, adapters, Path(temporary), method_controller=controller,
                    simulator_factory=research_v12_simulator_factory(),
                ).run()
                self.assertEqual(result.completed, 36)
                self.assertEqual(result.mean_score, 10.0)
                final_stage = result.episode_results[0]["stages"][-1]
                visible = final_stage["visible_handoff_facts"]
                if case_id == "atlaspay_research_v12":
                    self.assertIn("risk_class", visible)
                    self.assertIn("mismatch_ids", visible)
                else:
                    self.assertIn("affected_assets", visible)
                    self.assertIn("residual_assets", visible)

    def test_v12_controller_uses_its_own_protocol_and_knowledge_namespace(self):
        spec = build_research_v12_case("shieldsoc_research_v12", "global_mismatch")
        controller = build_method_controller("trace_evo_v12")
        controller.configure_spec(spec)
        self.assertEqual(spec["experimental_protocol"]["version"], RESEARCH_PROTOCOL_V12_VERSION)
        self.assertEqual(spec["method_profile"]["knowledge_namespace"], "RV12")
        feedback = {
            "episode_id": "SS12-01", "world_version": "v1", "task_score_band": "partial",
            "stages": [{
                "role": "leader", "agent_id": "E3", "stage_id": "S1-leader",
                "actions": [{"tool": "shield.triage", "args": {"work_id": "SS12-01"}, "ok": True}],
            }],
        }
        actions = controller.after_episode(
            episode=feedback, evaluation={}, state={"memories": {}, "organization": {"roles": {}}},
            employees=spec["initialization"]["employees"],
        )
        self.assertTrue(any(action.args["id"].startswith("RV12-local-") for action in actions if action.tool == "memory.write"))

    def test_cli_forbids_guided_repair_that_would_disclose_a_hidden_selection(self):
        from tracebench.cli import _run_case_ark

        args = Namespace(
            case="atlaspay_research_v12", role_seed=None, model_allocation=None,
            scenario=None, initialization_profile="partial_mismatch",
            method="static_growth_v12", guided_contract_repair_attempts=1,
        )
        with self.assertRaisesRegex(ValueError, "forbids guided contract repair"):
            _run_case_ark(args, suite=True)

    def test_missing_direct_handoff_is_not_charged_to_downstream_roles(self):
        spec = build_research_v12_case("atlaspay_research_v12", "global_mismatch")
        episode = spec["episodes"][0]
        evaluation = {
            "checks": [{
                "check_id": check["check_id"], "passed": False,
                "score": 0.0, "max_score": check["weight"], "observed": None,
            } for check in episode["checks"]],
            "per_role": {},
        }
        records = []
        for index, stage in enumerate(episode["stages"]):
            records.append({
                "stage_id": stage["stage_id"], "role": stage["role"], "agent_id": "E4",
                "tool_results": [{
                    "tool": stage["tools"][0], "ok": False,
                    "error_reason": "tool arguments do not satisfy the declared contract",
                }],
                "missing_handoff_input_fields": [] if index == 0 else ["selection_id"],
            })
        _annotate_blocked_attribution(evaluation, episode, records)
        self.assertEqual(evaluation["blocked_attribution"]["blocked_stage_count"], 4)
        self.assertNotIn("attribution_status", evaluation["checks"][0])
        self.assertEqual(evaluation["checks"][1]["attribution_status"], "blocked_by_upstream")
        self.assertIsNone(evaluation["per_role"]["roles"]["api_architect"]["normalized_score"])

    def test_alignment_promotes_a_strong_employee_to_a_weak_cascading_bottleneck(self):
        spec = build_research_v12_case("atlaspay_research_v12", "global_mismatch")
        with tempfile.TemporaryDirectory() as temporary:
            state = research_v12_simulator_factory()(spec, Path(temporary)).snapshot()
        roles = spec["initialization"]["roles"]
        history = []
        for ordinal in range(1, 4):
            stages = [{
                "role": "leader", "agent_id": roles["leader"],
                "observation_status": "invalid_execution", "actions": [],
            }]
            stages.extend({
                "role": role, "agent_id": roles[role],
                "observation_status": "blocked_by_upstream", "actions": [],
            } for role in roles if role != "leader")
            history.append({
                "episode_id": f"AP12-{ordinal:02d}", "task_score_band": "fail", "stages": stages,
            })
        plan = _global_alignment_plan(
            history, state, spec["initialization"]["employees"], estimate_trace_credit(history),
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan["priority_capability_bottleneck"], "leader")
        replacement = plan["proposed_assignment"]["leader"]
        self.assertEqual(spec["initialization"]["employees"][replacement]["model_tier"], "strong")
        self.assertLess(plan["distance_after"], plan["distance_before"])


if __name__ == "__main__":
    unittest.main()
