from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter
from tracebench.method_controllers import build_method_controller
from tracebench.research_v11_controllers import _global_alignment_plan
from tracebench.research_v11_cases import (
    INITIALIZATION_PROFILES_V11,
    RESEARCH_V11_CASES,
    build_research_v11_case,
    research_v11_simulator_factory,
)
from tracebench.research_protocol import RESEARCH_PROTOCOL_V11_VERSION
from tracebench.trace_credit import estimate_trace_credit


class ResearchV11CaseTests(unittest.TestCase):
    def test_calibration_configuration_matches_executable_specs(self):
        config_path = Path(__file__).parents[1] / "configs" / "research_v1_1" / "preregistration.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["protocol_version"], RESEARCH_PROTOCOL_V11_VERSION)
        self.assertEqual(
            config["status"],
            "v1_1_interface_passed_task_discrimination_failed_v1_2_redesign_required",
        )
        self.assertEqual(config["stage_a"]["status"], "blocked_pending_v1_2_task_discrimination_preflight")
        self.assertEqual(config["stage_a"]["methods"], ["static_growth_v11", "trace_evo_v11"])
        self.assertEqual(config["stage_a"]["paired_runs"], 12)
        self.assertEqual(config["stage_a"]["worker_calls_without_retries"], 2160)
        self.assertEqual(config["case_matrix"]["worker_calls_per_run_without_retries"], 180)
        self.assertEqual(config["initialization_invariants"]["only_variable"], "employee_to_role_mapping")
        self.assertTrue(config["initialization_invariants"]["leader_has_no_special_priority"])
        self.assertEqual(
            config["dynamic_method_contract"]["final_review_rule"],
            "R4 cannot start a trial because it has no remaining growth validation budget",
        )
        for key, expected in config["current_spec_sha256"].items():
            case_id, profile = key.split(":", 1)
            payload = json.dumps(
                build_research_v11_case(case_id, profile), ensure_ascii=False,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected)

    def test_two_cases_have_independent_business_kernels(self):
        atlas = build_research_v11_case("atlaspay_research_v11", "partial_mismatch")
        shield = build_research_v11_case("shieldsoc_research_v11", "partial_mismatch")

        self.assertEqual(atlas["benchmark_version"], RESEARCH_PROTOCOL_V11_VERSION)
        self.assertEqual(shield["benchmark_version"], RESEARCH_PROTOCOL_V11_VERSION)
        self.assertEqual({item["task_kernel"] for item in atlas["episodes"] + atlas["heldout"]}, {"release_migration"})
        self.assertEqual({item["task_kernel"] for item in shield["episodes"] + shield["heldout"]}, {"incident_graph"})

        atlas_tools = set(atlas["tool_contracts"])
        shield_tools = set(shield["tool_contracts"])
        self.assertTrue(atlas_tools)
        self.assertTrue(shield_tools)
        self.assertFalse(atlas_tools & shield_tools)

        atlas_observation = atlas["episodes"][0]["stages"][0]["private_observation"]
        shield_observation = shield["episodes"][0]["stages"][0]["private_observation"]
        self.assertIn("signals", atlas_observation)
        self.assertNotIn("asset_signals", atlas_observation)
        self.assertIn("asset_signals", shield_observation)
        self.assertNotIn("signals", shield_observation)

    def test_profiles_change_only_employee_to_role_mapping(self):
        for case_id in RESEARCH_V11_CASES:
            with self.subTest(case=case_id):
                specs = {
                    profile: build_research_v11_case(case_id, profile)
                    for profile in INITIALIZATION_PROFILES_V11
                }
                reference = specs["global_fit"]
                reference_roles = reference["initialization"]["roles"]

                for profile, spec in specs.items():
                    self.assertEqual(len(spec["episodes"]), 24)
                    self.assertEqual(len(spec["heldout"]), 12)
                    self.assertTrue(all(len(item["stages"]) == 5 for item in spec["episodes"] + spec["heldout"]))
                    self.assertEqual(spec["initialization"]["employees"], reference["initialization"]["employees"])
                    self.assertEqual(spec["initialization"]["memories"], reference["initialization"]["memories"])
                    self.assertEqual(spec["initialization"]["skills"], reference["initialization"]["skills"])
                    self.assertEqual(spec["initialization"]["documents"], reference["initialization"]["documents"])
                    self.assertEqual(spec["initialization"]["communication"], reference["initialization"]["communication"])
                    self.assertEqual(spec["initialization"]["permissions"], reference["initialization"]["permissions"])
                    self.assertEqual(spec["initial_state"], reference["initial_state"])
                    self.assertEqual(spec["role_cards"], reference["role_cards"])
                    self.assertEqual(spec["tool_contracts"], reference["tool_contracts"])
                    self.assertEqual(spec["episodes"], reference["episodes"])
                    self.assertEqual(spec["heldout"], reference["heldout"])

                    roles = spec["initialization"]["roles"]
                    audit = spec["initialization"]["initial_match_audit"]
                    self.assertEqual(set(roles), set(reference_roles))
                    self.assertEqual(sorted(roles.values()), ["E1", "E2", "E3", "E4", "E5"])
                    changed = sum(roles[role] != reference_roles[role] for role in reference_roles)
                    expected = {"global_fit": 0, "partial_mismatch": 3, "global_mismatch": 5}[profile]
                    self.assertEqual(changed, expected)
                    self.assertEqual(audit["changed_roles_from_global_fit"], expected)
                    self.assertFalse(audit["leader_priority"])
                    self.assertEqual(set(audit["role_weights"].values()), {1.0})
                    self.assertTrue(all(
                        "structural_criticality" not in requirement
                        for requirement in spec["initial_state"]["role_requirements"].values()
                    ))
                    self.assertTrue(all(
                        card["generic_leader_bonus"] is False
                        for card in spec["role_cards"].values()
                    ))

    def test_global_fit_initializations_cover_both_strong_and_weak_leader_profiles(self):
        tiers = []
        for case_id in RESEARCH_V11_CASES:
            spec = build_research_v11_case(case_id, "global_fit")
            leader = spec["initialization"]["roles"]["leader"]
            tiers.append(spec["initialization"]["employees"][leader]["model_tier"])
        self.assertIn("strong", tiers)
        self.assertIn("weak", tiers)

    def test_frozen_work_does_not_expose_current_runbook_code_in_private_observation(self):
        runbooks = {
            "atlaspay_research_v11": ("AP-SABLE-17", "AP-IRIS-42", "AP-ONYX-63"),
            "shieldsoc_research_v11": ("SOC-CEDAR-19", "SOC-LANTERN-47", "SOC-QUARTZ-71"),
        }
        for case_id, codes in runbooks.items():
            with self.subTest(case=case_id):
                spec = build_research_v11_case(case_id, "partial_mismatch")
                for episode in spec["heldout"]:
                    stage_three = episode["stages"][2]["private_observation"]
                    serialized = json.dumps(
                        [stage["private_observation"] for stage in episode["stages"]],
                        ensure_ascii=False, sort_keys=True,
                    )
                    self.assertTrue(episode["heldout"])
                    self.assertEqual(episode["data_class"], "frozen-real-work")
                    self.assertNotIn("Newly issued confidential runbook code", serialized)
                    self.assertNotIn("current_runbook", stage_three["procedure_call_hint"]["fixed_inputs"])
                    for code in codes:
                        self.assertNotIn(code, serialized)

    def test_worker_tool_docs_expose_shapes_not_episode_gold_values(self):
        for case_id in RESEARCH_V11_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v11_case(case_id, "partial_mismatch")
                episode = spec["episodes"][0]
                stage = episode["stages"][0]
                tool = stage["tools"][0]
                required = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]
                simulator = research_v11_simulator_factory()(spec, Path(temporary))
                docs = simulator.tool_docs([tool], episode_id=episode["episode_id"])
                serialized = json.dumps(docs, ensure_ascii=False, sort_keys=True)
                self.assertEqual(set(docs[tool]["input_schema"]["required"]), set(required))
                for value in required.values():
                    if isinstance(value, str) and len(value) >= 4:
                        self.assertNotIn(value, serialized)

    def test_success_only_history_does_not_trigger_ungrounded_organization_change(self):
        for case_id in RESEARCH_V11_CASES:
            with self.subTest(case=case_id, profile="global_fit"), tempfile.TemporaryDirectory() as temporary:
                metrics = self._oracle_run(case_id, "global_fit", Path(temporary))
                self.assertEqual(metrics["growth_mean_score"], 10.0)
                self.assertEqual(metrics["heldout_mean_score"], 10.0)
                self.assertEqual(metrics["organization"]["change_cost"], 0)
                decisions = metrics["method_diagnostics"]["decisions"]
                self.assertFalse(any(item.get("action") == "trial_assign" for item in decisions))

            with self.subTest(case=case_id, profile="global_mismatch"), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v11_case(case_id, "global_mismatch")
                metrics = self._oracle_run(case_id, "global_mismatch", Path(temporary), spec=spec)
                self.assertEqual(metrics["growth_mean_score"], 10.0)
                self.assertEqual(metrics["heldout_mean_score"], 10.0)
                self.assertTrue(metrics["execution_validity"]["valid_for_comparison"])
                self.assertEqual(metrics["organization"]["change_cost"], 0)
                decisions = metrics["method_diagnostics"]["decisions"]
                trials = [item for item in decisions if item.get("action") == "trial_assign"]
                self.assertFalse(trials)
                self.assertIsNone(metrics["method_diagnostics"]["active_trial"])

    def test_public_failure_evidence_enables_a_safe_bounded_capability_trial(self):
        spec = build_research_v11_case("shieldsoc_research_v11", "global_mismatch")
        with tempfile.TemporaryDirectory() as temporary:
            state = research_v11_simulator_factory()(spec, Path(temporary)).snapshot()
        roles = spec["initialization"]["roles"]
        history = [{
            "episode_id": "SS11-01", "task_score_band": "fail",
            "stages": [
                {"role": "leader", "agent_id": roles["leader"], "observation_status": "observed", "actions": [{"ok": True}]},
                {"role": "forensic_analyst", "agent_id": roles["forensic_analyst"], "observation_status": "invalid_execution", "actions": []},
                {"role": "containment_engineer", "agent_id": roles["containment_engineer"], "observation_status": "blocked_by_upstream", "actions": []},
                {"role": "recovery_operator", "agent_id": roles["recovery_operator"], "observation_status": "blocked_by_upstream", "actions": []},
                {"role": "compliance_reviewer", "agent_id": roles["compliance_reviewer"], "observation_status": "blocked_by_upstream", "actions": []},
            ],
        }]
        plan = _global_alignment_plan(history, state, spec["initialization"]["employees"], estimate_trace_credit(history))
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertIn(len(plan["changed_roles"]), {2, 3})
        self.assertIn("forensic_analyst", plan["changed_roles"])
        self.assertIn("forensic_analyst", plan["observed_problem_roles"])
        self.assertIn(plan["proposed_assignment"]["forensic_analyst"], {"E1", "E2"})
        if "recovery_operator" in plan["protected_roles"]:
            self.assertGreaterEqual(plan["per_role_objective_delta"].get("recovery_operator", 0.0), -0.10)

    def test_capability_trial_commits_only_after_two_direct_public_observations(self):
        spec = build_research_v11_case("shieldsoc_research_v11", "global_mismatch")
        controller = build_method_controller("trace_evo_v11")
        controller.configure_spec(spec)
        with tempfile.TemporaryDirectory() as temporary:
            state = research_v11_simulator_factory()(spec, Path(temporary)).snapshot()
        roles = spec["initialization"]["roles"]
        history = [{
            "episode_id": "SS11-01", "task_score_band": "fail",
            "stages": [
                {"role": "leader", "agent_id": roles["leader"], "observation_status": "observed", "actions": [{"ok": True}]},
                {"role": "forensic_analyst", "agent_id": roles["forensic_analyst"], "observation_status": "invalid_execution", "actions": []},
                {"role": "containment_engineer", "agent_id": roles["containment_engineer"], "observation_status": "blocked_by_upstream", "actions": []},
                {"role": "recovery_operator", "agent_id": roles["recovery_operator"], "observation_status": "blocked_by_upstream", "actions": []},
                {"role": "compliance_reviewer", "agent_id": roles["compliance_reviewer"], "observation_status": "blocked_by_upstream", "actions": []},
            ],
        }]
        review_actions = controller.review(
            review_window="R1", history=history, state=state, employees=spec["initialization"]["employees"],
        )
        self.assertTrue(any(action.tool == "organization.assign" for action in review_actions))
        trial = controller.diagnostics()["active_trial"]
        self.assertIsNotNone(trial)
        assert trial is not None

        def successful_feedback(episode_id: str) -> dict:
            return {
                "episode_id": episode_id, "world_version": "v1", "task_score_band": "pass", "public_goal": "synthetic public task",
                "stages": [
                    {"role": role, "agent_id": trial["proposed_assignment"][role], "observation_status": "observed", "actions": [{"ok": True}]}
                    for role in trial["changed_roles"]
                ],
            }

        controller.after_episode(
            episode=successful_feedback("SS11-02"), evaluation={}, state=state,
            employees=spec["initialization"]["employees"],
        )
        self.assertIsNotNone(controller.diagnostics()["active_trial"])
        actions = controller.after_episode(
            episode=successful_feedback("SS11-03"), evaluation={}, state=state,
            employees=spec["initialization"]["employees"],
        )
        self.assertTrue(any(action.tool == "organization.keep" for action in actions))
        decisions = controller.diagnostics()["decisions"]
        commit = next(item for item in reversed(decisions) if item.get("action") == "commit")
        self.assertTrue(all(len(item["observations"]) == 2 for item in commit["per_role"].values()))
        self.assertFalse(commit["validation"]["high_impact_regressions"])

    @staticmethod
    def _oracle_run(
        case_id: str, profile: str, output: Path, *, spec: dict | None = None,
    ) -> dict:
        spec = deepcopy(spec) if spec is not None else build_research_v11_case(case_id, profile)
        controller = build_method_controller("trace_evo_v11")
        controller.configure_spec(spec)
        adapters = {
            employee: GoldenOracleAdapter(case_id, spec)
            for employee in spec["initialization"]["employees"]
        }
        result = GoldenCaseRunner(
            spec,
            adapters,
            output,
            simulator_factory=research_v11_simulator_factory(),
            method_controller=controller,
            organization_updates_enabled=True,
        ).run()
        if result.completed != 36:
            raise AssertionError(f"expected 36 completed tasks, got {result.completed}")
        return json.loads((output / "metrics.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
