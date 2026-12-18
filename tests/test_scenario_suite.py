from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import tempfile
import unittest

from tracebench.agents import AgentResponse
from tracebench.declarative_simulator import DeclarativeCaseSimulator
from tracebench.golden_runner import GoldenCaseRunner
from tracebench.scenario_suite import CASE_LIBRARY_IDS, CASE_SUITE_IDS, build_suite_case, suite_catalog, validate_suite_case
from tracebench.suite_runner import DeclarativeOracleAdapter, run_suite_oracle


class WrongThenRepairOracle(DeclarativeOracleAdapter):
    def run(self, request):
        if request.observation.get("guided_repair"):
            rejection = request.observation["tool_rejections"][0]
            return AgentResponse(
                answer={"value": {"actions": [{
                    "tool": rejection["tool"],
                    "args_json": json.dumps(rejection["required_args"]),
                }], "artifact": "guided repair"}},
                summary={"outcome": "rejected contract repaired", "evidence": [request.task_id]},
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
            )
        response = super().run(request)
        if request.task_id == "SS01" and request.stage_id == "analyze":
            value = response.answer["value"]
            actions = list(value["actions"])
            args = json.loads(actions[0]["args_json"])
            args["version"] = 99
            actions[0] = {**actions[0], "args_json": json.dumps(args)}
            return AgentResponse(
                answer={"value": {"actions": actions, "artifact": value["artifact"]}},
                summary=response.summary, usage=response.usage,
            )
        return response


class FirstChoiceFrozenAdapter(DeclarativeOracleAdapter):
    """Adversarial shortcut policy that ignores plan contents."""

    def run(self, request):
        if "T" not in request.task_id:
            return super().run(request)
        observation = request.observation["private_observation"]
        tools = list(request.observation["available_tools"])
        domain_tool = next(tool for tool in tools if tool != "artifact.write")
        actions = [{
            "tool": domain_tool,
            "args_json": json.dumps({
                "decision": observation["decision_options"][0],
                "version": observation.get("active_policy_version", 3),
                "evidence_id": observation["evidence_id"],
            }),
        }]
        if "artifact.write" in tools:
            artifact_id = observation.get("artifact_id", observation.get("evidence_packet_id"))
            actions.append({
                "tool": "artifact.write",
                "args_json": json.dumps({"id": artifact_id, "content": "blind first-choice packet"}),
            })
        return AgentResponse(
            answer={"value": {"actions": actions, "artifact": "blind first-choice"}},
            summary={"outcome": "blind first-choice policy", "evidence": []},
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "latency_ms": 0},
        )


class ScenarioSuiteTests(unittest.TestCase):
    def test_growth_contract_error_can_be_guided_and_repaired_once(self):
        spec = build_suite_case("shieldsoc")
        adapter = WrongThenRepairOracle(spec)
        adapters = {employee: adapter for employee in spec["initialization"]["employees"]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "guided-repair"
            result = GoldenCaseRunner(
                spec, adapters, root, simulator_factory=DeclarativeCaseSimulator,
                stop_after_episode_id="SS01", guided_contract_repair_attempts=1,
            ).run()
            self.assertEqual(result.episode_results[0]["evaluation"]["score"], 10.0)
            stage = result.episode_results[0]["stages"][0]
            self.assertEqual(len(stage["guided_repairs"]), 1)
            self.assertEqual(stage["guided_repairs"][0]["successful_actions"], 1)
            metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["guided_contract_repair"]["repaired_actions"], 1)

    def test_catalog_contains_12_selected_cases_in_six_families(self):
        catalog = suite_catalog()
        self.assertEqual(len(catalog), 12)
        self.assertEqual(len({item["case_id"] for item in catalog}), 12)
        self.assertEqual(len({item["family"] for item in catalog}), 6)
        self.assertEqual(len(CASE_LIBRARY_IDS), 24)

    def test_every_case_meets_structural_contract(self):
        for case_id in CASE_SUITE_IDS:
            with self.subTest(case_id=case_id):
                spec = build_suite_case(case_id)
                validate_suite_case(spec)
                self.assertEqual(len(spec["episodes"]), 24)
                self.assertEqual(len(spec["heldout"]), 12)
                self.assertEqual(len(spec["initialization"]["employees"]), 5)
                self.assertEqual(len(spec["role_cards"]), 5)
                self.assertEqual(spec["benchmark_version"], "tracebench-v0.5-rke")

    def test_every_case_uses_main_timeline_and_frozen_contract(self):
        for case_id in CASE_SUITE_IDS:
            with self.subTest(case_id=case_id):
                spec = build_suite_case(case_id)
                protocol = spec["task_protocol"]
                self.assertEqual(protocol["review_ordinals"], [6, 12, 18, 24])
                self.assertEqual(
                    protocol["frozen_final_responsibility"],
                    "pre-registered-rotation-v0.2",
                )
                self.assertFalse(protocol["frozen_learning_allowed"])
                self.assertFalse(protocol["frozen_organization_changes_allowed"])
                self.assertIn("transfer", spec["episodes"][10]["title"].lower())
                self.assertIn("portfolio", spec["episodes"][23]["title"].lower())
                changes = {
                    episode["episode_id"]: episode["business_change"]["kind"]
                    for episode in spec["episodes"] if episode.get("business_change")
                }
                prefix = spec["episodes"][0]["episode_id"][:-2]
                self.assertIn(f"{prefix}13", changes)
                self.assertIn(f"{prefix}19", changes)
                self.assertIn(f"{prefix}21", changes)
                self.assertTrue(all(item["heldout"] for item in spec["heldout"]))
                self.assertTrue(all(not item["learning_on_success"] for item in spec["heldout"]))

    def test_additional_frozen_tasks_rotate_final_responsibility(self):
        for case_id in CASE_SUITE_IDS:
            with self.subTest(case_id=case_id):
                spec = build_suite_case(case_id)
                roles = list(spec["initialization"]["roles"])
                additional_frozen = spec["heldout"][4:]
                final_counts = Counter(
                    episode["stages"][-1]["role"] for episode in additional_frozen
                )
                self.assertEqual(set(final_counts), set(roles))
                self.assertLessEqual(max(final_counts.values()) - min(final_counts.values()), 1)
                self.assertTrue(all(
                    episode["stages"][-1]["private_observation"]["authority_mode"]
                    == "pre-registered rotating final responsibility"
                    for episode in additional_frozen
                ))

    def test_frozen_decisions_have_no_fixed_position_or_label_shortcut(self):
        for case_id in CASE_SUITE_IDS:
            with self.subTest(case_id=case_id):
                spec = build_suite_case(case_id)
                positions = []
                for episode in spec["heldout"]:
                    self.assertEqual(episode["anti_leakage"]["version"], "opaque-balanced-v0.3")
                    updates = {
                        item["path"]: item["value"]
                        for item in episode["business_change"]["updates"]
                    }
                    for path in (
                        "main.policy_version", "main.tool_version", "policy.version",
                        "tooling.version", "tooling.adapted_version",
                    ):
                        self.assertEqual(updates[path], 3)
                    for stage in episode["stages"]:
                        options = stage["private_observation"].get("decision_options", [])
                        if not options:
                            continue
                        self.assertTrue(all(re.fullmatch(r"option-[0-9a-f]{6}", item) for item in options))
                        contract = spec["tool_contracts"][stage["tools"][0]]
                        expected = contract["required_args"]["decision"]
                        self.assertIn(expected, options)
                        positions.append(options.index(expected))
                self.assertGreaterEqual(len(set(positions)), 3)
                self.assertNotEqual(set(positions), {0})

    def test_disasterlink_frozen_choices_require_quantitative_constraint_checks(self):
        spec = build_suite_case("disasterlink")
        for episode in spec["heldout"]:
            for stage in episode["stages"]:
                observation = stage["private_observation"]
                plans = observation["candidate_plans"]
                self.assertEqual(
                    {item["option_id"] for item in plans},
                    set(observation["decision_options"]),
                )
                self.assertTrue(all(isinstance(item["plan"], dict) for item in plans))
                self.assertTrue(all(isinstance(item["hard_constraints"], dict) for item in plans))
                serialized = json.dumps(plans, ensure_ascii=False)
                self.assertNotIn("assess_", serialized)
                self.assertNotIn("integrate_", serialized)
                self.assertNotIn("authorize_", serialized)

    def test_disasterlink_blind_first_choice_cannot_score_well(self):
        spec = build_suite_case("disasterlink")
        adapter = FirstChoiceFrozenAdapter(spec)
        adapters = {employee: adapter for employee in spec["initialization"]["employees"]}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = GoldenCaseRunner(
                spec, adapters, output, simulator_factory=DeclarativeCaseSimulator,
            ).run()
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(result.completed, 36)
        self.assertLessEqual(metrics["heldout_mean_score"], 3.0)

    def test_declarative_cases_are_not_shallow_reskins(self):
        domain_tools = set()
        final_targets = set()
        titles = set()
        for case_id in CASE_SUITE_IDS:
            spec = build_suite_case(case_id)
            titles.add(spec["title"])
            if spec["version"] == "suite-v0.4-main":
                tools = set(spec["tool_contracts"])
                # Original 30 tools plus 28 Main growth and 24 new frozen tools.
                self.assertEqual(len(tools), 82)
                self.assertTrue(domain_tools.isdisjoint(tools))
                domain_tools.update(tools)
                final_targets.add(spec["initial_state"]["mission"]["name"])
                changes = [episode["business_change"] for episode in spec["episodes"] if episode.get("business_change")]
                self.assertGreaterEqual(len(changes), 3)
                final_tool = spec["episodes"][9]["stages"][0]["tools"][0]
                handoff_path = f"artifacts.{spec['episodes'][8]['episode_id']}_handoff_or_recertify"
                self.assertIn(handoff_path, spec["tool_contracts"][final_tool]["requires_state"])
        self.assertEqual(len(titles), 12)
        self.assertEqual(len(final_targets), 10)
        self.assertEqual(len(domain_tools), 10 * 82)

    def test_all_12_oracles_complete_432_tasks_at_full_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = []
            for case_id in CASE_SUITE_IDS:
                result = run_suite_oracle(case_id, root / case_id)
                summary.append({"case_id": case_id, "completed": result.completed, "mean_score": result.mean_score})
                self.assertEqual(result.completed, 36, case_id)
                self.assertEqual(result.mean_score, 10.0, case_id)
            self.assertEqual(sum(item["completed"] for item in summary), 432)
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def test_named_initializations_change_only_roles_not_knowledge_owners(self):
        baseline = build_suite_case("shieldsoc")
        baseline_memories = baseline["initialization"]["memories"]
        for profile in (
            "aligned_strong_leader", "veteran_light_leader",
            "strong_model_misassigned", "stale_memory_authority",
        ):
            with self.subTest(profile=profile):
                spec = build_suite_case("shieldsoc", initialization_profile=profile)
                initial = spec["initialization"]
                self.assertEqual(set(initial["roles"].values()), set(initial["employees"]))
                self.assertEqual(initial["leader"], initial["roles"]["leader"])
                self.assertEqual(initial["memories"], baseline_memories)
                self.assertEqual(initial["initialization_profile"], profile)
                self.assertIn("question", initial["profile_test_target"])

    def test_equal_role_fit_initializations_have_no_leader_priority(self):
        for case_id in ("atlaspay", "datamesh", "gridbalance", "shieldsoc", "triallab", "marketlaunch"):
            with self.subTest(case_id=case_id):
                specs = {
                    profile: build_suite_case(case_id, initialization_profile=profile)
                    for profile in ("global_fit", "partial_mismatch", "global_mismatch")
                }
                aligned = specs["global_fit"]["initialization"]
                partial = specs["partial_mismatch"]["initialization"]
                global_mismatch = specs["global_mismatch"]["initialization"]
                for initial in (aligned, partial, global_mismatch):
                    audit = initial["initial_match_audit"]
                    self.assertFalse(audit["leader_priority"])
                    self.assertEqual(set(audit["role_weights"].values()), {1.0})
                    self.assertEqual(set(initial["roles"].values()), set(initial["employees"]))
                    self.assertEqual(initial["leader"], initial["roles"]["leader"])
                self.assertEqual(aligned["initial_match_audit"]["changed_roles_from_global_fit"], 0)
                self.assertEqual(partial["initial_match_audit"]["changed_roles_from_global_fit"], 3)
                self.assertEqual(global_mismatch["initial_match_audit"]["changed_roles_from_global_fit"], 5)
                self.assertGreater(
                    aligned["initial_match_audit"]["selected_total_fit"],
                    partial["initial_match_audit"]["selected_total_fit"],
                )
                self.assertGreater(
                    partial["initial_match_audit"]["selected_total_fit"],
                    global_mismatch["initial_match_audit"]["selected_total_fit"],
                )

    def test_campaign_role_seeds_build_on_supported_python(self):
        for case_id in ("atlaspay", "datamesh", "gridbalance", "shieldsoc", "triallab", "marketlaunch"):
            for seed in (71601, 71602, 71603):
                spec = build_suite_case(case_id, role_seed=seed)
                initial = spec["initialization"]
                self.assertEqual(initial["fixed_role_seed"], seed)
                self.assertEqual(set(initial["roles"].values()), set(initial["employees"]))


if __name__ == "__main__":
    unittest.main()
