from __future__ import annotations

from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from tracebench.golden_runner import (
    GoldenCaseRunner, GoldenOracleAdapter, _contract_argument_diagnostics,
)
from tracebench.method_controllers import build_method_controller
from tracebench.research_cases import build_research_case, research_simulator_factory
from tracebench.research_oracles import ResearchMechanismGateAdapter
from tracebench.rke import RKE_TOOL_DESCRIPTIONS


METHODS = (
    "static_local_growth_v1", "shared_workflow_memory_v1",
    "skill_library_transfer_v1", "capability_only_role_alignment_v1",
    "trace_evo_v1",
)


class ResearchCaseTests(unittest.TestCase):
    def test_preregistration_matches_executable_matrix(self):
        config_path = Path(__file__).parents[1] / "configs" / "research_v1" / "preregistration.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["protocol_version"], "tracebench-research-v1")
        self.assertEqual([item["id"] for item in config["confirmatory_methods"]], list(METHODS))
        self.assertEqual(config["planned_cells"]["total_runs"], 30)
        self.assertEqual(config["planned_cells"]["total_worker_calls_without_retries"], 5400)
        for key, expected in config["frozen_spec_sha256"].items():
            case_id, profile = key.split(":", 1)
            payload = json.dumps(
                build_research_case(case_id, profile), ensure_ascii=False,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected)

    def test_both_cases_have_24_plus_12_real_business_tasks(self):
        for case_id in ("atlaspay_research_v1", "shieldsoc_research_v1"):
            with self.subTest(case=case_id):
                spec = build_research_case(case_id, "aligned")
                self.assertEqual(len(spec["episodes"]), 24)
                self.assertEqual(len(spec["heldout"]), 12)
                self.assertTrue(all(item["data_class"] == "frozen-real-work" for item in spec["heldout"]))
                self.assertTrue(all(len(item["stages"]) == 5 for item in spec["episodes"] + spec["heldout"]))
                for episode in spec["heldout"]:
                    observation = json.dumps(episode["stages"][2]["private_observation"], ensure_ascii=False)
                    self.assertNotIn("AP-IRIS-42", observation)
                    self.assertNotIn("AP-ONYX-63", observation)
                    self.assertNotIn("SOC-LANTERN-47", observation)
                    self.assertNotIn("SOC-QUARTZ-71", observation)

    def test_all_methods_receive_identical_business_tools(self):
        exposed = {}
        for method in METHODS:
            spec = build_research_case("atlaspay_research_v1", "partial_mismatch")
            controller = build_method_controller(method)
            controller.configure_spec(spec)
            tools = {
                tool for episode in spec["episodes"] + spec["heldout"]
                for stage in episode["stages"] for tool in stage["tools"]
            }
            self.assertFalse(tools & set(RKE_TOOL_DESCRIPTIONS))
            exposed[method] = tools
        self.assertEqual(len({frozenset(value) for value in exposed.values()}), 1)

    def test_episode_specific_contracts_are_hard_business_state_gates(self):
        spec = build_research_case("atlaspay_research_v1", "aligned")
        episode = spec["episodes"][0]
        stage = episode["stages"][0]
        actor = spec["initialization"]["roles"][stage["role"]]
        with tempfile.TemporaryDirectory() as temporary:
            simulator = research_simulator_factory()(spec, Path(temporary))
            with self.assertRaisesRegex(ValueError, "arguments do not satisfy"):
                simulator.execute(
                    "atlas.assess", {"case_ref": "guess"},
                    actor=actor, episode_id=episode["episode_id"],
                )

    def test_worker_tool_docs_expose_interface_without_gold_values(self):
        spec = build_research_case("atlaspay_research_v1", "aligned")
        episode = spec["episodes"][0]
        with tempfile.TemporaryDirectory() as temporary:
            simulator = research_simulator_factory()(spec, Path(temporary))
            docs = simulator.tool_docs(
                ["atlas.assess"], episode_id=episode["episode_id"],
            )
        schema = docs["atlas.assess"]["input_schema"]
        self.assertEqual(
            set(schema["required"]),
            {"case_ref", "evidence_digest", "policy_epoch", "risk_class"},
        )
        serialized = json.dumps(docs, ensure_ascii=False)
        self.assertNotIn("APRV1-D334", serialized)
        self.assertNotIn('"guarded"', serialized)

    def test_retrieval_filters_stale_memory_workflow_and_skill(self):
        controller = build_method_controller("trace_evo_v1")
        state = {"world_version": "v3", "_retrieval_world_versions": ["v3", "v2"]}
        knowledge = {
            "memories": {
                "RV1-local-old": {"world_version": "v1"},
                "RV1-local-compat": {"world_version": "v2"},
                "RV1-local-current": {"world_version": "v3"},
                "RV1-evo-workflow-old": {"world_version": "v1"},
                "RV1-evo-workflow-current": {"world_version": "v2"},
            },
            "skills": {
                "RV1-skill-old": {"world_version": "v1", "status": "operational"},
                "RV1-skill-current": {"world_version": "v2", "status": "operational"},
            },
        }
        selected = controller.select_knowledge(
            agent_id="E1", role="leader", state=state, knowledge=knowledge,
        )
        self.assertNotIn("RV1-local-old", selected["memories"])
        self.assertNotIn("RV1-evo-workflow-old", selected["memories"])
        self.assertNotIn("RV1-skill-old", selected["skills"])
        self.assertIn("RV1-local-compat", selected["memories"])
        self.assertIn("RV1-local-current", selected["memories"])
        self.assertIn("RV1-evo-workflow-current", selected["memories"])
        self.assertIn("RV1-skill-current", selected["skills"])

    def test_guided_repair_falls_back_from_stale_skill_to_business_tool(self):
        spec = build_research_case("atlaspay_research_v1", "aligned")
        episode = spec["episodes"][8]
        expected = spec["tool_contracts"]["atlas.plan"]["episode_variants"][episode["episode_id"]]["required_args"]
        action = {
            "tool": "procedure.invoke",
            "args_json": json.dumps({
                "skill_id": "old-v1-skill", "tool": "atlas.plan",
                "args": {**expected, "plan_token": "stale-token"},
            }),
        }
        diagnostics = _contract_argument_diagnostics(
            spec, episode["episode_id"], [action], [{"ok": False}],
        )
        self.assertEqual(diagnostics[0]["tool"], "atlas.plan")
        self.assertEqual(diagnostics[0]["rejected_tool"], "procedure.invoke")
        self.assertEqual(diagnostics[0]["required_args"], expected)

    def test_oracle_closes_both_cases_and_strict_scorecard(self):
        for case_id in ("atlaspay_research_v1", "shieldsoc_research_v1"):
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_case(case_id, "aligned")
                controller = build_method_controller("trace_evo_v1")
                controller.configure_spec(spec)
                adapters = {
                    employee: GoldenOracleAdapter(case_id, spec)
                    for employee in spec["initialization"]["employees"]
                }
                result = GoldenCaseRunner(
                    spec, adapters, Path(temporary),
                    simulator_factory=research_simulator_factory(),
                    method_controller=controller,
                    organization_updates_enabled=True,
                ).run()
                metrics = json.loads((Path(temporary) / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(result.completed, 36)
                self.assertEqual(result.mean_score, 10.0)
                self.assertEqual(metrics["scorecard"]["primary_result"]["name"], "heldout_chain_robust_score_v0.3")
                self.assertEqual(metrics["call_accounting"]["worker_calls"], 180)
                self.assertEqual(metrics["call_accounting"]["worker_successful_responses"], 180)

    def test_trial_commit_is_not_misclassified_as_communication_repair(self):
        controller = build_method_controller("trace_evo_v1")
        controller._active_trial = {
            "role": "leader", "incumbent": "E1", "candidate": "E2",
            "started_after": 0, "baseline": 0.5, "resources": {},
        }
        history = [
            {
                "episode_id": f"T{index:02d}", "task_score_band": "pass",
                "stages": [{
                    "stage_id": "S1", "role": "leader", "agent_id": "E2",
                    "actions": [{"tool": "work.execute", "args": {}, "ok": True}],
                    "stage_execution_valid": True, "visible_artifact_ids": [],
                    "knowledge_context": {},
                }],
            }
            for index in (1, 2)
        ]
        state = {
            "organization": {"leader": "E2", "roles": {"leader": "E2", "operator": "E1"}},
            "role_requirements": {
                "leader": {"capability_demand": 0.7},
                "operator": {"capability_demand": 1.2},
            },
            "communication": {"edges": [], "reviewers": {}},
            "memories": {}, "skills": {},
        }
        employees = {"E1": {"model_tier": "strong"}, "E2": {"model_tier": "weak"}}
        actions = controller.review(
            review_window="R2", history=history, state=state, employees=employees,
        )
        reasons = [action.reason for action in actions]
        self.assertTrue(any("COMMIT" in reason for reason in reasons))
        self.assertFalse(any("DEFER" in reason for reason in reasons))

    def test_mechanism_gates_separate_knowledge_role_and_communication_effects(self):
        aligned = {
            method: self._gate_run(method, "aligned")
            for method in METHODS
        }
        self.assertEqual(aligned["static_local_growth_v1"]["heldout_mean_score"], 10.0)
        self.assertEqual(aligned["shared_workflow_memory_v1"]["heldout_mean_score"], 10.0)
        self.assertEqual(aligned["skill_library_transfer_v1"]["heldout_mean_score"], 10.0)
        self.assertEqual(aligned["trace_evo_v1"]["heldout_mean_score"], 10.0)

        capability = self._gate_run("capability_only_role_alignment_v1", "partial_mismatch")
        evo = self._gate_run("trace_evo_v1", "partial_mismatch")
        self.assertGreater(capability["organization"]["change_cost"], 0)
        self.assertEqual(capability["heldout_mean_score"], 4.0)
        self.assertEqual(evo["heldout_mean_score"], 10.0)
        self.assertGreater(evo["organization"]["change_cost"], 0)

    @staticmethod
    def _gate_run(method: str, profile: str) -> dict:
        spec = build_research_case("atlaspay_research_v1", profile)
        controller = build_method_controller(method)
        controller.configure_spec(spec)
        adapters = {
            employee: ResearchMechanismGateAdapter(spec)
            for employee in spec["initialization"]["employees"]
        }
        with tempfile.TemporaryDirectory() as temporary:
            GoldenCaseRunner(
                spec, adapters, Path(temporary),
                simulator_factory=research_simulator_factory(),
                method_controller=controller,
                organization_updates_enabled=controller.organization_changes,
            ).run()
            return json.loads((Path(temporary) / "metrics.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
