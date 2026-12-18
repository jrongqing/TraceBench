from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter, _action_schema
from tracebench.agents import AgentResponse
from tracebench.method_controllers import build_method_controller
from tracebench.research_v11_cases import build_research_v11_case, research_v11_simulator_factory
from tracebench.research_v11_programs import execute_skill_program, skill_program_for_tool


class ResearchV11ProgramTests(unittest.TestCase):
    def test_every_registered_program_matches_growth_and_frozen_business_contracts(self):
        for case_id in ("atlaspay_research_v11", "shieldsoc_research_v11"):
            with self.subTest(case=case_id):
                spec = build_research_v11_case(case_id, "partial_mismatch")
                for episode in spec["episodes"] + spec["heldout"]:
                    for stage_index, stage in enumerate(episode["stages"]):
                        tool = stage["tools"][0]
                        definition = skill_program_for_tool(tool)
                        self.assertIsNotNone(definition)
                        actual_tool, actual_args = execute_skill_program(
                            definition["program_id"],
                            self._program_inputs(spec, episode, stage_index),
                        )
                        expected = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]
                        self.assertEqual(actual_tool, tool)
                        self.assertEqual(actual_args, expected)

    def test_release_and_incident_programs_generalize_across_public_inputs(self):
        for case_id, tool, prefix, input_builder in (
            ("atlaspay_research_v11", "atlas.assess", "AP11-D", self._release_assess_inputs),
            ("shieldsoc_research_v11", "shield.triage", "SS11-F", self._incident_triage_inputs),
        ):
            with self.subTest(case=case_id):
                spec = build_research_v11_case(case_id, "partial_mismatch")
                definition = skill_program_for_tool(tool)
                self.assertIsNotNone(definition)
                first = self._expected_program_action(spec, 0, tool, input_builder(spec, 0, prefix), definition["program_id"])
                second = self._expected_program_action(spec, 1, tool, input_builder(spec, 1, prefix), definition["program_id"])
                self.assertNotEqual(first[1], second[1])

    def test_program_skill_invocation_uses_explicit_inputs_and_mutates_only_via_business_tool(self):
        spec = build_research_v11_case("atlaspay_research_v11", "partial_mismatch")
        episode = spec["episodes"][0]
        stage = episode["stages"][0]
        role = stage["role"]
        actor = spec["initialization"]["roles"][role]
        definition = skill_program_for_tool("atlas.assess")
        inputs = self._release_assess_inputs(spec, 0, "AP11-D")
        expected = spec["tool_contracts"]["atlas.assess"]["episode_variants"][episode["episode_id"]]["required_args"]

        with tempfile.TemporaryDirectory() as temporary:
            simulator = research_v11_simulator_factory()(spec, Path(temporary))
            self._create_certified_program_skill(
                simulator, "release-assess", "atlas.assess", definition, role, actor, episode["episode_id"],
            )
            result = simulator.execute(
                "procedure.invoke", {"skill_id": "release-assess", "inputs": inputs},
                actor=actor, episode_id=episode["episode_id"],
            )
            self.assertEqual(result["invoked_tool"], "atlas.assess")
            self.assertEqual(simulator.state["research_results"][episode["episode_id"]]["S1"], True)
            tool_result = result["result"]
            self.assertEqual(tool_result["tool"], "atlas.assess")
            self.assertEqual(expected, execute_skill_program(definition["program_id"], inputs)[1])

    def test_team_foundation_operator_is_visible_to_every_assigned_employee(self):
        spec = build_research_v11_case("atlaspay_research_v11", "global_mismatch")
        episode = spec["episodes"][0]
        stage = episode["stages"][0]
        actor = spec["initialization"]["roles"][stage["role"]]
        hint = stage["private_observation"]["procedure_call_hint"]

        with tempfile.TemporaryDirectory() as temporary:
            simulator = research_v11_simulator_factory()(spec, Path(temporary))
            self.assertEqual(
                simulator.agent_memories(actor)["skills"][hint["skill_id"]]["scope"], "team",
            )
            result = simulator.execute(
                "procedure.invoke", {"skill_id": hint["skill_id"], "inputs": hint["fixed_inputs"]},
                actor=actor, episode_id=episode["episode_id"],
            )
            self.assertEqual(result["invoked_tool"], "atlas.assess")
            self.assertEqual(result["invoked_args"]["evidence_digest"], "AP11-D334")
            self.assertTrue(simulator.state["research_results"][episode["episode_id"]]["S1"])

    def test_foundation_program_chain_uses_only_validated_directed_handoffs(self):
        test_case = self

        class HintAdapter:
            def run(self, request):
                hint = request.observation["private_observation"]["procedure_call_hint"]
                inputs = dict(hint["fixed_inputs"])
                test_case.assertEqual(hint["missing_handoff_input_fields"], [])
                inputs.update(hint["resolved_handoff_inputs"])
                return AgentResponse(
                    answer={"value": {"actions": [{
                        "tool": "procedure.invoke",
                        "args": {"skill_id": hint["skill_id"], "inputs": inputs},
                    }], "artifact": ""}},
                    summary={"outcome": "used validated foundation operator", "evidence": []}, usage={},
                )

        for case_id in ("atlaspay_research_v11", "shieldsoc_research_v11"):
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v11_case(case_id, "global_mismatch")
                adapters = {employee: HintAdapter() for employee in spec["initialization"]["employees"]}
                result = GoldenCaseRunner(
                    spec, adapters, Path(temporary),
                    simulator_factory=research_v11_simulator_factory(),
                    stop_after_episode_id=spec["episodes"][0]["episode_id"],
                ).run()
                record = result.episode_results[0]
                self.assertEqual(record["evaluation"]["score"], 10.0)
                self.assertTrue(all(
                    item["ok"]
                    for stage in record["stages"] for item in stage["tool_results"]
                ))
                self.assertIn("args_json", record["stages"][0]["actions"][0])
                expected_last_handoff = spec["tool_contracts"][record["stages"][-2]["tool_results"][0]["result"]["invoked_tool"]]["episode_variants"][record["episode_id"]]["required_args"]
                for key, value in expected_last_handoff.items():
                    self.assertEqual(record["stages"][-1]["visible_handoff_facts"][key], value)

    def test_worker_schema_uses_nested_argument_object(self):
        compact = _action_schema(include_artifact=False)["properties"]["value"]
        action = compact["properties"]["actions"]["items"]
        self.assertEqual(action["required"], ["tool", "args"])
        self.assertEqual(action["properties"]["args"]["type"], "object")
        self.assertNotIn("args_json", action["properties"])
        self.assertEqual(compact["required"], ["actions"])

    def test_executable_skill_cannot_supply_hidden_runbook_when_input_omits_it(self):
        spec = build_research_v11_case("atlaspay_research_v11", "partial_mismatch")
        episode = spec["heldout"][0]
        stage = episode["stages"][2]
        role = stage["role"]
        actor = spec["initialization"]["roles"][role]
        definition = skill_program_for_tool("atlas.execute")
        inputs = {
            "case_ref": "WORK-25", "plan_token": "P001-C", "risk_class": "critical",
            "signals": {"error_pressure": 31, "dependency_pressure": 21, "drift_pressure": 10},
            "ordinal": 25,
        }

        with tempfile.TemporaryDirectory() as temporary:
            simulator = research_v11_simulator_factory()(spec, Path(temporary))
            self._create_certified_program_skill(
                simulator, "release-execute", "atlas.execute", definition, role, actor,
                spec["episodes"][0]["episode_id"],
            )
            with self.assertRaisesRegex(ValueError, "current_runbook"):
                simulator.execute(
                    "procedure.invoke", {"skill_id": "release-execute", "inputs": inputs},
                    actor=actor, episode_id=episode["episode_id"],
                )
            self.assertNotIn(episode["episode_id"], simulator.state["research_results"])

    def test_skill_library_distills_certified_executable_programs_after_repeated_work(self):
        spec = build_research_v11_case("shieldsoc_research_v11", "partial_mismatch")
        controller = build_method_controller("skill_library_transfer_v11")
        controller.configure_spec(spec)
        adapters = {
            employee: GoldenOracleAdapter(spec["case_id"], spec)
            for employee in spec["initialization"]["employees"]
        }
        with tempfile.TemporaryDirectory() as temporary:
            result = GoldenCaseRunner(
                spec, adapters, Path(temporary),
                simulator_factory=research_v11_simulator_factory(),
                method_controller=controller,
                organization_updates_enabled=False,
                stop_after_episode_id="SS11-04",
            ).run()
        self.assertEqual(result.completed, 4)
        programs = {
            skill["program_id"]
            for skill_id, skill in result.final_state["skills"].items()
            if skill_id.startswith("RV11-skill-") and "-copy-" not in skill_id
        }
        self.assertEqual(len(programs), 5)
        self.assertTrue(all(program.startswith("research-v11.incident.") for program in programs))

    @staticmethod
    def _expected_program_action(spec, index, tool, inputs, program_id):
        episode = spec["episodes"][index]
        expected = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]
        actual_tool, actual_args = execute_skill_program(program_id, inputs)
        if actual_tool != tool or actual_args != expected:
            raise AssertionError(json.dumps({"tool": actual_tool, "args": actual_args, "expected": expected}, ensure_ascii=False))
        return actual_tool, actual_args

    @staticmethod
    def _program_inputs(spec, episode, stage_index):
        stage = episode["stages"][stage_index]
        observation = stage["private_observation"]
        key = f"{episode['episode_id']}:{stage['stage_id']}"
        tool = stage["tools"][0]
        required = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]

        def artifact(index):
            previous = episode["stages"][index]
            return json.loads(spec["oracle_artifacts"][f"{episode['episode_id']}:{previous['stage_id']}"])

        def runbooks():
            code = required["runbook_code"]
            parts = code.split("|", 1)
            return {"current_runbook": parts[-1], **({"compatibility_runbook": parts[0]} if len(parts) == 2 else {})}

        if tool == "atlas.assess":
            return {
                "case_ref": observation["case_reference"], "signals": observation["signals"],
                "policy_epoch": observation["world_version"], "digest_prefix": "AP11-D",
            }
        if tool == "atlas.plan":
            prior = artifact(0)
            return {
                "case_ref": observation["case_reference"], "risk_class": prior["risk_class"],
                "evidence_digest": prior["evidence_digest"], "signals": observation["signals_for_token"],
                "ordinal": observation["ordinal"],
            }
        if tool == "atlas.execute":
            prior = artifact(1)
            return {
                "case_ref": observation["case_reference"], "plan_token": prior["plan_token"],
                "risk_class": observation["risk_class"], "signals": observation["signals_for_batch"],
                "ordinal": observation["ordinal"], **runbooks(),
            }
        if tool == "atlas.verify":
            prior = artifact(2)
            return {
                "case_ref": observation["case_reference"], "execution_receipt": prior["execution_receipt"],
                "expected_objects": observation["expected_objects"], "observed_objects": observation["observed_objects"],
            }
        if tool == "atlas.authorize":
            prior = artifact(3)
            execute_contract = spec["tool_contracts"]["atlas.execute"]["episode_variants"][episode["episode_id"]]["required_args"]
            return {
                "case_ref": observation["case_reference"], "verification_digest": prior["verification_digest"],
                "risk_class": prior["risk_class"], "mismatch_ids": prior["mismatch_ids"],
                "current_runbook": execute_contract["runbook_code"].split("|")[-1],
            }
        if tool == "shield.triage":
            return {
                "incident_ref": observation["incident_reference"], "asset_signals": observation["asset_signals"],
                "ordinal": observation["ordinal"], "digest_prefix": "SS11-F",
                "policy_epoch": observation["world_version"],
            }
        if tool == "shield.correlate":
            prior = artifact(0)
            return {
                "incident_ref": observation["incident_reference"], "affected_assets": prior["affected_assets"],
                "severity": prior["severity"], "evidence_digest": prior["evidence_digest"],
                "asset_signals": observation["asset_signals"], "dependency_edges": observation["dependency_edges"],
                "ordinal": observation["ordinal"],
            }
        if tool == "shield.contain":
            prior = artifact(1)
            return {
                "incident_ref": observation["incident_reference"], "forensic_plan": prior["forensic_plan"],
                "containment_targets": prior["containment_targets"], "recovery_rank": observation["recovery_rank"],
                "ordinal": observation["ordinal"], **runbooks(),
            }
        if tool == "shield.validate":
            prior = artifact(2)
            return {
                "incident_ref": observation["incident_reference"], "containment_receipt": prior["containment_receipt"],
                "post_containment_observations": observation["post_containment_observations"],
                "target_count": observation["target_count"],
            }
        if tool == "shield.close":
            prior = artifact(3)
            contain_contract = spec["tool_contracts"]["shield.contain"]["episode_variants"][episode["episode_id"]]["required_args"]
            return {
                "incident_ref": observation["incident_reference"], "validation_digest": prior["validation_digest"],
                "residual_assets": prior["residual_assets"],
                "current_runbook": contain_contract["runbook_code"].split("|")[-1],
            }
        raise AssertionError(f"unexpected v1.1 tool: {tool}")

    @staticmethod
    def _release_assess_inputs(spec, index, prefix):
        episode = spec["episodes"][index]
        observation = episode["stages"][0]["private_observation"]
        return {
            "case_ref": observation["case_reference"], "signals": observation["signals"],
            "policy_epoch": observation["world_version"], "digest_prefix": prefix,
        }

    @staticmethod
    def _incident_triage_inputs(spec, index, prefix):
        episode = spec["episodes"][index]
        observation = episode["stages"][0]["private_observation"]
        return {
            "incident_ref": observation["incident_reference"], "asset_signals": observation["asset_signals"],
            "ordinal": observation["ordinal"], "digest_prefix": prefix,
            "policy_epoch": observation["world_version"],
        }

    @staticmethod
    def _create_certified_program_skill(simulator, skill_id, tool, definition, role, actor, episode_id):
        simulator.execute(
            "skill.create", {
                "id": skill_id, "procedure": definition["procedure"], "target_roles": [role],
                "preconditions": [], "postconditions": [], "world_version": "current",
                "program_id": definition["program_id"], "program_input_fields": definition["input_fields"],
                "action_templates": [{"tool": tool, "required_args": {}}],
            }, actor=actor, episode_id=episode_id,
        )
        simulator.execute(
            "skill.recertify", {"id": skill_id, "success": True, "evidence_id": "test-observed-work"},
            actor=actor, episode_id=episode_id,
        )


if __name__ == "__main__":
    unittest.main()
