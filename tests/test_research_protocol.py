from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter
from tracebench.method_controllers import MethodAction, build_method_controller
from tracebench.research_protocol import (
    RESEARCH_PROTOCOL_VERSION, controller_history, public_controller_feedback,
    visible_artifacts_for_role,
)
from tracebench.rke import RKE_TOOL_DESCRIPTIONS
from tracebench.scenario_suite import build_suite_case
from tracebench.suite_runner import suite_simulator_factory
from tracebench.trace_credit import estimate_trace_credit


def _enable_research_v1(spec: dict) -> None:
    spec["experimental_protocol"] = {
        "version": RESEARCH_PROTOCOL_VERSION,
        "environment_learning": False,
        "worker_rke_tools": False,
        "controller_feedback": "public-trajectory-v1",
        "communication_enforced": True,
        "equal_worker_call_budget": True,
    }


class ResearchProtocolTests(unittest.TestCase):
    def test_worker_tool_space_is_identical_across_methods(self):
        exposed_by_method = {}
        for method in ("static_growth", "shared_workflow_memory", "skill_library_transfer", "trace_rke"):
            spec = build_suite_case("shieldsoc", role_seed=71603)
            _enable_research_v1(spec)
            controller = build_method_controller(method)
            controller.configure_spec(spec)
            exposed = {
                tool for episode in spec["episodes"] + spec["heldout"]
                for stage in episode["stages"] for tool in stage["tools"]
            }
            self.assertFalse(exposed & set(RKE_TOOL_DESCRIPTIONS))
            exposed_by_method[method] = exposed
        reference = exposed_by_method["static_growth"]
        for method, exposed in exposed_by_method.items():
            self.assertEqual(exposed, reference, method)

    def test_controller_feedback_hides_gold_checks_and_role_scores(self):
        feedback = public_controller_feedback(
            {"episode_id": "T01", "title": "work", "public_goal": "repair"},
            {
                "score": 7.0, "max_score": 10.0, "success": False,
                "checks": [{"check_id": "SECRET", "passed": False}],
                "per_role": {"roles": {"leader": {"normalized_score": 2.0}}},
            },
            [{
                "stage_id": "S1", "role": "operator", "agent_id": "E1",
                "actions": [{"tool": "incident.inspect", "args_json": '{"service":"api"}'}],
                "tool_results": [{"ok": True, "result": {"secret": "not exposed"}}],
                "artifact": "observed timeout",
            }],
            world_version="v2",
        )
        serialized = str(feedback)
        self.assertNotIn("SECRET", serialized)
        self.assertNotIn("per_role", feedback)
        self.assertNotIn("checks", feedback)
        self.assertEqual(feedback["task_score_band"], "partial")
        sanitized = controller_history(
            [{"controller_feedback": feedback, "per_role": {"secret": True}}],
            research_v1=True,
        )
        self.assertEqual(sanitized, [feedback])

    def test_missing_named_handoff_is_attributed_to_upstream_not_downstream_role(self):
        feedback = public_controller_feedback(
            {"episode_id": "T01", "title": "work", "public_goal": "repair"},
            {"score": 0.0, "max_score": 10.0, "success": False},
            [
                {
                    "stage_id": "S1", "role": "upstream", "agent_id": "E1",
                    "actions": [], "tool_results": [], "error": {"reason_code": "model_output_not_json"},
                    "missing_handoff_input_fields": [],
                },
                {
                    "stage_id": "S2", "role": "downstream", "agent_id": "E2",
                    "actions": [{"tool": "operate", "args_json": "{}"}],
                    "tool_results": [{"ok": False, "error_reason": "tool arguments do not satisfy the declared contract"}],
                    "missing_handoff_input_fields": ["evidence_digest"],
                },
                {
                    "stage_id": "S3", "role": "recovered", "agent_id": "E3",
                    "actions": [{"tool": "operate", "args_json": "{}"}],
                    "tool_results": [{"ok": True}],
                    "missing_handoff_input_fields": ["evidence_digest"],
                },
            ],
            world_version="v1",
        )
        statuses = {stage["role"]: stage["observation_status"] for stage in feedback["stages"]}
        self.assertEqual(statuses["upstream"], "invalid_execution")
        self.assertEqual(statuses["downstream"], "blocked_by_upstream")
        self.assertEqual(statuses["recovered"], "observed")

    def test_artifacts_follow_directed_communication_edges(self):
        artifacts = {
            "A": {"role": "analyst", "artifact": "analysis"},
            "B": {"role": "operator", "artifact": "operation"},
            "C": {"role": "reviewer", "artifact": "review"},
        }
        state = {"communication": {"edges": [
            {"source_role": "analyst", "target_role": "reviewer", "channel": "packet"},
        ]}}
        visible = visible_artifacts_for_role(artifacts, role="reviewer", state=state)
        self.assertEqual(set(visible), {"A", "C"})

    def test_environment_does_not_inject_pre_authored_learning(self):
        spec = build_suite_case("shieldsoc", role_seed=71603)
        _enable_research_v1(spec)
        first = spec["episodes"][0]
        learning_ids = {str(item["id"]) for item in first.get("learning_on_success", [])}
        initial_ids = (
            set(spec["initialization"]["memories"])
            | set(spec["initialization"]["skills"])
            | set(spec["initialization"]["documents"])
        )
        expected_absent = learning_ids - initial_ids
        controller = build_method_controller("static_growth")
        controller.configure_spec(spec)
        adapters = {
            employee: GoldenOracleAdapter("shieldsoc", spec)
            for employee in spec["initialization"]["employees"]
        }
        with tempfile.TemporaryDirectory() as temporary:
            result = GoldenCaseRunner(
                spec, adapters, Path(temporary),
                simulator_factory=suite_simulator_factory("shieldsoc"),
                method_controller=controller,
                learning_enabled=True,
                organization_updates_enabled=False,
                stop_after_episode_id=str(first["episode_id"]),
            ).run()
        final_ids = (
            set(result.final_state["memories"])
            | set(result.final_state["skills"])
            | set(result.final_state["documents"])
        )
        self.assertFalse(expected_absent & final_ids)

    def test_certified_skill_invokes_only_declared_business_template(self):
        spec = build_suite_case("shieldsoc", role_seed=71603)
        episode = spec["episodes"][0]
        stage = episode["stages"][0]
        role = str(stage["role"])
        actor = str(spec["initialization"]["roles"][role])
        oracle_action = spec["oracle_actions"][f"{episode['episode_id']}:{stage['stage_id']}"][0]
        import json

        target_tool = str(oracle_action["tool"])
        target_args = json.loads(oracle_action["args_json"])
        with tempfile.TemporaryDirectory() as temporary:
            simulator = suite_simulator_factory("shieldsoc")(spec, Path(temporary))
            simulator.execute("skill.create", {
                "id": "certified-procedure", "procedure": "bounded operation",
                "target_roles": [role], "preconditions": [], "postconditions": [],
                "world_version": "current",
                "action_templates": [{"tool": target_tool, "required_args": target_args}],
            }, actor=actor, episode_id=str(episode["episode_id"]))
            simulator.execute("skill.recertify", {
                "id": "certified-procedure", "success": True, "evidence_id": "observed-work",
            }, actor=actor, episode_id=str(episode["episode_id"]))
            result = simulator.execute("procedure.invoke", {
                "skill_id": "certified-procedure", "tool": target_tool, "args": target_args,
            }, actor=actor, episode_id=str(episode["episode_id"]))
            self.assertEqual(result["invoked_tool"], target_tool)
            with self.assertRaisesRegex(ValueError, "outside the certified skill template"):
                simulator.execute("procedure.invoke", {
                    "skill_id": "certified-procedure", "tool": "heldout.submit",
                    "args": {"answer": "guess"},
                }, actor=actor, episode_id=str(episode["episode_id"]))

    def test_research_methods_share_local_growth_but_have_distinct_extras(self):
        state = {
            "organization": {
                "leader": "E1",
                "roles": {"leader": "E1", "operator": "E2", "reviewer": "E3"},
            },
            "memories": {}, "skills": {},
        }
        employees = {
            "E1": {"model_tier": "weak"},
            "E2": {"model_tier": "weak"},
            "E3": {"model_tier": "strong"},
        }

        def feedback(ordinal: int) -> dict:
            return {
                "episode_id": f"T{ordinal:02d}", "title": "incident",
                "public_goal": "restore service", "world_version": "v1",
                "task_success": True, "task_score_band": "pass",
                "operation_success_rate": 1.0,
                "stages": [{
                    "stage_id": "operate", "role": "operator", "agent_id": "E2",
                    "actions": [{
                        "tool": "service.recover", "args": {"mode": "bounded"}, "ok": True,
                        "error_category": None,
                    }],
                    "artifact_produced": True, "knowledge_context": {},
                    "visible_artifact_ids": [], "stage_execution_valid": True,
                }],
            }

        static = build_method_controller("static_local_growth_v1")
        shared = build_method_controller("shared_workflow_memory_v1")
        skill = build_method_controller("skill_library_transfer_v1")
        for ordinal in range(1, 5):
            static_actions = static.after_episode(
                episode=feedback(ordinal), evaluation={"success": True},
                state=deepcopy(state), employees=employees,
            )
            shared_actions = shared.after_episode(
                episode=feedback(ordinal), evaluation={"success": True},
                state=deepcopy(state), employees=employees,
            )
            skill_actions = skill.after_episode(
                episode=feedback(ordinal), evaluation={"success": True},
                state=deepcopy(state), employees=employees,
            )
        self.assertEqual(static_actions[0].tool, "memory.write")
        self.assertEqual([item.tool for item in shared_actions], ["memory.write", "memory.write"])
        self.assertIn("skill.create", [item.tool for item in skill_actions])
        created = next(item for item in skill_actions if item.tool == "skill.create")
        self.assertEqual(created.args["action_templates"][0]["tool"], "service.recover")

    def test_capability_baseline_and_trace_evo_are_mechanistically_distinct(self):
        state = {
            "organization": {
                "leader": "E1",
                "roles": {"leader": "E1", "operator": "E2", "reviewer": "E3"},
            },
            "role_requirements": {
                "leader": {"capability_demand": 0.4},
                "operator": {"capability_demand": 1.4},
                "reviewer": {"capability_demand": 0.6},
            },
            "communication": {"edges": [], "reviewers": {}},
            "memories": {
                "operator-log": {
                    "owner": "E2", "status": "active", "scope": "private",
                    "target_roles": ["operator"], "content": "bounded recovery",
                },
            },
            "skills": {}, "role_cards": {},
        }
        employees = {
            "E1": {"model_tier": "weak"},
            "E2": {"model_tier": "weak"},
            "E3": {"model_tier": "strong"},
        }
        history = []
        for ordinal in range(1, 4):
            history.append({
                "episode_id": f"T{ordinal:02d}", "task_score_band": "fail",
                "stages": [
                    {
                        "stage_id": "inspect", "role": "reviewer", "agent_id": "E3",
                        "actions": [{"tool": "inspect", "args": {}, "ok": True}],
                        "stage_execution_valid": True, "visible_artifact_ids": [],
                        "knowledge_context": {"memory_ids": [], "skill_ids": []},
                    },
                    {
                        "stage_id": "recover", "role": "operator", "agent_id": "E2",
                        "actions": [],
                        "stage_execution_valid": True, "visible_artifact_ids": [],
                        "observation_status": "observed_no_action",
                        "public_summary": {
                            "outcome": "unable to execute",
                            "limitations": ["fixed_model_capacity_below_role_demand"],
                        },
                        "knowledge_context": {"memory_ids": ["operator-log"], "skill_ids": []},
                    },
                ],
            })
        capability = build_method_controller("capability_only_role_alignment_v1")
        capability_actions = capability.review(
            review_window="R1", history=history, state=deepcopy(state), employees=employees,
        )
        self.assertEqual([item.tool for item in capability_actions], ["organization.assign"])
        evo = build_method_controller("trace_evo_v1")
        evo_actions = evo.review(
            review_window="R1", history=history, state=deepcopy(state), employees=employees,
        )
        tools = [item.tool for item in evo_actions]
        self.assertIn("communication.add_edge", tools)
        self.assertIn("organization.handoff", tools)
        self.assertIn("organization.assign", tools)
        self.assertNotIn("memory.copy", [item.tool for item in capability_actions])

    def test_trace_credit_uses_public_local_downstream_knowledge_and_coalition_signals(self):
        history = [{
            "episode_id": "T01", "task_score_band": "pass",
            "stages": [
                {
                    "stage_id": "S1", "role": "analyst", "agent_id": "E1",
                    "actions": [{"tool": "inspect", "args": {}, "ok": True}],
                    "stage_execution_valid": True, "visible_artifact_ids": [],
                    "knowledge_context": {"memory_ids": ["M1"], "skill_ids": []},
                },
                {
                    "stage_id": "S2", "role": "operator", "agent_id": "E2",
                    "actions": [{"tool": "recover", "args": {}, "ok": True}],
                    "stage_execution_valid": True, "visible_artifact_ids": ["S1"],
                    "knowledge_context": {"memory_ids": [], "skill_ids": ["K1"]},
                },
            ],
        }]
        credit = estimate_trace_credit(history)
        self.assertEqual(credit["version"], "trace-credit-public-v1")
        self.assertGreater(credit["agent_role"]["E1"]["analyst"]["score"], 0.5)
        self.assertEqual(credit["knowledge"]["M1"]["uses"], 1)
        self.assertEqual(credit["coalitions"]["analyst->operator"]["uses"], 1)

    def test_research_controller_actions_are_atomic(self):
        spec = build_suite_case("shieldsoc", role_seed=71603)
        controller = build_method_controller("trace_evo_v1")
        controller.configure_spec(spec)
        adapters = {
            employee: GoldenOracleAdapter("shieldsoc", spec)
            for employee in spec["initialization"]["employees"]
        }
        with tempfile.TemporaryDirectory() as temporary:
            runner = GoldenCaseRunner(
                spec, adapters, Path(temporary),
                simulator_factory=suite_simulator_factory("shieldsoc"),
                method_controller=controller,
            )
            leader = spec["initialization"]["leader"]
            records = runner._execute_method_actions([
                MethodAction("memory.write", {
                    "id": "must-rollback", "content": "temporary", "scope": "private",
                    "world_version": "current", "evidence_ids": ["T"],
                }, leader, "first operation"),
                MethodAction("memory.copy", {
                    "id": "does-not-exist", "new_id": "copy", "owner": leader,
                }, leader, "forced failure"),
            ], "TX01", phase="review_R1")
            self.assertTrue(any(item.get("transaction_rolled_back") for item in records))
            self.assertNotIn("must-rollback", runner.simulator.state["memories"])


if __name__ == "__main__":
    unittest.main()
