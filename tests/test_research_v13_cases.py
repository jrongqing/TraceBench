from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter
from tracebench.method_controllers import build_method_controller
from tracebench.research_protocol import RESEARCH_PROTOCOL_V13_VERSION, worker_public_state
from tracebench.research_v13_cases import (
    INITIALIZATION_PROFILES_V13,
    RESEARCH_V13_CASES,
    build_research_v13_case,
    research_v13_simulator_factory,
)


class ResearchV13CaseTests(unittest.TestCase):
    def test_cases_require_authored_evidence_decisions_and_directed_handoffs(self):
        for case_id in RESEARCH_V13_CASES:
            for profile in INITIALIZATION_PROFILES_V13:
                with self.subTest(case=case_id, profile=profile):
                    spec = build_research_v13_case(case_id, profile)
                    self.assertEqual(spec["benchmark_version"], RESEARCH_PROTOCOL_V13_VERSION)
                    self.assertEqual(spec["experimental_protocol"]["version"], RESEARCH_PROTOCOL_V13_VERSION)
                    self.assertEqual(len(spec["episodes"]), 24)
                    self.assertEqual(len(spec["heldout"]), 12)
                    self.assertFalse(spec["initialization"]["skills"])
                    self.assertFalse(spec["initialization"]["memories"])
                    self.assertTrue(spec["task_protocol"]["worker_authored_business_decisions"])
                    self.assertFalse(spec["task_protocol"]["candidate_answer_menu"])

                    for episode in spec["episodes"] + spec["heldout"]:
                        emitted: dict[str, object] = {}
                        for stage in episode["stages"]:
                            tool = stage["tools"][0]
                            observation = stage["private_observation"]
                            serialized = json.dumps(observation, ensure_ascii=False, sort_keys=True)
                            self.assertNotIn("decision_options", observation)
                            self.assertNotIn("selection_id", serialized)
                            self.assertNotIn("procedure_call_hint", observation)
                            self.assertIn("evidence_integrity_policy", observation)
                            self.assertIn("decision_policy", observation)
                            self.assertIn("required_new_fields", observation)
                            self.assertIn("required_handoff_fields", observation)

                            contract = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]
                            required = contract["required_args"]
                            output_fields = list(observation["required_new_fields"])
                            handoff_fields = list(observation["required_handoff_fields"])
                            self.assertEqual(
                                set(required),
                                {"work_id", *output_fields, *handoff_fields},
                            )
                            self.assertEqual(required["work_id"], episode["episode_id"])
                            if handoff_fields:
                                self.assertEqual(stage["handoff_input_fields"], handoff_fields)
                            else:
                                self.assertNotIn("handoff_input_fields", stage)
                            for field in handoff_fields:
                                self.assertIn(field, emitted)
                                self.assertEqual(required[field], emitted[field])
                            for field in output_fields:
                                emitted[field] = required[field]

    def test_v13_task_aligned_profiles_define_controlled_initialization_strata(self):
        """Profiles must follow V1.3 task mechanics, without a universal strong Leader."""
        expected_distance = {
            "global_fit": 0,
            "partial_mismatch": 3,
            "global_mismatch": 5,
        }
        for case_id in RESEARCH_V13_CASES:
            specs = {
                profile: build_research_v13_case(case_id, profile)
                for profile in INITIALIZATION_PROFILES_V13
            }
            global_roles = specs["global_fit"]["initialization"]["roles"]
            employees = set(specs["global_fit"]["initialization"]["employees"])
            for profile, spec in specs.items():
                with self.subTest(case=case_id, profile=profile):
                    initialization = spec["initialization"]
                    audit = initialization["initial_match_audit"]
                    self.assertEqual(initialization["profile_manifest"], "research-v13-task-aligned-profile-v3")
                    self.assertEqual(set(initialization["roles"].values()), employees)
                    self.assertEqual(audit["changed_roles_from_global_fit"], expected_distance[profile])
                    self.assertEqual(audit["global_fit_assignment"], global_roles)
                    self.assertEqual(initialization["capability_reference_assignment"], global_roles)
                    self.assertEqual(
                        spec["initial_state"]["organization_alignment_reference"]["assignment"],
                        global_roles,
                    )
                    for role, requirement in spec["initial_state"]["role_requirements"].items():
                        self.assertTrue(requirement["profile_id"].startswith("trace_v13."), role)
                        self.assertGreater(requirement["capability_demand"], 0.0)
                    self.assertEqual(
                        spec["task_protocol"]["calibration_revision"],
                        "evidence-r7-task-aligned-operational-loads",
                    )
                    self.assertTrue(spec["task_protocol"]["review_aligned_operational_loads"])

        atlas = {
            profile: build_research_v13_case("atlaspay_research_v13", profile)
            for profile in INITIALIZATION_PROFILES_V13
        }
        self.assertEqual(atlas["global_fit"]["initialization"]["roles"]["leader"], "E1")
        self.assertEqual(atlas["global_fit"]["initialization"]["roles"]["safety_reviewer"], "E2")
        self.assertEqual(atlas["global_fit"]["initialization"]["roles"]["migration_engineer"], "E5")
        atlas_mismatch_leader = atlas["global_mismatch"]["initialization"]["roles"]["leader"]
        self.assertEqual(
            atlas["global_mismatch"]["initialization"]["employees"][atlas_mismatch_leader]["model_tier"],
            "weak",
        )

        shield = build_research_v13_case("shieldsoc_research_v13", "global_fit")
        shield_roles = shield["initialization"]["roles"]
        self.assertEqual(shield_roles["leader"], "E1")
        self.assertEqual(shield_roles["forensic_analyst"], "E2")
        self.assertEqual(shield_roles["containment_engineer"], "E4")

        worker_state = worker_public_state(
            atlas["global_mismatch"]["initial_state"], research_v1=True,
        )
        self.assertNotIn("organization_alignment_reference", worker_state)

    def test_tool_docs_hide_specific_contract_values_and_heldout_runbooks(self):
        for case_id in RESEARCH_V13_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v13_case(case_id, "global_mismatch")
                simulator = research_v13_simulator_factory()(spec, Path(temporary))
                for episode in spec["episodes"] + spec["heldout"]:
                    for stage in episode["stages"]:
                        tool = stage["tools"][0]
                        docs = json.dumps(
                            simulator.tool_docs([tool], episode_id=episode["episode_id"]),
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        required = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]
                        self.assertIn("input_schema", docs)
                        for field, value in required.items():
                            if field == "work_id" or not isinstance(value, str):
                                continue
                            if value.startswith(("AP-", "SOC-")):
                                self.assertNotIn(value, docs)
                    if episode.get("heldout"):
                        execution_stage = episode["stages"][2]
                        tool = execution_stage["tools"][0]
                        expected = spec["tool_contracts"][tool]["episode_variants"][episode["episode_id"]]["required_args"]
                        runbook = str(expected["runbook_code"])
                        worker_input = json.dumps(execution_stage["private_observation"], ensure_ascii=False, sort_keys=True)
                        self.assertNotIn(runbook, worker_input)
                        self.assertIn("Retrieve the active runbook code", worker_input)

    def test_shield_array_policies_expose_canonical_order_without_asset_answer(self):
        spec = build_research_v13_case("shieldsoc_research_v13", "global_mismatch")
        triage = spec["episodes"][0]["stages"][0]["private_observation"]
        correlate = spec["episodes"][0]["stages"][1]["private_observation"]
        validate = spec["episodes"][0]["stages"][3]["private_observation"]
        for observation in (triage, correlate, validate):
            policy = str(observation["decision_policy"])
            self.assertIn("ascending", policy)
            self.assertNotIn("svc-", policy)

    def test_review_aligned_high_load_work_remains_answer_safe(self):
        """High-load business work follows reviews but does not expose its output contract."""
        shield = build_research_v13_case("shieldsoc_research_v13", "global_mismatch")
        atlas = build_research_v13_case("atlaspay_research_v13", "global_mismatch")

        shield_07 = shield["episodes"][6]
        shield_08 = shield["episodes"][7]
        shield_25 = shield["heldout"][0]
        for episode in (shield_07, shield_08, shield_25):
            self.assertIn("预先定义的高负荷运营窗口", episode["public_goal"])
            triage = episode["stages"][0]["private_observation"]
            correlate = episode["stages"][1]["private_observation"]
            assets = triage["evidence_records"][0]["facts"]["assets"]
            edges = correlate["evidence_records"][0]["facts"]["edges"]
            self.assertGreaterEqual(len(assets), 10)
            self.assertGreaterEqual(len(edges), 9)
            self.assertNotIn("svc-", str(triage["decision_policy"]))
            self.assertNotIn("svc-", str(correlate["decision_policy"]))

        atlas_08 = atlas["episodes"][7]
        atlas_26 = atlas["heldout"][1]
        for episode in (atlas_08, atlas_26):
            verification = episode["stages"][3]["private_observation"]
            records = verification["evidence_records"]
            expected = records[0]["facts"]["objects"]
            observed = records[1]["facts"]["objects"]
            self.assertGreaterEqual(len(expected), 14)
            self.assertEqual(len(expected), len(observed))
            self.assertNotIn("obj-", str(verification["decision_policy"]))

    def test_oracle_closes_each_full_stream_with_static_v13_controller(self):
        for case_id in RESEARCH_V13_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v13_case(case_id, "global_mismatch")
                controller = build_method_controller("static_growth_v13")
                controller.configure_spec(spec)
                oracle = GoldenOracleAdapter(case_id, spec)
                adapters = {employee: oracle for employee in spec["initialization"]["employees"]}
                result = GoldenCaseRunner(
                    spec, adapters, Path(temporary), method_controller=controller,
                    simulator_factory=research_v13_simulator_factory(),
                ).run()
                self.assertEqual(result.completed, 36)
                self.assertEqual(result.mean_score, 10.0)

    def test_v13_controller_uses_an_isolated_knowledge_namespace(self):
        spec = build_research_v13_case("atlaspay_research_v13", "global_mismatch")
        controller = build_method_controller("trace_evo_v13")
        controller.configure_spec(spec)
        feedback = {
            "episode_id": "AP13-01", "world_version": "v1", "task_score_band": "partial",
            "stages": [{
                "role": "leader", "agent_id": "E4", "stage_id": "S1-leader",
                "actions": [{"tool": "atlas.assess", "args": {"work_id": "AP13-01"}, "ok": True}],
            }],
        }
        actions = controller.after_episode(
            episode=feedback, evaluation={}, state={"memories": {}, "organization": {"roles": {}}},
            employees=spec["initialization"]["employees"],
        )
        self.assertTrue(any(action.args["id"].startswith("RV13-local-") for action in actions if action.tool == "memory.write"))

    def test_v13_uses_the_compact_worker_response_contract(self):
        spec = build_research_v13_case("atlaspay_research_v13", "global_mismatch")
        oracle = GoldenOracleAdapter("atlaspay_research_v13", spec)
        adapters = {employee: oracle for employee in spec["initialization"]["employees"]}
        with tempfile.TemporaryDirectory() as temporary:
            runner = GoldenCaseRunner(
                spec, adapters, Path(temporary),
                simulator_factory=research_v13_simulator_factory(),
            )
        self.assertTrue(runner._research_v11)

    def test_v13_reusable_knowledge_excludes_prior_task_decision_values(self):
        spec = build_research_v13_case("atlaspay_research_v13", "global_mismatch")
        controller = build_method_controller("trace_evo_v13")
        controller.configure_spec(spec)
        state = {
            "memories": {}, "skills": {},
            "organization": {"leader": spec["initialization"]["leader"], "roles": spec["initialization"]["roles"]},
            "role_requirements": spec["initial_state"]["role_requirements"],
            "world_version": "v1",
        }
        actions = []
        for ordinal in range(1, 5):
            feedback = {
                "episode_id": f"AP13-{ordinal:02d}", "world_version": "v1", "task_score_band": "pass",
                "stages": [{
                    "role": "leader", "agent_id": "E4", "stage_id": "S1-leader",
                    "actions": [{
                        "tool": "atlas.assess",
                        "args": {"risk_class": "critical", "runbook_code": "AP-SABLE-17"},
                        "ok": True,
                    }],
                }],
            }
            actions.extend(controller.after_episode(
                episode=feedback, evaluation={}, state=state, employees=spec["initialization"]["employees"],
            ))
        reusable = [action.args for action in actions if action.tool in {"memory.write", "skill.create"}]
        process_records = [
            action.args for action in actions
            if action.tool in {"memory.write", "skill.create"}
            and not str(action.args.get("id", "")).startswith("RV13-runbook-")
        ]
        durable_runbooks = [
            action.args for action in actions
            if action.tool == "memory.write" and str(action.args.get("id", "")).startswith("RV13-runbook-")
        ]
        self.assertTrue(reusable)
        self.assertTrue(durable_runbooks)
        rendered = json.dumps(process_records, ensure_ascii=False, sort_keys=True)
        self.assertNotIn("AP-SABLE-17", rendered)
        self.assertNotIn('"critical"', rendered)
        self.assertIn("recompute", rendered)
        self.assertIn("AP-SABLE-17", json.dumps(durable_runbooks, ensure_ascii=False, sort_keys=True))
        self.assertFalse(any(
            str(action.args.get("id", "")).startswith(("RV13-workflow-", "RV13-skill-"))
            for action in actions if action.tool in {"memory.write", "skill.create"}
        ))

    def test_v13_prioritizes_a_catastrophic_weak_upstream_bottleneck(self):
        spec = build_research_v13_case("atlaspay_research_v13", "global_mismatch")
        controller = build_method_controller("trace_evo_v13")
        controller.configure_spec(spec)
        roles = spec["initialization"]["roles"]
        history = []
        for ordinal in range(1, 7):
            leader_ok = ordinal < 6
            stages = [{
                "role": "leader", "agent_id": roles["leader"], "observation_status": "observed",
                "actions": [{"tool": "atlas.assess", "ok": leader_ok}],
            }]
            for role in ("api_architect", "migration_engineer", "release_operator", "safety_reviewer"):
                stages.append({
                    "role": role, "agent_id": roles[role],
                    "observation_status": "observed" if leader_ok else "blocked_by_upstream",
                    "actions": [{"tool": "placeholder", "ok": True}] if leader_ok else [],
                })
            history.append({"episode_id": f"AP13-{ordinal:02d}", "task_score_band": "pass" if leader_ok else "fail", "stages": stages})
        state = {
            **spec["initial_state"],
            "organization": {"roles": roles},
            "world_version": "v1",
        }
        plan = controller._alignment_plan(history, state, spec["initialization"]["employees"], {})
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan["priority_capability_bottleneck"], "leader")
        self.assertEqual(plan["proposed_assignment"]["leader"], "E1")
        self.assertTrue(plan["registered_global_reconfiguration"])
        self.assertEqual(plan["target_source"], "registered_pre_stream_capability_reference")
        self.assertEqual(
            plan["proposed_assignment"],
            spec["initial_state"]["organization_alignment_reference"]["assignment"],
        )
        self.assertEqual(set(plan["changed_roles"]), set(roles))

    def test_v13_profile_mismatch_can_trigger_a_coordinated_capacity_cycle(self):
        spec = build_research_v13_case("atlaspay_research_v13", "global_mismatch")
        controller = build_method_controller("trace_evo_v13")
        controller.configure_spec(spec)
        roles = spec["initialization"]["roles"]
        history = []
        for ordinal in range(1, 7):
            stages = []
            for role in ("leader", "api_architect", "migration_engineer", "release_operator", "safety_reviewer"):
                ok = not (role == "safety_reviewer" and ordinal in {2, 3, 4})
                stages.append({
                    "role": role, "agent_id": roles[role], "observation_status": "observed",
                    "actions": [{
                        "tool": "atlas.authorize" if role == "safety_reviewer" else "placeholder",
                        "ok": ok,
                    }],
                })
            history.append({
                "episode_id": f"AP13-{ordinal:02d}",
                "task_score_band": "partial" if ordinal in {2, 3, 4} else "pass",
                "stages": stages,
            })
        state = {
            **spec["initial_state"],
            "organization": {"roles": roles},
            "world_version": "v1",
        }
        plan = controller._alignment_plan(history, state, spec["initialization"]["employees"], {})
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan["priority_capability_bottleneck"], "safety_reviewer")
        self.assertEqual(plan["proposed_assignment"]["leader"], "E1")
        self.assertEqual(plan["proposed_assignment"]["safety_reviewer"], "E2")
        self.assertEqual(plan["proposed_assignment"]["migration_engineer"], "E5")
        self.assertGreaterEqual(plan["alignment_progress"], 3)
        self.assertTrue(plan["registered_global_reconfiguration"])
        self.assertEqual(plan["target_source"], "registered_pre_stream_capability_reference")

    def test_v13_registered_global_reconfiguration_accepts_material_lite_profile_gain(self):
        """A full registered plan may use a better-profile Lite specialist."""
        spec = build_research_v13_case("shieldsoc_research_v13", "global_mismatch")
        controller = build_method_controller("trace_evo_v13")
        controller.configure_spec(spec)
        roles = spec["initialization"]["roles"]
        history = []
        for ordinal in range(1, 7):
            containment_ok = ordinal not in {2, 3, 4}
            stages = [
                {
                    "role": "leader", "agent_id": roles["leader"],
                    "observation_status": "observed", "actions": [{"tool": "shield.triage", "ok": True}],
                },
                {
                    "role": "forensic_analyst", "agent_id": roles["forensic_analyst"],
                    "observation_status": "observed", "actions": [{"tool": "shield.correlate", "ok": True}],
                },
                {
                    "role": "containment_engineer", "agent_id": roles["containment_engineer"],
                    "observation_status": "observed", "actions": [{"tool": "shield.contain", "ok": containment_ok}],
                },
                {
                    "role": "recovery_operator", "agent_id": roles["recovery_operator"],
                    "observation_status": "observed" if containment_ok else "blocked_by_upstream",
                    "actions": [{"tool": "shield.validate", "ok": True}] if containment_ok else [],
                },
                {
                    "role": "compliance_reviewer", "agent_id": roles["compliance_reviewer"],
                    "observation_status": "observed" if containment_ok else "blocked_by_upstream",
                    "actions": [{"tool": "shield.close", "ok": True}] if containment_ok else [],
                },
            ]
            history.append({
                "episode_id": f"SS13-{ordinal:02d}",
                "task_score_band": "pass" if containment_ok else "fail",
                "stages": stages,
            })
        state = {
            **spec["initial_state"],
            "organization": {"roles": roles},
            "world_version": "v1",
        }
        plan = controller._alignment_plan(history, state, spec["initialization"]["employees"], {})
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan["registered_global_reconfiguration"])
        self.assertEqual(plan["priority_capability_bottleneck"], "containment_engineer")
        self.assertEqual(plan["proposed_assignment"], spec["initial_state"]["organization_alignment_reference"]["assignment"])
        self.assertEqual(plan["proposed_assignment"]["containment_engineer"], "E4")
        self.assertEqual(spec["initialization"]["employees"]["E4"]["model_tier"], "weak")
        self.assertEqual(plan["priority_bottleneck_qualification"], "registered_material_profile_gain")

    def test_v13_retrieves_only_world_allowed_runbooks_and_handoffs_them(self):
        spec = build_research_v13_case("atlaspay_research_v13", "global_mismatch")
        controller = build_method_controller("trace_evo_v13")
        controller.configure_spec(spec)
        roles = spec["initialization"]["roles"]
        incumbent = roles["migration_engineer"]
        runbooks = {
            f"RV13-runbook-v2-{incumbent}": {
                "owner": incumbent, "status": "active", "world_version": "v2", "target_roles": ["migration_engineer"],
                "content": "Verified durable runbook record: world=v2; runbook_code=AP-IRIS-42.",
            },
            f"RV13-runbook-v3-{incumbent}": {
                "owner": incumbent, "status": "active", "world_version": "v3", "target_roles": ["migration_engineer"],
                "content": "Verified durable runbook record: world=v3; runbook_code=AP-ONYX-63.",
            },
        }
        selected = controller.select_knowledge(
            agent_id=incumbent, role="migration_engineer",
            state={"world_version": "v3", "_retrieval_world_versions": ["v3", "v2"]},
            knowledge={"memories": runbooks, "skills": {}},
        )
        self.assertTrue(set(runbooks) <= set(selected["memories"]))

        proposed = dict(roles)
        proposed["migration_engineer"], proposed["release_operator"] = (
            proposed["release_operator"], proposed["migration_engineer"],
        )
        actions, resources = controller._handoff_actions(
            "R3", roles, proposed, ["migration_engineer", "release_operator"],
            {"memories": runbooks, "skills": {}, "world_version": "v3"}, roles["leader"],
        )
        copied = [action.args["new_id"] for action in actions if action.tool == "memory.copy"]
        self.assertEqual(len(copied), len(set(copied)))
        self.assertTrue(any(f"RV13-runbook-v2-{incumbent}" in identifier for identifier in copied))
        self.assertTrue(any(f"RV13-runbook-v3-{incumbent}" in identifier for identifier in copied))
        self.assertGreaterEqual(len(resources["migration_engineer"]["memories"]), 2)

    def test_cli_forbids_guided_repair_that_would_disclose_hidden_contract_values(self):
        from tracebench.cli import _run_case_ark

        args = Namespace(
            case="atlaspay_research_v13", role_seed=None, model_allocation=None,
            scenario=None, initialization_profile="partial_mismatch",
            method="static_growth_v13", guided_contract_repair_attempts=1,
        )
        with self.assertRaisesRegex(ValueError, "forbids guided contract repair"):
            _run_case_ark(args, suite=True)


if __name__ == "__main__":
    unittest.main()
