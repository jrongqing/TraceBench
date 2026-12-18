from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import GoldenCaseRunner, GoldenOracleAdapter, _annotate_blocked_attribution
from tracebench.method_controllers import build_method_controller
from tracebench.research_protocol import (
    RESEARCH_PROTOCOL_V15_VERSION,
    controller_configuration_view,
    controller_runtime_state,
    worker_public_state,
)
from tracebench.research_v15_cases import (
    INITIALIZATION_PROFILES_V15,
    RESEARCH_V15_CASES,
    V15_INITIALIZATION_MANIFEST_VERSION,
    build_research_v15_case,
    research_v15_simulator_factory,
)
from tracebench.research_v15_simulator import ResearchV15Simulator
from tracebench.research_v11_controllers import _knowledge_matches_world
from tracebench.research_v11_programs import execute_skill_program, skill_program_for_tool


class ResearchV15CaseTests(unittest.TestCase):
    def test_equal_initialization_changes_only_role_mapping(self):
        expected_distance = {"global_fit": 0, "partial_mismatch": 3, "global_mismatch": 5}
        for case_id in RESEARCH_V15_CASES:
            specs = {
                profile: build_research_v15_case(case_id, profile)
                for profile in INITIALIZATION_PROFILES_V15
            }
            reference = specs["global_fit"]
            for profile, spec in specs.items():
                with self.subTest(case=case_id, profile=profile):
                    audit = spec["initialization"]["initial_match_audit"]
                    self.assertEqual(spec["benchmark_version"], RESEARCH_PROTOCOL_V15_VERSION)
                    self.assertEqual(spec["initialization"]["profile_manifest"], V15_INITIALIZATION_MANIFEST_VERSION)
                    self.assertTrue(all(weight == 1.0 for weight in audit["role_weights"].values()))
                    self.assertEqual(audit["changed_roles_from_global_fit"], expected_distance[profile])
                    self.assertFalse(spec["initialization"]["skills"])
                    self.assertFalse(spec["initialization"]["memories"])
                    self.assertEqual(spec["initialization"]["documents"], reference["initialization"]["documents"])
                    self.assertEqual(spec["_v15_runtime"], reference["_v15_runtime"])
                    self.assertNotIn("organization_alignment_reference", spec["initial_state"])
                    self.assertNotIn("capability_reference_assignment", spec["initialization"])

    def test_workers_and_controllers_do_not_receive_private_runtime(self):
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        stage = spec["episodes"][0]["stages"][0]
        private = stage["private_observation"]
        self.assertTrue(private["document_index"])
        self.assertNotIn("signed_modules", private)
        self.assertNotIn("expected_actions", private)
        worker_state = worker_public_state(
            {**spec["initial_state"], "documents": spec["initialization"]["documents"]},
            research_v1=True,
        )
        self.assertNotIn("documents", worker_state)
        view = controller_configuration_view(spec)
        serialized = json.dumps(view, ensure_ascii=False, sort_keys=True)
        self.assertNotIn("_v15_runtime", view)
        self.assertNotIn("documents", view["initialization"])
        self.assertNotIn("oracle_actions", view)
        self.assertNotIn("private_observation", serialized)
        self.assertNotIn("checks", serialized)
        self.assertNotIn("expected_actions", serialized)
        self.assertEqual(
            view["initialization"]["communication"]["edges"],
            [
                {"source_role": "release_director", "target_role": "dependency_analyst", "channel": "verified_workflow"},
                {"source_role": "dependency_analyst", "target_role": "migration_engineer", "channel": "verified_workflow"},
                {"source_role": "migration_engineer", "target_role": "reliability_engineer", "channel": "verified_workflow"},
                {"source_role": "reliability_engineer", "target_role": "governance_reviewer", "channel": "verified_workflow"},
            ],
        )
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            runtime_view = controller_runtime_state(simulator.snapshot(), research_v1=True)
        self.assertNotIn("documents", runtime_view)
        self.assertNotIn("research_results", runtime_view)
        self.assertNotIn("heldout_results", runtime_view)
        self.assertNotIn("rke_audit", runtime_view)
        self.assertIn("communication", runtime_view)

    def test_worker_state_hides_controller_only_organization_decisions(self):
        state = {
            "organization": {
                "leader": "E1",
                "roles": {"release_director": "E1"},
                "change_cost": 0,
                "last_decision": {
                    "action": "keep",
                    "reason": "controller-only bottleneck diagnosis",
                },
            },
        }
        worker_state = worker_public_state(state, research_v1=True)
        self.assertIsNone(worker_state["organization"]["last_decision"])
        self.assertEqual(worker_state["organization"]["roles"], {"release_director": "E1"})

    def test_input_only_program_skill_can_cross_world_without_old_memory_leakage(self):
        state = {"world_version": "v15-r2"}
        self.assertTrue(_knowledge_matches_world({
            "program_id": "research-v15.config.detect",
            "program_input_fields": ["work_id", "signed_drift_table"],
            "world_version": "v15-r1",
        }, state))
        self.assertFalse(_knowledge_matches_world({
            "type": "procedural",
            "content": "old-world value-bearing process memory",
            "world_version": "v15-r1",
        }, state))

    def test_v15_document_loop_does_not_require_noise_in_final_round(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        stage = spec["episodes"][6]["stages"][2]
        instruction = stage["private_observation"]["instruction"]
        self.assertIn("read every document", instruction)
        self.assertIn("skip those noise records", instruction)
        self.assertIn("Do not spend the final interaction reading skipped noise records", instruction)
        self.assertNotIn("read every item", instruction)
        self.assertEqual(
            stage["private_observation"]["optional_document_ids"],
            ["DOC-SS15-07-S3-containment_engineer-noise"],
        )
        self.assertEqual(
            stage["private_observation"]["mandatory_document_ids"],
            [
                "DOC-SS15-07-S3-containment_engineer-graph",
                "DOC-SS15-07-S3-containment_engineer-containment",
                "DOC-SS15-07-S3-containment_engineer-runbook",
                "DOC-SS15-07-S3-containment_engineer-continuity",
            ],
        )
        checklist = stage["private_observation"]["decision_checklist"]
        self.assertTrue(any("containment_order must contain exactly" in item for item in checklist))
        self.assertTrue(any("unverified, telemetry, and replication edges do not expand" in item for item in checklist))
        self.assertEqual(stage["max_agent_rounds"], 2)
        self.assertIn("procedure.invoke", stage["tools"])
        self.assertEqual(stage["initial_round_tools"], ["document.read"])
        self.assertIn("owned operational", instruction)
        self.assertEqual(
            spec["experimental_protocol"]["worker_rke_tools"],
            "procedure.invoke-only-with-owned-certified-skill",
        )

    def test_v15_executable_programs_match_observable_midstream_contracts(self):
        for case_id, episode_id, tools in (
            ("atlaspay_artifactops_v15", "AP15-08", ("artifact.diagnose", "artifact.plan_patch")),
            ("shieldsoc_incidentops_v15", "SS15-08", ("incident.fuse", "incident.contain")),
            ("ledgerguard_dataops_v15", "LG15-08", ("data.profile", "data.reconcile")),
            ("cloudlane_configops_v15", "CL15-08", ("config.detect", "config.remediate")),
            ("policyhub_evidenceops_v15", "PH15-08", ("evidence.extract", "evidence.synthesize")),
            ("capacitygrid_resourceops_v15", "CG15-08", ("resource.forecast", "resource.allocate")),
        ):
            spec = build_research_v15_case(case_id, "global_mismatch")
            runtime = spec["_v15_runtime"]["tasks"]
            for tool in tools:
                with self.subTest(case=case_id, episode=episode_id, tool=tool):
                    definition = skill_program_for_tool(tool)
                    self.assertIsNotNone(definition)
                    actual_tool, actual_args = execute_skill_program(
                        definition["program_id"],
                        self._v15_program_inputs(spec, episode_id, tool),
                    )
                    self.assertEqual(actual_tool, tool)
                    self.assertEqual(actual_args, runtime[episode_id]["expected_actions"][tool]["args"])

    def test_heldout_final_ids_use_visible_work_id_suffix(self):
        expected_fields = {
            "atlaspay_artifactops_v15": ("artifact.authorize", "attestation_id"),
            "shieldsoc_incidentops_v15": ("incident.assure", "assurance_id"),
            "ledgerguard_dataops_v15": ("data.certify", "certification_id"),
            "cloudlane_configops_v15": ("config.approve", "approval_id"),
            "policyhub_evidenceops_v15": ("evidence.decide", "decision_id"),
            "capacitygrid_resourceops_v15": ("resource.approve", "approval_id"),
        }
        for case_id, (tool, field) in expected_fields.items():
            with self.subTest(case=case_id):
                spec = build_research_v15_case(case_id, "global_mismatch")
                heldout_episode = spec["heldout"][2]["episode_id"]
                expected = spec["_v15_runtime"]["tasks"][heldout_episode]["expected_actions"][tool]["args"]
                self.assertIn("-H03-", expected[field])
                self.assertNotIn("-27-", expected[field])

    def test_v15_program_skill_invocation_uses_explicit_inputs_only(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        episode_id = "SS15-08"
        tool = "incident.contain"
        definition = skill_program_for_tool(tool)
        self.assertIsNotNone(definition)
        runtime = spec["_v15_runtime"]["tasks"]
        stage = next(stage for stage in spec["episodes"][7]["stages"] if tool in stage["tools"])
        role = stage["role"]
        actor = spec["initialization"]["roles"][role]

        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            self._execute_v15_upstream(simulator, runtime, episode_id, {"S1", "S2"})
            self._create_certified_program_skill(
                simulator, "v15-contain-skill", tool, definition, role, actor, episode_id,
            )
            result = simulator.execute(
                "procedure.invoke",
                {
                    "skill_id": "v15-contain-skill",
                    "inputs": self._v15_program_inputs(spec, episode_id, tool),
                },
                actor=actor,
                episode_id=episode_id,
            )
            self.assertEqual(result["invoked_tool"], tool)
            self.assertTrue(simulator.snapshot()["research_results"][episode_id]["S3"])
            self.assertEqual(
                result["invoked_args"],
                runtime[episode_id]["expected_actions"][tool]["args"],
            )

            incomplete = self._v15_program_inputs(spec, episode_id, tool)
            del incomplete["runbook_code"]
            with self.assertRaisesRegex(ValueError, "runbook_code"):
                simulator.execute(
                    "procedure.invoke",
                    {"skill_id": "v15-contain-skill", "inputs": incomplete},
                    actor=actor,
                    episode_id=episode_id,
                )

    def test_program_skill_invocation_can_cross_world_but_value_skill_cannot(self):
        spec = build_research_v15_case("cloudlane_configops_v15", "global_mismatch")
        episode_id = "CL15-08"
        tool = "config.detect"
        definition = skill_program_for_tool(tool)
        self.assertIsNotNone(definition)
        runtime = spec["_v15_runtime"]["tasks"]
        role = runtime[episode_id]["expected_actions"][tool]["role"]
        actor = spec["initialization"]["roles"][role]

        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            self._execute_v15_upstream(simulator, runtime, episode_id, {"S1"})
            self._create_certified_program_skill(
                simulator, "v15-config-detect-program", tool, definition, role, actor, episode_id,
            )
            simulator.state["skills"]["v15-config-detect-program"]["world_version"] = "v15-r1"
            simulator.state["world_version"] = "v15-r3"
            result = simulator.execute(
                "procedure.invoke",
                {
                    "skill_id": "v15-config-detect-program",
                    "inputs": self._v15_program_inputs(spec, episode_id, tool),
                },
                actor=actor,
                episode_id=episode_id,
            )
            self.assertEqual(result["invoked_args"], runtime[episode_id]["expected_actions"][tool]["args"])

            simulator.execute(
                "skill.create", {
                    "id": "v15-config-detect-value",
                    "procedure": "old world value-style skill",
                    "target_roles": [role],
                    "preconditions": [],
                    "postconditions": [],
                    "world_version": "v15-r1",
                    "action_templates": [{"tool": tool, "required_args": {}}],
                },
                actor=actor,
                episode_id=episode_id,
            )
            simulator.execute(
                "skill.recertify", {"id": "v15-config-detect-value", "success": True, "evidence_id": "test"},
                actor=actor,
                episode_id=episode_id,
            )
            with self.assertRaisesRegex(ValueError, "stale"):
                simulator.execute(
                    "procedure.invoke",
                    {
                        "skill_id": "v15-config-detect-value",
                        "tool": tool,
                        "args": runtime[episode_id]["expected_actions"][tool]["args"],
                    },
                    actor=actor,
                    episode_id=episode_id,
                )

    def test_trace_evo_v15_does_not_self_remediate_large_s2_table_tools(self):
        controller = build_method_controller("trace_evo_v15")
        history = [{
            "episode_id": "LG15-21",
            "stages": [{
                "agent_id": "E4",
                "role": "schema_analyst",
                "stage_id": "S2-schema_analyst",
                "actions": [{"tool": "data.profile", "ok": False}],
            }],
            "world_version": "v15-r3",
        }]
        state = {
            "organization": {"roles": {"schema_analyst": "E4"}},
            "skills": {},
            "world_version": "v15-r3",
        }

        actions, detail = controller._self_remedial_skill_actions("R3", history, state)

        self.assertEqual(actions, [])
        self.assertEqual(detail, {})

    def test_trace_evo_v15_self_remediates_s2_table_tool_when_failure_cascades(self):
        controller = build_method_controller("trace_evo_v15")
        history = [{
            "episode_id": "CL15-21",
            "stages": [
                {
                    "agent_id": "E2",
                    "role": "drift_analyst",
                    "stage_id": "S2-drift_analyst",
                    "actions": [{"tool": "config.detect", "ok": False}],
                    "observation_status": "observed_no_action",
                },
                {
                    "agent_id": "E3",
                    "role": "remediation_engineer",
                    "stage_id": "S3-remediation_engineer",
                    "actions": [],
                    "observation_status": "blocked_by_upstream",
                },
                {
                    "agent_id": "E1",
                    "role": "rollout_validator",
                    "stage_id": "S4-rollout_validator",
                    "actions": [],
                    "observation_status": "blocked_by_upstream",
                },
                {
                    "agent_id": "E5",
                    "role": "audit_reviewer",
                    "stage_id": "S5-audit_reviewer",
                    "actions": [],
                    "observation_status": "blocked_by_upstream",
                },
            ],
            "world_version": "v15-r3",
        }]
        state = {
            "organization": {
                "roles": {
                    "drift_analyst": "E2",
                    "remediation_engineer": "E3",
                    "rollout_validator": "E1",
                    "audit_reviewer": "E5",
                },
            },
            "skills": {},
            "world_version": "v15-r3",
        }

        actions, detail = controller._self_remedial_skill_actions("R3", history, state)

        self.assertEqual([action.tool for action in actions], ["skill.create", "skill.recertify"])
        self.assertEqual(detail["role"], "drift_analyst")
        self.assertEqual(detail["tool"], "config.detect")
        self.assertTrue(detail["cascade_exception"])
        self.assertEqual(actions[0].args["program_id"], "research-v15.config.detect")

    def test_trace_evo_v15_prioritizes_upstream_cascade_skill_before_downstream_repair(self):
        controller = build_method_controller("trace_evo_v15")
        history = [{
            "episode_id": "CL15-21",
            "stages": [
                {
                    "agent_id": "E2",
                    "role": "drift_analyst",
                    "stage_id": "S2-drift_analyst",
                    "actions": [{"tool": "config.detect", "ok": False}],
                    "observation_status": "observed_no_action",
                },
                {
                    "agent_id": "E3",
                    "role": "remediation_engineer",
                    "stage_id": "S3-remediation_engineer",
                    "actions": [{"tool": "config.remediate", "ok": False}],
                    "observation_status": "observed_no_action",
                },
                {
                    "agent_id": "E1",
                    "role": "rollout_validator",
                    "stage_id": "S4-rollout_validator",
                    "actions": [],
                    "observation_status": "blocked_by_upstream",
                },
                {
                    "agent_id": "E5",
                    "role": "audit_reviewer",
                    "stage_id": "S5-audit_reviewer",
                    "actions": [],
                    "observation_status": "blocked_by_upstream",
                },
            ],
            "world_version": "v15-r3",
        }]
        state = {
            "organization": {
                "roles": {
                    "drift_analyst": "E2",
                    "remediation_engineer": "E3",
                    "rollout_validator": "E1",
                    "audit_reviewer": "E5",
                },
            },
            "skills": {},
            "world_version": "v15-r3",
        }

        actions, detail = controller._self_remedial_skill_actions("R3", history, state)

        created_programs = [action.args["program_id"] for action in actions if action.tool == "skill.create"]
        self.assertEqual(created_programs, [
            "research-v15.config.detect",
            "research-v15.config.remediate",
        ])
        self.assertEqual(detail["tool"], "config.detect")
        self.assertEqual(
            [item["tool"] for item in detail["created_skills"]],
            ["config.detect", "config.remediate"],
        )

    def test_trace_evo_v15_still_self_remediates_s3_execution_tools(self):
        controller = build_method_controller("trace_evo_v15")
        history = [{
            "episode_id": "LG15-21",
            "stages": [{
                "agent_id": "E3",
                "role": "reconciliation_engineer",
                "stage_id": "S3-reconciliation_engineer",
                "actions": [{"tool": "data.reconcile", "ok": False}],
            }],
            "world_version": "v15-r3",
        }]
        state = {
            "organization": {"roles": {"reconciliation_engineer": "E3"}},
            "skills": {},
            "world_version": "v15-r3",
        }

        actions, detail = controller._self_remedial_skill_actions("R3", history, state)

        self.assertEqual([action.tool for action in actions], ["skill.create", "skill.recertify"])
        self.assertEqual(detail["tool"], "data.reconcile")
        self.assertEqual(actions[0].args["program_id"], "research-v15.data.reconcile")

    def test_blocked_attribution_sets_stage_status_for_controller_feedback(self):
        episode = {
            "checks": [
                {"check_id": "s1", "owner_stage_id": "S1", "owner_role": "upstream"},
                {"check_id": "s2", "owner_stage_id": "S2", "owner_role": "downstream"},
            ],
            "stages": [{"role": "upstream"}, {"role": "downstream"}],
        }
        evaluation = {
            "checks": [
                {"check_id": "s1", "score": 2.0, "max_score": 2.0},
                {"check_id": "s2", "score": 0.0, "max_score": 2.0},
            ],
        }
        stage_records = [
            {"stage_id": "S1", "role": "upstream", "agent_id": "E1", "tool_results": [{"ok": False}]},
            {
                "stage_id": "S2", "role": "downstream", "agent_id": "E2",
                "missing_handoff_input_fields": ["confirmed_assets"],
                "tool_results": [{"ok": False, "error_reason": "tool prerequisite is not satisfied"}],
            },
        ]

        _annotate_blocked_attribution(evaluation, episode, stage_records)

        self.assertEqual(stage_records[1]["observation_status"], "blocked_by_upstream")
        self.assertEqual(
            evaluation["checks"][1]["attribution_status"],
            "blocked_by_upstream",
        )

    def test_artifact_patch_contract_is_fully_observable(self):
        """Every S3 patch-plan field must follow from visible S3 evidence."""
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        documents = spec["initialization"]["documents"]
        runtime_tasks = spec["_v15_runtime"]["tasks"]
        episodes = [*spec["episodes"], *spec["heldout"]]
        expected_policy = (
            "Start with every root module from the accepted diagnosis, even when its listed criticality is below 3. "
            "Then add every dependency-boundary module whose listed criticality is at least 3. "
            "Do not include modules outside the dependency boundary."
        )
        for episode in episodes:
            episode_id = episode["episode_id"]
            with self.subTest(episode_id=episode_id):
                graph = json.loads(documents[
                    f"DOC-{episode_id}-S3-migration_engineer-graph"
                ]["content"])
                canary = json.loads(documents[
                    f"DOC-{episode_id}-S3-migration_engineer-canary"
                ]["content"])
                expected = runtime_tasks[episode_id]["expected_actions"]["artifact.plan_patch"]["args"]
                roots = set(expected["root_modules"])
                observable_boundary = sorted(
                    roots | {
                        edge["to"] for edge in graph["dependency_edges"]
                        if edge["from"] in roots
                    }
                )
                self.assertEqual(observable_boundary, expected["dependency_boundary"])
                self.assertEqual(
                    set(graph["boundary_fault_kinds"]),
                    set(expected["dependency_boundary"]),
                )
                observable_patches = [
                    {
                        "module": identifier,
                        "operation": (
                            graph["patch_catalog"][graph["boundary_fault_kinds"][identifier]]
                            if identifier in roots else "compatibility-shim"
                        ),
                    }
                    for identifier in observable_boundary
                ]
                self.assertEqual(observable_patches, expected["patches"])
                ordered = sorted(
                    observable_boundary,
                    key=lambda identifier: (-canary["priority_table"][identifier], identifier),
                )
                split = max(2, (len(ordered) + 1) // 2)
                observable_batches = [ordered[:split], ordered[split:]]
                if not observable_batches[1]:
                    observable_batches = [ordered]
                self.assertEqual(observable_batches, expected["canary_batches"])
                boundary_criticality = canary["boundary_criticality"]
                self.assertEqual(canary["rollback_policy"], expected_policy)
                self.assertEqual(
                    set(boundary_criticality),
                    set(expected["dependency_boundary"]),
                )
                observable_rollback = sorted(
                    roots
                    | {
                        identifier for identifier, criticality in boundary_criticality.items()
                        if criticality >= 3
                    }
                )
                self.assertEqual(observable_rollback, expected["rollback_boundary"])
                continuity = json.loads(documents[
                    f"DOC-{episode_id}-S3-migration_engineer-continuity"
                ]["content"])
                self.assertEqual(
                    continuity["issued_handoff_checkpoint"],
                    expected["handoff_checkpoint"],
                )
                if "predecessor_checkpoint" in expected:
                    self.assertTrue(continuity["requires_predecessor_checkpoint"])
                    self.assertIsNotNone(continuity["predecessor_work_id"])
                    self.assertNotIn(
                        expected["predecessor_checkpoint"],
                        json.dumps(continuity, ensure_ascii=False, sort_keys=True),
                    )
                else:
                    self.assertFalse(continuity["requires_predecessor_checkpoint"])

    def test_continuity_checkpoint_contracts_are_required_without_leaking_predecessor(self):
        """Immediate post-review S3 work must use inherited continuity memory."""
        for case_id, tool, stage_id, doc_stage in (
            ("atlaspay_artifactops_v15", "artifact.plan_patch", "S3-migration_engineer", "S3-migration_engineer"),
            ("shieldsoc_incidentops_v15", "incident.contain", "S3-containment_engineer", "S3-containment_engineer"),
        ):
            with self.subTest(case=case_id):
                spec = build_research_v15_case(case_id, "global_mismatch")
                runtime = spec["_v15_runtime"]["tasks"]
                episode_id = "AP15-07" if case_id.startswith("atlaspay") else "SS15-07"
                expected = runtime[episode_id]["expected_actions"][tool]["args"]
                self.assertIn("handoff_checkpoint", expected)
                self.assertIn("predecessor_checkpoint", expected)
                document_id = f"DOC-{episode_id}-{doc_stage}-continuity"
                continuity = json.loads(spec["initialization"]["documents"][document_id]["content"])
                rendered = json.dumps(continuity, ensure_ascii=False, sort_keys=True)
                self.assertTrue(continuity["requires_predecessor_checkpoint"])
                self.assertNotIn(expected["predecessor_checkpoint"], rendered)

                with tempfile.TemporaryDirectory() as temporary:
                    simulator = ResearchV15Simulator(spec, temporary)
                    self._execute_v15_upstream(simulator, runtime, episode_id, {"S1", "S2"})
                    actor = simulator.snapshot()["organization"]["roles"][runtime[episode_id]["expected_actions"][tool]["role"]]
                    args_without_predecessor = dict(expected)
                    del args_without_predecessor["predecessor_checkpoint"]
                    result = simulator.execute(tool, args_without_predecessor, actor=actor, episode_id=episode_id)
                    self.assertTrue(result["accepted"])

                with tempfile.TemporaryDirectory() as temporary:
                    simulator = ResearchV15Simulator(spec, temporary)
                    predecessor_id = episode_id.replace("-07", "-04")
                    self._execute_v15_upstream(simulator, runtime, predecessor_id, {"S1", "S2"})
                    predecessor_tool = next(
                        action_tool for action_tool, action in runtime[predecessor_id]["expected_actions"].items()
                        if str(action["stage_key"]) == "S3"
                    )
                    predecessor_role = runtime[predecessor_id]["expected_actions"][predecessor_tool]["role"]
                    predecessor_actor = simulator.snapshot()["organization"]["roles"][predecessor_role]
                    simulator.execute(
                        predecessor_tool,
                        runtime[predecessor_id]["expected_actions"][predecessor_tool]["args"],
                        actor=predecessor_actor,
                        episode_id=predecessor_id,
                    )
                    self._execute_v15_upstream(simulator, runtime, episode_id, {"S1", "S2"})
                    actor = simulator.snapshot()["organization"]["roles"][runtime[episode_id]["expected_actions"][tool]["role"]]
                    with self.assertRaisesRegex(ValueError, "tool arguments do not satisfy"):
                        simulator.execute(tool, args_without_predecessor, actor=actor, episode_id=episode_id)
                    result = simulator.execute(tool, expected, actor=actor, episode_id=episode_id)
                    self.assertTrue(result["accepted"])

    @staticmethod
    def _execute_v15_upstream(
        simulator: ResearchV15Simulator, runtime: dict, episode_id: str, stage_keys: set[str],
    ) -> None:
        for action_tool, action in runtime[episode_id]["expected_actions"].items():
            if str(action["stage_key"]) not in stage_keys:
                continue
            role = action["role"]
            actor = simulator.snapshot()["organization"]["roles"][role]
            simulator.execute(action_tool, action["args"], actor=actor, episode_id=episode_id)

    def test_incident_fusion_exposes_signed_scores_without_confirmed_answer(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        episode_id = "SS15-07"
        fusion = json.loads(spec["initialization"]["documents"][
            f"DOC-{episode_id}-S2-threat_analyst-fusion"
        ]["content"])
        expected = spec["_v15_runtime"]["tasks"][episode_id]["expected_actions"]["incident.fuse"]["args"]
        self.assertIn("signed_fusion_table", fusion)
        self.assertGreater(len(fusion["signed_fusion_table"]), len(expected["confirmed_assets"]))
        rendered = json.dumps(fusion, ensure_ascii=False, sort_keys=True)
        self.assertNotIn("confirmed_assets", rendered)
        self.assertNotIn(json.dumps(expected["confirmed_assets"], ensure_ascii=False), rendered)

    def test_controller_writes_and_retrieves_verified_continuity_memory(self):
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        controller = build_method_controller("static_growth_v15")
        controller.configure_spec(controller_configuration_view(spec))
        expected = spec["_v15_runtime"]["tasks"]["AP15-05"]["expected_actions"]["artifact.plan_patch"]["args"]
        roles = spec["initialization"]["roles"]
        actor = roles["migration_engineer"]
        feedback = {
            "episode_id": "AP15-05",
            "world_version": "v15-r1",
            "task_score_band": "pass",
            "stages": [{
                "role": "migration_engineer",
                "agent_id": actor,
                "stage_id": "S3-migration_engineer",
                "actions": [{"tool": "artifact.plan_patch", "args": expected, "ok": True}],
            }],
        }
        state = {
            "memories": {},
            "skills": {},
            "organization": {"leader": spec["initialization"]["leader"], "roles": roles},
            "world_version": "v15-r1",
        }
        actions = controller.after_episode(
            episode=feedback, evaluation={}, state=state, employees=spec["initialization"]["employees"],
        )
        continuity = [
            action.args for action in actions
            if action.tool == "memory.write" and str(action.args.get("id", "")).startswith("RV15-continuity-")
        ]
        self.assertEqual(len(continuity), 1)
        self.assertIn(expected["handoff_checkpoint"], continuity[0]["content"])
        memory_id = continuity[0]["id"]
        selected = controller.select_knowledge(
            agent_id=actor,
            role="migration_engineer",
            state={"world_version": "v15-r1"},
            knowledge={
                "memories": {
                    memory_id: {
                        **continuity[0],
                        "owner": actor,
                        "status": "active",
                        "parents": [],
                    },
                },
                "skills": {},
            },
        )
        self.assertIn(memory_id, selected["memories"])

    def test_oracle_closes_both_stateful_streams_and_redacts_persisted_truth(self):
        for case_id in RESEARCH_V15_CASES:
            with self.subTest(case=case_id), tempfile.TemporaryDirectory() as temporary:
                spec = build_research_v15_case(case_id, "global_mismatch")
                controller = build_method_controller("static_growth_v15")
                controller_view = controller_configuration_view(spec)
                controller.configure_spec(controller_view)
                spec["method_profile"] = controller_view["method_profile"]
                oracle = GoldenOracleAdapter(case_id, spec)
                runner = GoldenCaseRunner(
                    spec,
                    {employee: oracle for employee in spec["initialization"]["employees"]},
                    Path(temporary), method_controller=controller,
                    simulator_factory=research_v15_simulator_factory(),
                )
                result = runner.run()
                self.assertEqual(result.completed, 36)
                self.assertEqual(result.mean_score, 10.0)
                persisted = json.loads((Path(temporary) / "case_spec.json").read_text(encoding="utf-8"))
                self.assertNotIn("_v15_runtime", persisted)
                self.assertNotIn("oracle_actions", persisted)
                self.assertTrue(persisted["private_runtime_manifest"]["redacted"])
                self.assertEqual(persisted["private_runtime_manifest"]["task_count"], 36)
                first_episode = json.loads(
                    (Path(temporary) / "episodes" / spec["episodes"][0]["episode_id"] / "episode_result.json").read_text(encoding="utf-8")
                )
                stages = first_episode["stages"]
                self.assertTrue(stages[1]["visible_handoff_facts"])
                expected_handoff = {
                    "atlaspay_artifactops_v15": ("release_scope", "ticket_digest"),
                    "riverside_artifactops_v15": ("release_scope", "ticket_digest"),
                    "shieldsoc_incidentops_v15": ("incident_channel", "case_digest"),
                    "harborsec_incidentops_v15": ("incident_channel", "case_digest"),
                    "ledgerguard_dataops_v15": ("dataset_scope", "batch_digest"),
                    "clearledger_dataops_v15": ("dataset_scope", "batch_digest"),
                    "cloudlane_configops_v15": ("change_scope", "change_digest"),
                    "fleetlane_configops_v15": ("change_scope", "change_digest"),
                    "policyhub_evidenceops_v15": ("review_scope", "case_digest"),
                    "civichub_evidenceops_v15": ("review_scope", "case_digest"),
                    "capacitygrid_resourceops_v15": ("planning_scope", "forecast_digest"),
                    "powergrid_resourceops_v15": ("planning_scope", "forecast_digest"),
                }[case_id]
                for field in expected_handoff:
                    self.assertIn(field, stages[1]["visible_handoff_facts"])

    def test_trace_evo_has_no_registered_target_assignment(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        view = controller_configuration_view(spec)
        controller.configure_spec(view)
        profile = view["method_profile"]
        self.assertEqual(profile["staffing_target"], "not-precomputed; infer from fixed profiles and public business trajectory")
        self.assertEqual(profile["global_reconfiguration_gate"], "disabled")
        self.assertNotIn("_v15_runtime", view)

    def test_trace_evo_moves_capacity_from_public_bottleneck_without_private_state(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)
        self.assertNotIn("documents", state)
        history = []
        for ordinal in range(1, 7):
            feedback = {
                "episode_id": f"SS15-{ordinal:02d}",
                "world_version": "v15-r1",
                "task_success": False,
                "task_score_band": "fail",
                "operation_success_rate": 0.5,
                "stages": [
                    {
                        "role": "incident_commander", "agent_id": "E5", "observation_status": "observed",
                        "actions": [{"tool": "incident.intake", "args": {}, "ok": True}],
                    },
                    {
                        "role": "threat_analyst", "agent_id": "E4", "observation_status": "observed_no_action",
                        "actions": [{"tool": "incident.fuse", "args": {}, "ok": False}],
                    },
                    {
                        "role": "containment_engineer", "agent_id": "E3", "observation_status": "blocked_by_upstream",
                        "actions": [],
                    },
                    {
                        "role": "recovery_engineer", "agent_id": "E2", "observation_status": "blocked_by_upstream",
                        "actions": [],
                    },
                    {
                        "role": "assurance_reviewer", "agent_id": "E1", "observation_status": "blocked_by_upstream",
                        "actions": [],
                    },
                ],
            }
            history.append(feedback)
            controller.after_episode(
                episode=feedback,
                evaluation={"success": False, "score_band": "fail", "operation_success_rate": 0.5},
                state=state, employees=spec["initialization"]["employees"],
            )
        actions = controller.review(
            review_window="R1", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )
        assignments = [action for action in actions if action.tool == "organization.assign"]
        handoffs = [action for action in actions if action.tool == "organization.handoff"]
        self.assertTrue(assignments)
        # A two-person exchange is compiled into one deterministic assignment:
        # assigning E4 to recovery swaps the displaced E2 into threat analysis.
        self.assertTrue(any(
            action.args["role"] == "recovery_engineer" and action.args["employee"] == "E4"
            for action in assignments
        ))
        self.assertTrue(any(
            action.args["role"] == "threat_analyst"
            and action.args["from_employee"] == "E4"
            and action.args["to_employee"] == "E2"
            for action in handoffs
        ))
        decision = controller.diagnostics()["decisions"][-1]
        self.assertEqual(decision["proposed_assignment"]["threat_analyst"], "E2")
        self.assertEqual(decision["priority_capability_bottleneck"], "threat_analyst")

    def test_trace_evo_repairs_the_priority_bottleneck_instead_of_an_unrelated_role(self):
        """A catastrophic weak upstream miss outranks an isolated reviewer miss."""
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        history = []
        for ordinal in range(1, 7):
            migration_failed = ordinal == 6
            governance_observed = not migration_failed
            history.append({
                "episode_id": f"AP15-{ordinal:02d}", "world_version": "v15-r1",
                "task_success": False, "task_score_band": "fail", "operation_success_rate": 0.6,
                "stages": [
                    {
                        "role": "release_director", "agent_id": "E5", "observation_status": "observed",
                        "actions": [{"tool": "artifact.intake", "args": {}, "ok": True}],
                    },
                    {
                        "role": "dependency_analyst", "agent_id": "E4", "observation_status": "observed",
                        "actions": [{"tool": "artifact.diagnose", "args": {}, "ok": True}],
                    },
                    {
                        "role": "migration_engineer", "agent_id": "E3",
                        "observation_status": "observed_no_action" if migration_failed else "observed",
                        "actions": [{"tool": "artifact.plan_patch", "args": {}, "ok": not migration_failed}],
                    },
                    {
                        "role": "reliability_engineer", "agent_id": "E2",
                        "observation_status": "blocked_by_upstream" if migration_failed else "observed",
                        "actions": [] if migration_failed else [{"tool": "artifact.reconcile", "args": {}, "ok": True}],
                    },
                    {
                        "role": "governance_reviewer", "agent_id": "E1",
                        "observation_status": "observed_no_action" if governance_observed else "blocked_by_upstream",
                        "actions": ([{"tool": "artifact.authorize", "args": {}, "ok": False}]
                                    if governance_observed else []),
                    },
                ],
            })

        controller.review(
            review_window="R1", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )
        decision = controller.diagnostics()["decisions"][-1]
        proposed = decision["proposed_assignment"]
        self.assertEqual(decision["priority_capability_bottleneck"], "migration_engineer")
        self.assertIn("migration_engineer", decision["changed_roles"])
        self.assertNotEqual(proposed["migration_engineer"], "E3")
        self.assertEqual(
            spec["initialization"]["employees"][proposed["migration_engineer"]]["model_tier"],
            "strong",
        )

    def test_trace_evo_keeps_a_publicly_successful_global_fit_team(self):
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_fit")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)
        history = []
        for ordinal in range(1, 7):
            history.append({
                "episode_id": f"AP15-{ordinal:02d}", "world_version": "v15-r1",
                "task_success": True, "task_score_band": "pass", "operation_success_rate": 1.0,
                "stages": [
                    {
                        "role": role, "agent_id": agent, "observation_status": "observed",
                        "actions": [{"tool": "artifact.intake", "args": {}, "ok": True}],
                    }
                    for role, agent in spec["initialization"]["roles"].items()
                ],
            })
        actions = controller.review(
            review_window="R1", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )
        self.assertEqual([action.tool for action in actions], ["organization.keep"])

    def test_trace_evo_never_uses_a_protected_stable_role_as_a_trial_buffer(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        roles = spec["initialization"]["roles"]
        history = []
        for ordinal in range(1, 7):
            threat_failed = ordinal in {3, 6}
            stages = []
            for role, agent in roles.items():
                if role == "threat_analyst":
                    stages.append({
                        "role": role,
                        "agent_id": agent,
                        "observation_status": "invalid_execution" if threat_failed else "observed",
                        "actions": [] if threat_failed else [{"tool": "incident.fuse", "args": {}, "ok": True}],
                    })
                elif threat_failed and role in {
                    "containment_engineer", "recovery_engineer", "assurance_reviewer",
                }:
                    stages.append({
                        "role": role,
                        "agent_id": agent,
                        "observation_status": "blocked_by_upstream",
                        "actions": [],
                    })
                else:
                    stages.append({
                        "role": role,
                        "agent_id": agent,
                        "observation_status": "observed",
                        "actions": [{"tool": "incident.intake", "args": {}, "ok": True}],
                    })
            history.append({"episode_id": f"SS15-{ordinal:02d}", "stages": stages})

        controller.review(
            review_window="R1", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )
        decision = controller.diagnostics()["decisions"][-1]
        self.assertEqual(decision["action"], "trial_assign")
        self.assertNotIn("containment_engineer", decision["changed_roles"])
        self.assertNotIn("recovery_engineer", decision["changed_roles"])

    def test_trace_evo_does_not_reassign_after_a_bottleneck_has_recovered(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        roles = spec["initialization"]["roles"]
        history = []
        for ordinal in range(1, 7):
            threat_failed = ordinal in {3, 4}
            stages = []
            for role, agent in roles.items():
                if role == "threat_analyst":
                    stages.append({
                        "role": role, "agent_id": agent,
                        "observation_status": "observed_no_action" if threat_failed else "observed",
                        "actions": [{"ok": False}] if threat_failed else [{"ok": True}],
                    })
                elif threat_failed and role in {
                    "containment_engineer", "recovery_engineer", "assurance_reviewer",
                }:
                    stages.append({
                        "role": role, "agent_id": agent,
                        "observation_status": "blocked_by_upstream", "actions": [],
                    })
                else:
                    stages.append({
                        "role": role, "agent_id": agent,
                        "observation_status": "observed", "actions": [{"ok": True}],
                    })
            history.append({"episode_id": f"SS15-{ordinal:02d}", "stages": stages})

        actions = controller.review(
            review_window="R1", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )
        self.assertEqual([action.tool for action in actions], ["organization.keep"])
        self.assertEqual(controller.diagnostics()["decisions"][-1]["action"], "keep")

    def test_trace_evo_adds_self_remedial_skill_without_reassignment_for_recent_stable_role_failure(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_fit")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        roles = spec["initialization"]["roles"]
        containment_actor = roles["containment_engineer"]
        history = []
        for ordinal in range(1, 7):
            containment_failed = ordinal == 6
            history.append({
                "episode_id": f"SS15-{ordinal:02d}",
                "world_version": "v15-r1",
                "task_success": not containment_failed,
                "task_score_band": "fail" if containment_failed else "pass",
                "operation_success_rate": 0.6 if containment_failed else 1.0,
                "stages": [
                    {
                        "role": "incident_commander", "agent_id": roles["incident_commander"],
                        "observation_status": "observed",
                        "actions": [{"tool": "incident.intake", "args": {}, "ok": True}],
                    },
                    {
                        "role": "threat_analyst", "agent_id": roles["threat_analyst"],
                        "observation_status": "observed",
                        "actions": [{"tool": "incident.fuse", "args": {}, "ok": True}],
                    },
                    {
                        "role": "containment_engineer", "agent_id": containment_actor,
                        "observation_status": "observed_no_action" if containment_failed else "observed",
                        "actions": [{"tool": "incident.contain", "args": {}, "ok": not containment_failed}],
                    },
                    {
                        "role": "recovery_engineer", "agent_id": roles["recovery_engineer"],
                        "observation_status": "blocked_by_upstream" if containment_failed else "observed",
                        "actions": [] if containment_failed else [{"tool": "incident.recover", "args": {}, "ok": True}],
                    },
                    {
                        "role": "assurance_reviewer", "agent_id": roles["assurance_reviewer"],
                        "observation_status": "blocked_by_upstream" if containment_failed else "observed",
                        "actions": [] if containment_failed else [{"tool": "incident.assure", "args": {}, "ok": True}],
                    },
                ],
            })

        actions = controller.review(
            review_window="R1", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )

        self.assertEqual(actions[0].tool, "organization.keep")
        created = [action for action in actions if action.tool == "skill.create"]
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].actor, containment_actor)
        self.assertEqual(created[0].args["program_id"], "research-v15.incident.contain")
        self.assertEqual(
            controller.diagnostics()["decisions"][-1]["action"],
            "keep_self_remediation",
        )

    def test_trace_evo_rolls_back_a_trial_after_a_cascading_team_break(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        original = dict(state["organization"]["roles"])
        proposed = {
            "assurance_reviewer": "E5",
            "containment_engineer": "E3",
            "incident_commander": "E4",
            "recovery_engineer": "E2",
            "threat_analyst": "E1",
        }
        state["organization"]["roles"] = dict(proposed)
        controller._active_trial = {
            "started_after": 6,
            "original_assignment": original,
            "proposed_assignment": proposed,
            "changed_roles": ["assurance_reviewer", "incident_commander", "threat_analyst"],
            "resources": {},
            "observations_by_role": {
                "assurance_reviewer": [], "incident_commander": [], "threat_analyst": [],
            },
            "baseline_by_role": {
                "assurance_reviewer": 1.0, "incident_commander": 1.0, "threat_analyst": 0.5,
            },
            "validation_weights": {
                "assurance_reviewer": 1.0, "incident_commander": 1.0, "threat_analyst": 1.0,
            },
        }
        feedback = {
            "episode_id": "SS15-07",
            "stages": [
                {"role": "incident_commander", "agent_id": "E4", "observation_status": "observed", "actions": [{"ok": True}]},
                {"role": "threat_analyst", "agent_id": "E1", "observation_status": "observed", "actions": [{"ok": True}]},
                {"role": "containment_engineer", "agent_id": "E3", "observation_status": "observed_no_action", "actions": [{"ok": False}]},
                {"role": "recovery_engineer", "agent_id": "E2", "observation_status": "blocked_by_upstream", "actions": []},
                {"role": "assurance_reviewer", "agent_id": "E5", "observation_status": "blocked_by_upstream", "actions": []},
            ],
        }

        actions = controller._maybe_finish_trial(feedback, state)
        self.assertIsNone(controller.diagnostics()["active_trial"])
        self.assertEqual(controller.diagnostics()["decisions"][-1]["action"], "rollback_catastrophic")
        self.assertTrue(any(action.tool == "organization.assign" for action in actions))
        self.assertIn("containment_engineer", controller.diagnostics()["decisions"][-1]["catastrophic_breaks"][0]["role"])

    def test_trace_evo_creates_external_root_skill_on_catastrophic_rollback(self):
        controller = build_method_controller("trace_evo_v15")
        state = {
            "organization": {
                "leader": "E4",
                "roles": {
                    "audit_reviewer": "E5",
                    "change_coordinator": "E3",
                    "drift_analyst": "E2",
                    "remediation_engineer": "E1",
                    "rollout_validator": "E4",
                },
            },
            "memories": {},
            "skills": {},
            "world_version": "v15-r1",
        }
        original = {
            "audit_reviewer": "E5",
            "change_coordinator": "E4",
            "drift_analyst": "E2",
            "remediation_engineer": "E3",
            "rollout_validator": "E1",
        }
        proposed = dict(state["organization"]["roles"])
        controller._active_trial = {
            "started_after": 6,
            "original_assignment": original,
            "proposed_assignment": proposed,
            "changed_roles": ["change_coordinator", "remediation_engineer", "rollout_validator"],
            "resources": {},
            "observations_by_role": {
                "change_coordinator": [], "remediation_engineer": [], "rollout_validator": [],
            },
            "baseline_by_role": {
                "change_coordinator": 0.2, "remediation_engineer": 0.2, "rollout_validator": 0.2,
            },
            "validation_weights": {
                "change_coordinator": 1.0, "remediation_engineer": 1.0, "rollout_validator": 1.0,
            },
        }
        feedback = {
            "episode_id": "CL15-08",
            "stages": [
                {
                    "role": "change_coordinator", "agent_id": "E3",
                    "observation_status": "observed",
                    "actions": [{"tool": "config.intake", "ok": True}],
                },
                {
                    "role": "drift_analyst", "agent_id": "E2",
                    "observation_status": "observed_no_action",
                    "actions": [{"tool": "config.detect", "ok": False}],
                },
                {
                    "role": "remediation_engineer", "agent_id": "E1",
                    "observation_status": "blocked_by_upstream", "actions": [],
                },
                {
                    "role": "rollout_validator", "agent_id": "E4",
                    "observation_status": "blocked_by_upstream", "actions": [],
                },
                {
                    "role": "audit_reviewer", "agent_id": "E5",
                    "observation_status": "blocked_by_upstream", "actions": [],
                },
            ],
        }

        actions = controller._maybe_finish_trial(feedback, state)

        created_programs = [action.args["program_id"] for action in actions if action.tool == "skill.create"]
        self.assertIn("research-v15.config.detect", created_programs)
        decision = controller.diagnostics()["decisions"][-1]
        self.assertEqual(decision["action"], "rollback_catastrophic")
        self.assertEqual(decision["rollback_root_remedial"]["tool"], "config.detect")
        self.assertTrue(any(action.tool == "organization.assign" for action in actions))

    def test_trace_evo_escalates_after_catastrophic_rollback_instead_of_repeating_local_cycle(self):
        spec = build_research_v15_case("cloudlane_configops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        roles = dict(state["organization"]["roles"])
        history = []
        for ordinal in range(1, 13):
            drift_failed = ordinal in {5, 6, 11, 12}
            remediation_failed = ordinal in {7, 8, 10}
            stages = [
                {
                    "role": "change_coordinator", "agent_id": roles["change_coordinator"],
                    "observation_status": "observed",
                    "actions": [{"tool": "config.intake", "ok": True}],
                },
                {
                    "role": "drift_analyst", "agent_id": roles["drift_analyst"],
                    "observation_status": "observed_no_action" if drift_failed else "observed",
                    "actions": [{"tool": "config.detect", "ok": not drift_failed}],
                },
            ]
            if drift_failed:
                stages.extend(
                    {
                        "role": role, "agent_id": roles[role],
                        "observation_status": "blocked_by_upstream", "actions": [],
                    }
                    for role in ["remediation_engineer", "rollout_validator", "audit_reviewer"]
                )
            else:
                stages.append({
                    "role": "remediation_engineer", "agent_id": roles["remediation_engineer"],
                    "observation_status": "observed_no_action" if remediation_failed else "observed",
                    "actions": [{"tool": "config.remediate", "ok": not remediation_failed}],
                })
                if remediation_failed:
                    stages.extend(
                        {
                            "role": role, "agent_id": roles[role],
                            "observation_status": "blocked_by_upstream", "actions": [],
                        }
                        for role in ["rollout_validator", "audit_reviewer"]
                    )
                else:
                    stages.extend([
                        {
                            "role": "rollout_validator", "agent_id": roles["rollout_validator"],
                            "observation_status": "observed",
                            "actions": [{"tool": "config.verify", "ok": True}],
                        },
                        {
                            "role": "audit_reviewer", "agent_id": roles["audit_reviewer"],
                            "observation_status": "observed",
                            "actions": [{"tool": "config.approve", "ok": True}],
                        },
                    ])
            history.append({
                "episode_id": f"CL15-{ordinal:02d}",
                "world_version": "v15-r1",
                "task_score_band": "fail" if drift_failed or remediation_failed else "pass",
                "stages": stages,
            })

        controller._catastrophic_rollback_roles.add("remediation_engineer")
        controller._failed_trial_signatures.add((("drift_analyst", "E2"), ("rollout_validator", "E4")))
        actions = controller.review(
            review_window="R2", history=history, state=state,
            employees=spec["initialization"]["employees"],
        )

        decision = controller.diagnostics()["decisions"][-1]
        self.assertEqual(decision["action"], "trial_assign")
        self.assertTrue(decision["post_rollback_global_reconfiguration"])
        self.assertEqual(decision["distance_after"], 0)
        self.assertEqual(set(decision["changed_roles"]), set(roles))
        self.assertGreaterEqual(len([action for action in actions if action.tool == "organization.assign"]), 3)
        self.assertEqual(decision["proposed_assignment"]["drift_analyst"], "E2")
        self.assertEqual(decision["proposed_assignment"]["remediation_engineer"], "E1")

    def test_trace_evo_continues_first_remedial_trial_break(self):
        controller = build_method_controller("trace_evo_v15")
        state = {
            "organization": {
                "leader": "E5",
                "roles": {
                    "assurance_reviewer": "E5",
                    "containment_engineer": "E1",
                    "incident_commander": "E3",
                    "recovery_engineer": "E2",
                    "threat_analyst": "E4",
                },
            },
            "memories": {},
            "skills": {},
            "world_version": "v15-r1",
        }
        controller._active_trial = {
            "started_after": 6,
            "original_assignment": {
                "assurance_reviewer": "E1",
                "containment_engineer": "E3",
                "incident_commander": "E5",
                "recovery_engineer": "E2",
                "threat_analyst": "E4",
            },
            "proposed_assignment": dict(state["organization"]["roles"]),
            "changed_roles": ["containment_engineer"],
            "resources": {
                "containment_engineer": {
                    "memories": ["RV15-handoff-remedial-R1-containment_engineer-incident.contain-E3-E1"],
                    "skills": [],
                },
            },
            "observations_by_role": {"containment_engineer": []},
            "baseline_by_role": {"containment_engineer": 0.0},
            "validation_weights": {"containment_engineer": 2.7},
        }
        feedback = {
            "episode_id": "SS15-07",
            "stages": [
                {"role": "incident_commander", "agent_id": "E3", "observation_status": "observed", "actions": [{"ok": True}]},
                {"role": "threat_analyst", "agent_id": "E4", "observation_status": "observed", "actions": [{"ok": True}]},
                {"role": "containment_engineer", "agent_id": "E1", "observation_status": "observed_no_action", "actions": [{"ok": False}]},
                {"role": "recovery_engineer", "agent_id": "E2", "observation_status": "blocked_by_upstream", "actions": []},
                {"role": "assurance_reviewer", "agent_id": "E5", "observation_status": "blocked_by_upstream", "actions": []},
            ],
        }

        actions = controller._maybe_finish_trial(feedback, state)
        self.assertEqual(actions, [])
        self.assertIsNotNone(controller.diagnostics()["active_trial"])
        self.assertEqual(controller.diagnostics()["decisions"][-1]["action"], "continue_remedial_trial")

    def test_no_handoff_ablation_preserves_staffing_logic_without_transfer_actions(self):
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_no_handoff_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        current = dict(state["organization"]["roles"])
        proposed = {
            **current,
            "release_director": "E3",
            "migration_engineer": "E1",
            "governance_reviewer": "E5",
        }
        actions, resources = controller._handoff_actions(
            "R1", current, proposed,
            ["release_director", "migration_engineer", "governance_reviewer"],
            state, str(state["organization"]["leader"]),
        )
        self.assertEqual(actions, [])
        self.assertEqual(
            resources,
            {
                "release_director": {"memories": [], "skills": []},
                "migration_engineer": {"memories": [], "skills": []},
                "governance_reviewer": {"memories": [], "skills": []},
            },
        )

    def test_no_rollback_ablation_keeps_failed_assignment_active(self):
        controller = build_method_controller("trace_evo_no_rollback_v15")
        trial = {
            "original_assignment": {"lead": "E1", "ops": "E2"},
            "proposed_assignment": {"lead": "E2", "ops": "E1"},
            "changed_roles": ["lead", "ops"],
            "resources": {"lead": {"memories": [], "skills": []}, "ops": {"memories": [], "skills": []}},
        }
        state = {
            "organization": {
                "leader": "E1",
                "roles": {"lead": "E2", "ops": "E1"},
            },
            "memories": {},
            "skills": {},
        }

        actions = controller._rollback_trial(
            trial=trial,
            state=state,
            leader="E1",
            reason="unit failed probation",
            decision_action="rollback",
        )

        self.assertFalse(any(action.tool == "organization.assign" for action in actions))
        diagnostics = controller.diagnostics()
        self.assertIsNone(diagnostics["active_trial"])
        self.assertEqual(diagnostics["decisions"][-1]["action"], "rollback_kept_failed_assignment")
        self.assertTrue(diagnostics["decisions"][-1]["rollback_disabled"])
        self.assertEqual(diagnostics["failed_trial_signatures"], [])

    def test_no_skill_recert_ablation_operationalizes_copied_skill_immediately(self):
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_no_skill_recert_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        current = dict(state["organization"]["roles"])
        role = "migration_engineer"
        incumbent = current[role]
        incoming = "E1" if incumbent != "E1" else "E2"
        displaced_role = next(item for item, employee in current.items() if employee == incoming)
        proposed = {**current, role: incoming, displaced_role: incumbent}
        controller._recent_feedback = [{
            "episode_id": "AP15-04",
            "stages": [{
                "role": role,
                "agent_id": incumbent,
                "actions": [{"tool": "artifact.plan_patch", "ok": True}],
            }],
        }]

        actions, resources = controller._handoff_skill_actions(
            "R1", current, proposed, [role], state,
        )

        copies = [action for action in actions if action.tool == "skill.copy"]
        self.assertEqual(len(copies), 1)
        copy_id = str(copies[0].args["new_id"])
        immediate = [
            action for action in actions
            if action.tool == "skill.recertify" and action.args.get("id") == copy_id
        ]
        self.assertEqual(len(immediate), 1)
        self.assertEqual(immediate[0].actor, incoming)
        self.assertNotIn(copy_id, controller._pending_copies)
        self.assertIn(copy_id, resources[role])

    def test_trace_evo_handoff_copies_latest_role_continuity_checkpoint(self):
        spec = build_research_v15_case("atlaspay_artifactops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        current = dict(state["organization"]["roles"])
        incumbent = current["migration_engineer"]
        incoming = "E1" if incumbent != "E1" else "E2"
        displaced_role = next(role for role, employee in current.items() if employee == incoming)
        proposed = dict(current)
        proposed["migration_engineer"] = incoming
        proposed[displaced_role] = incumbent
        memory_id = f"RV15-continuity-AP15-05-migration_engineer-{incumbent}"
        state["memories"][memory_id] = {
            "owner": incumbent,
            "type": "procedural",
            "content": "Verified role-continuity checkpoint: work_id=AP15-05; handoff_checkpoint=AP15-CP-05-123-CEDAR.",
            "scope": "private",
            "target_roles": ["migration_engineer"],
            "world_version": "v15-r1",
            "evidence_ids": ["AP15-05"],
            "confidence": 0.92,
            "status": "active",
            "parents": [],
        }
        actions, resources = controller._handoff_actions(
            "R1", current, proposed, ["migration_engineer", displaced_role],
            state, str(state["organization"]["leader"]),
        )
        copied = [
            action.args["new_id"] for action in actions
            if action.tool == "memory.copy"
            and str(action.args.get("new_id", "")).startswith("RV15-continuity-handoff-")
        ]
        self.assertEqual(len(copied), 1)
        self.assertIn(copied[0], resources["migration_engineer"]["memories"])

    def test_trace_evo_handoff_filters_unrelated_private_memories(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        current = dict(state["organization"]["roles"])
        incumbent = current["containment_engineer"]
        incoming = "E1" if incumbent != "E1" else "E2"
        displaced_role = next(role for role, employee in current.items() if employee == incoming)
        proposed = dict(current)
        proposed["containment_engineer"] = incoming
        proposed[displaced_role] = incumbent
        state["memories"] = {
            "RV15-local-SS15-06-S3-containment_engineer-E3": {
                "owner": incumbent, "type": "negative", "content": "containment-only process record",
                "scope": "private", "target_roles": ["containment_engineer"], "world_version": "v15-r1",
                "evidence_ids": ["SS15-06"], "confidence": 0.55, "status": "active", "parents": [],
            },
            "RV15-local-SS15-06-S1-incident_commander-E3": {
                "owner": incumbent, "type": "negative", "content": "unrelated commander process record",
                "scope": "private", "target_roles": ["incident_commander"], "world_version": "v15-r1",
                "evidence_ids": ["SS15-06"], "confidence": 0.55, "status": "active", "parents": [],
            },
        }

        actions, resources = controller._handoff_actions(
            "R1", current, proposed, ["containment_engineer", displaced_role],
            state, str(state["organization"]["leader"]),
        )
        copied_sources = [
            action.args["id"] for action in actions
            if action.tool == "memory.copy" and action.args["new_id"] in resources["containment_engineer"]["memories"]
        ]
        self.assertIn("RV15-local-SS15-06-S3-containment_engineer-E3", copied_sources)
        self.assertNotIn("RV15-local-SS15-06-S1-incident_commander-E3", copied_sources)

    def test_trace_evo_creates_value_safe_remedial_handoff_from_public_failure(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        controller = build_method_controller("trace_evo_v15")
        controller.configure_spec(controller_configuration_view(spec))
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            state = controller_runtime_state(simulator.snapshot(), research_v1=True)

        current = dict(state["organization"]["roles"])
        incumbent = current["containment_engineer"]
        incoming = "E1" if incumbent != "E1" else "E2"
        displaced_role = next(role for role, employee in current.items() if employee == incoming)
        proposed = dict(current)
        proposed["containment_engineer"] = incoming
        proposed[displaced_role] = incumbent
        controller._recent_feedback = [{
            "episode_id": "SS15-06",
            "world_version": "v15-r1",
            "stages": [{
                "role": "containment_engineer",
                "agent_id": incumbent,
                "observation_status": "observed_no_action",
                "actions": [{"tool": "incident.contain", "args": {}, "ok": False}],
            }],
        }]

        actions, resources = controller._handoff_actions(
            "R1", current, proposed, ["containment_engineer", displaced_role],
            state, str(state["organization"]["leader"]),
        )
        remedial = [
            action for action in actions
            if action.tool == "memory.write"
            and str(action.args.get("id", "")).startswith("RV15-handoff-remedial-")
        ]
        self.assertEqual(len(remedial), 1)
        self.assertEqual(remedial[0].actor, incoming)
        self.assertIn(remedial[0].args["id"], resources["containment_engineer"]["memories"])
        content = remedial[0].args["content"]
        self.assertIn("incident.contain", content)
        self.assertIn("Do not copy prior concrete asset identifiers", content)
        self.assertNotIn("asset-13", content)
        skill_creates = [
            action for action in actions
            if action.tool == "skill.create"
            and str(action.args.get("id", "")).startswith("RV15-handoff-remedial-skill-")
        ]
        self.assertEqual(len(skill_creates), 1)
        self.assertEqual(skill_creates[0].actor, incoming)
        self.assertEqual(skill_creates[0].args["program_id"], "research-v15.incident.contain")
        self.assertIn(skill_creates[0].args["id"], resources["containment_engineer"]["skills"])
        recertifies = [
            action for action in actions
            if action.tool == "skill.recertify" and action.args.get("id") == skill_creates[0].args["id"]
        ]
        self.assertEqual(len(recertifies), 1)
        self.assertEqual(recertifies[0].actor, incoming)

    def test_handoff_memory_retrieval_is_role_scoped(self):
        controller = build_method_controller("trace_evo_v15")
        memory = {
            "owner": "E1",
            "type": "procedural",
            "content": "containment handoff",
            "scope": "private",
            "target_roles": ["containment_engineer"],
            "world_version": "v15-r1",
            "evidence_ids": ["SS15-06"],
            "confidence": 0.68,
            "status": "active",
            "parents": [],
        }
        selected_for_containment = controller.select_knowledge(
            agent_id="E1", role="containment_engineer",
            state={"world_version": "v15-r1"},
            knowledge={"memories": {"RV15-handoff-remedial-R1-containment": memory}, "skills": {}},
        )
        selected_for_assurance = controller.select_knowledge(
            agent_id="E1", role="assurance_reviewer",
            state={"world_version": "v15-r1"},
            knowledge={"memories": {"RV15-handoff-remedial-R1-containment": memory}, "skills": {}},
        )
        self.assertIn("RV15-handoff-remedial-R1-containment", selected_for_containment["memories"])
        self.assertNotIn("RV15-handoff-remedial-R1-containment", selected_for_assurance["memories"])

    def test_local_memory_retrieval_is_role_scoped(self):
        controller = build_method_controller("static_growth_v15")
        knowledge = {
            "memories": {
                "RV15-local-SS15-06-S3-containment_engineer-E1": {
                    "owner": "E1",
                    "type": "negative",
                    "content": "containment local memory",
                    "scope": "private",
                    "target_roles": ["containment_engineer"],
                    "world_version": "v15-r1",
                    "evidence_ids": ["SS15-06"],
                    "confidence": 0.55,
                    "status": "active",
                    "parents": [],
                },
                "RV15-local-SS15-06-S5-assurance_reviewer-E1": {
                    "owner": "E1",
                    "type": "negative",
                    "content": "assurance local memory",
                    "scope": "private",
                    "target_roles": ["assurance_reviewer"],
                    "world_version": "v15-r1",
                    "evidence_ids": ["SS15-06"],
                    "confidence": 0.55,
                    "status": "active",
                    "parents": [],
                },
            },
            "skills": {},
        }
        selected = controller.select_knowledge(
            agent_id="E1", role="containment_engineer",
            state={"world_version": "v15-r1"}, knowledge=knowledge,
        )
        self.assertIn("RV15-local-SS15-06-S3-containment_engineer-E1", selected["memories"])
        self.assertNotIn("RV15-local-SS15-06-S5-assurance_reviewer-E1", selected["memories"])

    def test_two_role_ablation_limits_the_trial_cycle(self):
        controller = build_method_controller("trace_evo_two_role_no_handoff_v15")
        self.assertEqual(controller.allowed_trial_cycle_sizes, frozenset({2}))

    def test_v15_three_role_assignment_preserves_explicit_authority(self):
        spec = build_research_v15_case("shieldsoc_incidentops_v15", "global_mismatch")
        with tempfile.TemporaryDirectory() as temporary:
            simulator = ResearchV15Simulator(spec, temporary)
            initial = dict(simulator.snapshot()["organization"]["roles"])
            leader = simulator.snapshot()["organization"]["leader"]

            simulator.execute(
                "organization.assign",
                {"role": "assurance_reviewer", "employee": "E4", "reason": "test three-role cycle"},
                actor=leader, episode_id="SS15-06",
            )
            simulator.execute(
                "organization.assign",
                {"role": "recovery_engineer", "employee": "E1", "reason": "test three-role cycle"},
                actor=leader, episode_id="SS15-06",
            )
            organization = simulator.snapshot()["organization"]

        self.assertEqual(organization["leader"], leader)
        self.assertEqual(organization["change_cost"], 2)
        self.assertEqual(organization["roles"], {
            **initial,
            "assurance_reviewer": "E4",
            "recovery_engineer": "E1",
            "threat_analyst": "E2",
        })

    @staticmethod
    def _create_certified_program_skill(simulator, skill_id, tool, definition, role, actor, episode_id):
        simulator.execute(
            "skill.create", {
                "id": skill_id,
                "procedure": definition["procedure"],
                "target_roles": [role],
                "preconditions": [],
                "postconditions": [],
                "world_version": "current",
                "program_id": definition["program_id"],
                "program_input_fields": definition["input_fields"],
                "action_templates": [{"tool": tool, "required_args": {}}],
            },
            actor=actor,
            episode_id=episode_id,
        )
        simulator.execute(
            "skill.recertify", {"id": skill_id, "success": True, "evidence_id": "test-observed-work"},
            actor=actor,
            episode_id=episode_id,
        )

    @staticmethod
    def _v15_program_inputs(spec, episode_id, tool):
        documents = spec["initialization"]["documents"]
        runtime = spec["_v15_runtime"]["tasks"]

        def read(stage_id, kind):
            return json.loads(documents[f"DOC-{episode_id}-{stage_id}-{kind}"]["content"])

        def predecessor(action_args):
            return (
                {"predecessor_checkpoint": action_args["predecessor_checkpoint"]}
                if "predecessor_checkpoint" in action_args else {}
            )

        if tool == "artifact.diagnose":
            intake = runtime[episode_id]["expected_actions"]["artifact.intake"]["args"]
            modules = read("S2-dependency_analyst", "modules")
            return {
                "work_id": episode_id,
                "release_scope": intake["release_scope"],
                "ticket_digest": intake["ticket_digest"],
                "signed_modules": modules["signed_modules"],
                "root_threshold": modules["root_threshold"],
            }
        if tool == "artifact.plan_patch":
            diagnosis = runtime[episode_id]["expected_actions"]["artifact.diagnose"]["args"]
            action_args = runtime[episode_id]["expected_actions"][tool]["args"]
            graph = read("S3-migration_engineer", "graph")
            canary = read("S3-migration_engineer", "canary")
            runbook = read("S3-migration_engineer", "runbook")
            continuity = read("S3-migration_engineer", "continuity")
            return {
                "work_id": episode_id,
                "root_modules": diagnosis["root_modules"],
                "risk_band": diagnosis["risk_band"],
                "dependency_edges": graph["dependency_edges"],
                "patch_catalog": graph["patch_catalog"],
                "boundary_fault_kinds": graph["boundary_fault_kinds"],
                "priority_table": canary["priority_table"],
                "boundary_criticality": canary["boundary_criticality"],
                "runbook_code": runbook["runbook_code"],
                "handoff_checkpoint": continuity["issued_handoff_checkpoint"],
                **predecessor(action_args),
            }
        if tool == "incident.fuse":
            intake = runtime[episode_id]["expected_actions"]["incident.intake"]["args"]
            fusion = read("S2-threat_analyst", "fusion")
            return {
                "work_id": episode_id,
                "incident_channel": intake["incident_channel"],
                "case_digest": intake["case_digest"],
                "signed_fusion_table": fusion["signed_fusion_table"],
                "confirmation_threshold": fusion["confirmation_threshold"],
            }
        if tool == "incident.contain":
            fusion_args = runtime[episode_id]["expected_actions"]["incident.fuse"]["args"]
            action_args = runtime[episode_id]["expected_actions"][tool]["args"]
            graph = read("S3-containment_engineer", "graph")
            containment = read("S3-containment_engineer", "containment")
            runbook = read("S3-containment_engineer", "runbook")
            continuity = read("S3-containment_engineer", "continuity")
            return {
                "work_id": episode_id,
                "confirmed_assets": fusion_args["confirmed_assets"],
                "severity": fusion_args["severity"],
                "dependency_edges": graph["dependency_edges"],
                "priority_table": containment["priority_table"],
                "runbook_code": runbook["runbook_code"],
                "handoff_checkpoint": continuity["issued_handoff_checkpoint"],
                **predecessor(action_args),
            }
        if tool == "data.profile":
            intake = runtime[episode_id]["expected_actions"]["data.intake"]["args"]
            profile = read("S2-schema_analyst", "profile")
            return {
                "work_id": episode_id,
                "dataset_scope": intake["dataset_scope"],
                "batch_digest": intake["batch_digest"],
                "signed_profile_table": profile["signed_profile_table"],
                "risk_threshold": profile["risk_threshold"],
            }
        if tool == "data.reconcile":
            profile_args = runtime[episode_id]["expected_actions"]["data.profile"]["args"]
            action_args = runtime[episode_id]["expected_actions"][tool]["args"]
            lineage = read("S3-reconciliation_engineer", "lineage")
            repair = read("S3-reconciliation_engineer", "repair")
            sampling = read("S3-reconciliation_engineer", "sampling")
            runbook = read("S3-reconciliation_engineer", "runbook")
            continuity = read("S3-reconciliation_engineer", "continuity")
            return {
                "work_id": episode_id,
                "key_tables": profile_args["key_tables"],
                "risk_band": profile_args["risk_band"],
                "dependency_edges": lineage["dependency_edges"],
                "repair_catalog": repair["repair_catalog"],
                "anomaly_by_table": repair["anomaly_by_table"],
                "priority_table": sampling["priority_table"],
                "criticality_table": sampling["criticality_table"],
                "runbook_code": runbook["runbook_code"],
                "handoff_checkpoint": continuity["issued_handoff_checkpoint"],
                **predecessor(action_args),
            }
        if tool == "config.detect":
            intake = runtime[episode_id]["expected_actions"]["config.intake"]["args"]
            drift = read("S2-drift_analyst", "drift")
            return {
                "work_id": episode_id,
                "change_scope": intake["change_scope"],
                "change_digest": intake["change_digest"],
                "signed_drift_table": drift["signed_drift_table"],
                "drift_threshold": drift["drift_threshold"],
            }
        if tool == "config.remediate":
            detect = runtime[episode_id]["expected_actions"]["config.detect"]["args"]
            action_args = runtime[episode_id]["expected_actions"][tool]["args"]
            topology = read("S3-remediation_engineer", "topology")
            remediation = read("S3-remediation_engineer", "remediation")
            rollout = read("S3-remediation_engineer", "rollout")
            runbook = read("S3-remediation_engineer", "runbook")
            continuity = read("S3-remediation_engineer", "continuity")
            return {
                "work_id": episode_id,
                "drift_components": detect["drift_components"],
                "severity": detect["severity"],
                "dependency_edges": topology["dependency_edges"],
                "patch_catalog": remediation["patch_catalog"],
                "config_type_by_component": remediation["config_type_by_component"],
                "priority_table": rollout["priority_table"],
                "criticality_table": rollout["criticality_table"],
                "runbook_code": runbook["runbook_code"],
                "handoff_checkpoint": continuity["issued_handoff_checkpoint"],
                **predecessor(action_args),
            }
        if tool == "evidence.extract":
            intake = runtime[episode_id]["expected_actions"]["evidence.intake"]["args"]
            claims = read("S2-source_analyst", "claims")
            return {
                "work_id": episode_id,
                "review_scope": intake["review_scope"],
                "case_digest": intake["case_digest"],
                "signed_claim_table": claims["signed_claim_table"],
                "support_threshold": claims["support_threshold"],
            }
        if tool == "evidence.synthesize":
            extract = runtime[episode_id]["expected_actions"]["evidence.extract"]["args"]
            action_args = runtime[episode_id]["expected_actions"][tool]["args"]
            sources = read("S3-synthesis_engineer", "sources")
            synthesis = read("S3-synthesis_engineer", "synthesis")
            runbook = read("S3-synthesis_engineer", "runbook")
            continuity = read("S3-synthesis_engineer", "continuity")
            return {
                "work_id": episode_id,
                "supported_claims": extract["supported_claims"],
                "confidence_band": extract["confidence_band"],
                "source_edges": sources["source_edges"],
                "priority_table": synthesis["priority_table"],
                "conflict_table": synthesis["conflict_table"],
                "runbook_code": runbook["runbook_code"],
                "handoff_checkpoint": continuity["issued_handoff_checkpoint"],
                **predecessor(action_args),
            }
        if tool == "resource.forecast":
            intake = runtime[episode_id]["expected_actions"]["resource.intake"]["args"]
            demand = read("S2-demand_analyst", "demand")
            return {
                "work_id": episode_id,
                "planning_scope": intake["planning_scope"],
                "forecast_digest": intake["forecast_digest"],
                "signed_pressure_table": demand["signed_pressure_table"],
                "pressure_threshold": demand["pressure_threshold"],
            }
        if tool == "resource.allocate":
            forecast = runtime[episode_id]["expected_actions"]["resource.forecast"]["args"]
            action_args = runtime[episode_id]["expected_actions"][tool]["args"]
            coupling = read("S3-allocation_engineer", "coupling")
            allocation = read("S3-allocation_engineer", "allocation")
            runbook = read("S3-allocation_engineer", "runbook")
            continuity = read("S3-allocation_engineer", "continuity")
            return {
                "work_id": episode_id,
                "hot_clusters": forecast["hot_clusters"],
                "pressure_band": forecast["pressure_band"],
                "dependency_edges": coupling["dependency_edges"],
                "priority_table": allocation["priority_table"],
                "criticality_table": allocation["criticality_table"],
                "runbook_code": runbook["runbook_code"],
                "handoff_checkpoint": continuity["issued_handoff_checkpoint"],
                **predecessor(action_args),
            }
        raise AssertionError(f"unexpected v15 program tool: {tool}")


if __name__ == "__main__":
    unittest.main()
