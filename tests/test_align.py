from __future__ import annotations

import unittest

from tracebench.align import (
    compute_role_importance, observed_pair_value_v2, recommend_pair_swap,
    recommend_global_assignment,
)
from tracebench.method_controllers import _assignment_actions, build_method_controller
from tracebench.scenario_suite import build_suite_case


class AlignTests(unittest.TestCase):
    def test_capability_first_declares_soft_experience_and_two_role_trials(self):
        spec = build_suite_case("atlaspay")
        controller = build_method_controller("capability_first_global_align_v0_1")
        controller.configure_spec(spec)

        profile = spec["method_profile"]
        self.assertEqual(profile["primary_matching_signal"], "role_capability_demand_x_fixed_agent_capacity")
        self.assertFalse(profile["role_experience_is_hard_gate"])
        self.assertEqual(profile["maximum_changed_roles_per_trial"], 2)
        self.assertEqual(profile["agent_model_binding"], "fixed_for_full_run")

    def test_capability_first_v02_requires_stage_grounding_and_real_work_recertification(self):
        spec = build_suite_case("atlaspay")
        controller = build_method_controller("capability_first_global_align_v0_2")
        controller.configure_spec(spec)

        profile = spec["method_profile"]
        self.assertEqual(profile["attribution_required"], "stage-grounded-v0.2")
        self.assertEqual(profile["knowledge_version_policy"], "exact-current-world")
        self.assertEqual(profile["handoff_certification"], "successful-real-work-after-copy")
        self.assertEqual(profile["align_policy"]["minimum_role_observations"], 2)
        self.assertEqual(profile["align_policy"]["minimum_trial_success_rate"], 0.75)

        trial = {"delegations": [{
            "role": "engineer", "source": "A1", "receiver": "A2",
            "resources": {"skills": ["source-skill"], "memories": ["source-memory"]},
        }]}
        actions, records = controller._global_commit_copies(trial, "G2", [])
        self.assertEqual([action.tool for action in actions], ["skill.copy", "memory.copy"])
        self.assertNotIn("skill.recertify", [action.tool for action in actions])
        copied_skill = records[0]["copy_id"]
        self.assertEqual(records[0]["certification"], "pending_real_work")
        self.assertIn(copied_skill, controller._pending_recertification)

        state = {
            "organization": {"roles": {"engineer": "A2"}},
            "skills": {copied_skill: {
                "owner": "A2", "status": "candidate", "target_roles": ["engineer"],
            }},
            "memories": {},
        }
        episode = {
            "episode_id": "T7", "title": "real validation", "public_goal": "validate",
            "stages": [{"role": "engineer", "tool_results": [{"tool": "repo.test"}]}],
        }
        evaluation = {"success": True, "checks": [{"check_id": "tests", "passed": True}]}
        follow_up = controller.after_episode(
            episode=episode, evaluation=evaluation, state=state, employees={},
        )
        recertify = [action for action in follow_up if action.tool == "skill.recertify" and action.args["id"] == copied_skill]
        self.assertEqual(len(recertify), 1)
        self.assertEqual(recertify[0].args["evidence_id"], "T7")

    def test_combined_method_enables_both_meetings_and_organization_changes(self):
        spec = build_suite_case("datamesh")
        controller = build_method_controller("capability_first_with_team_sharing_v0_1")
        controller.configure_spec(spec)

        self.assertTrue(controller.organization_changes)
        self.assertTrue(controller.team_meeting_enabled)
        self.assertEqual(spec["task_protocol"]["team_meeting_ordinals"], [6, 12, 18, 24])
        self.assertTrue(controller.should_run_team_meeting(6))
        self.assertFalse(controller.should_run_team_meeting(7))

    def test_global_assignment_can_select_a_three_role_cycle(self):
        roles = {"critical": "A", "review": "B", "support": "C"}
        desired = {"critical": "B", "review": "C", "support": "A"}
        agents = {}
        for agent in roles.values():
            matches = {}
            for role in roles:
                target = desired[role] == agent
                matches[role] = {
                    "global_score": 9.0 if target else 4.0,
                    "overall_capability": 7.0, "catastrophe_rate": 0.0,
                    "uncertainty": 0.2,
                }
            agents[agent] = {"model_tier": "strong" if agent == "B" else "light", "matches": matches}
        decision = recommend_global_assignment({
            "current_roles": roles,
            "role_importance": {"critical": 1.5, "review": 1.0, "support": 0.5},
            "agents": agents,
        })
        self.assertEqual(decision["action"], "global_trial")
        self.assertEqual(decision["winner"]["assignment"], desired)
        self.assertEqual(len(decision["winner"]["changed_roles"]), 3)

    def test_global_v3_has_three_trial_cycles_and_fixed_model_binding(self):
        spec = build_suite_case("atlaspay", role_seed=71602)
        controller = build_method_controller("trace_evo_global_align_v0_3_tx")
        controller.configure_spec(spec)
        self.assertEqual(list(spec["review_windows"].values()), ["G1", "G2", "G3", "G4", "G5", "G6"])
        self.assertEqual(spec["method_profile"]["maximum_natural_work_trials"], 3)
        self.assertEqual(spec["method_profile"]["agent_model_binding"], "fixed_for_full_run")

    def test_global_assignment_actions_reach_target_for_three_role_cycle(self):
        current = {"leader": "A", "builder": "B", "reviewer": "C"}
        target = {"leader": "B", "builder": "C", "reviewer": "A"}

        actions = _assignment_actions(current, target, "A", "test global assignment")
        working = dict(current)
        for action in actions:
            role = action.args["role"]
            employee = action.args["employee"]
            source_role = next(name for name, occupant in working.items() if occupant == employee)
            working[role], working[source_role] = working[source_role], working[role]

        self.assertEqual(working, target)
        self.assertEqual(len(actions), 2)

    def test_global_v3_failed_trial_restores_full_assignment(self):
        controller = build_method_controller("trace_evo_global_align_v0_3_tx")
        controller._role_importance = {"leader": 1.5, "builder": 1.0, "reviewer": 0.5}
        initial = {"leader": "A", "builder": "B", "reviewer": "C"}
        target = {"leader": "B", "builder": "C", "reviewer": "A"}
        controller._active_trial = {
            "started_at": "G1", "history_index": 0,
            "initial_roles": initial, "target_roles": target,
            "changed_roles": list(initial), "assignment_key": ["B", "C", "A"],
            "predicted_gain": 1.0, "optimistic_gain": 1.2, "world_version": "v1",
            "delegations": [],
            "baseline": {
                "weighted_raw_value": 24.0, "weighted_residual_value": 0.0,
                "role_residual_means": {role: 0.0 for role in initial},
                "role_observation_counts": {role: 1 for role in initial},
                "catastrophe_count": 0,
            },
        }
        history = [{
            "episode_id": "T5", "score": 5.0,
            "per_role": {"roles": {
                role: {"normalized_score": 4.0} for role in initial
            }},
        }]
        state = {"organization": {"leader": "B", "roles": target}}

        actions = controller._finalize_global_trial("G2", history, state)
        working = dict(target)
        for action in actions:
            if action.tool != "organization.assign":
                continue
            role = action.args["role"]
            employee = action.args["employee"]
            source_role = next(name for name, occupant in working.items() if occupant == employee)
            working[role], working[source_role] = working[source_role], working[role]

        self.assertEqual(working, initial)
        self.assertEqual(controller._align_decisions[-1]["executed_action"], "rollback")

    def test_global_v3_commit_copies_knowledge_without_model_change(self):
        controller = build_method_controller("trace_evo_global_align_v0_3_tx")
        controller._role_importance = {"critical": 1.0, "support": 1.0}
        controller._active_trial = {
            "started_at": "G1", "history_index": 0,
            "initial_roles": {"critical": "A", "support": "B"},
            "target_roles": {"critical": "B", "support": "A"},
            "changed_roles": ["critical", "support"],
            "assignment_key": ["B", "A"], "predicted_gain": 1.0,
            "optimistic_gain": 1.2, "world_version": "v1",
            "delegations": [{
                "role": "critical", "source": "A", "receiver": "B",
                "resources": {"skills": ["S"], "memories": ["M"]},
            }],
            "baseline": {
                "weighted_raw_value": 10.0, "weighted_residual_value": 0.0,
                "role_residual_means": {"critical": 0.0, "support": 0.0},
                "role_observation_counts": {"critical": 1, "support": 1},
                "catastrophe_count": 0,
            },
        }
        history = [{
            "episode_id": "T5", "score": 7.0,
            "per_role": {"roles": {
                "critical": {"normalized_score": 8.0},
                "support": {"normalized_score": 8.0},
            }},
        }]
        state = {"organization": {
            "leader": "B", "roles": {"critical": "B", "support": "A"},
        }}

        actions = controller._finalize_global_trial("G2", history, state)
        tools = [action.tool for action in actions]

        self.assertEqual(controller._align_decisions[-1]["executed_action"], "commit")
        self.assertIn("skill.copy", tools)
        self.assertIn("skill.recertify", tools)
        self.assertIn("memory.copy", tools)
        self.assertNotIn("skill.transfer", tools)
        self.assertNotIn("memory.transfer", tools)
        self.assertTrue(all("model" not in action.args for action in actions))

    def test_role_importance_is_positive_and_normalized(self):
        spec = build_suite_case("gridbalance", role_seed=71601)
        importance = compute_role_importance(spec)

        self.assertEqual(set(importance), set(spec["initialization"]["roles"]))
        self.assertTrue(all(value > 0 for value in importance.values()))
        self.assertAlmostEqual(sum(importance.values()) / len(importance), 1.0)

    def test_importance_weighted_pair_swap_repairs_critical_bottleneck(self):
        snapshot = {
            "current_roles": {"critical": "lite", "support": "pro"},
            "role_importance": {"critical": 1.8, "support": 0.2},
            "agents": {
                "lite": {"matches": {
                    "critical": {"score": 3.0, "overall_capability": 5.8, "catastrophe_rate": 0.2},
                    "support": {"score": 5.8, "overall_capability": 5.8, "catastrophe_rate": 0.2},
                }},
                "pro": {"matches": {
                    "critical": {"score": 8.5, "overall_capability": 8.0, "catastrophe_rate": 0.0},
                    "support": {"score": 8.0, "overall_capability": 8.0, "catastrophe_rate": 0.0},
                }},
            },
        }

        decision = recommend_pair_swap(snapshot)

        self.assertEqual(decision["action"], "trial_swap")
        self.assertEqual(decision["winner"]["right_agent"], "pro")
        self.assertGreater(decision["winner"]["predicted_gain"], 0.0)

    def test_align_method_declares_fixed_model_binding_and_early_trials(self):
        spec = build_suite_case("atlaspay", role_seed=71601)
        controller = build_method_controller("trace_evo_align_v0_1")
        controller.configure_spec(spec)

        self.assertEqual(spec["method_profile"]["agent_model_binding"], "fixed_for_full_run")
        self.assertEqual(spec["method_profile"]["trial_windows"]["R1"], "start")
        self.assertEqual(spec["method_profile"]["trial_windows"]["R2"], "validate")

    def test_v2_residual_controls_for_episode_difficulty(self):
        history = [{
            "score": 8.0,
            "per_role": {"roles": {
                "critical": {"normalized_score": 10.0},
                "support": {"normalized_score": 6.0},
            }},
        }]

        result = observed_pair_value_v2(history, "critical", "support", {
            "critical": 1.5, "support": 0.5,
        })

        self.assertEqual(result["role_residual_means"], {"critical": 2.0, "support": -2.0})
        self.assertEqual(result["weighted_residual_value"], 2.0)

    def test_failed_pair_is_excluded_from_next_recommendation(self):
        snapshot = {
            "current_roles": {"critical": "lite", "support": "pro"},
            "role_importance": {"critical": 1.8, "support": 0.2},
            "agents": {
                "lite": {"matches": {
                    "critical": {"score": 3.0, "overall_capability": 5.8, "catastrophe_rate": 0.2},
                    "support": {"score": 5.8, "overall_capability": 5.8, "catastrophe_rate": 0.2},
                }},
                "pro": {"matches": {
                    "critical": {"score": 8.5, "overall_capability": 8.0, "catastrophe_rate": 0.0},
                    "support": {"score": 8.0, "overall_capability": 8.0, "catastrophe_rate": 0.0},
                }},
            },
        }

        decision = recommend_pair_swap(
            snapshot, excluded_pairs={("critical", "lite", "support", "pro")},
        )

        self.assertEqual(decision["action"], "keep")

    def test_v2_ablation_profiles_separate_role_and_knowledge_variables(self):
        knowledge_spec = build_suite_case("atlaspay", role_seed=71601)
        knowledge = build_method_controller("align_knowledge_only_v0_2")
        knowledge.configure_spec(knowledge_spec)
        role_spec = build_suite_case("atlaspay", role_seed=71601)
        role = build_method_controller("align_role_only_v0_2")
        role.configure_spec(role_spec)

        self.assertFalse(knowledge_spec["method_profile"]["organization_changes"])
        self.assertTrue(knowledge_spec["method_profile"]["knowledge_growth_enabled"])
        self.assertTrue(role_spec["method_profile"]["organization_changes"])
        self.assertFalse(role_spec["method_profile"]["knowledge_growth_enabled"])
        self.assertFalse(role_spec["method_profile"]["knowledge_handoff_enabled"])

    def test_transactional_trial_delegates_without_mutating_source(self):
        controller = build_method_controller("trace_evo_align_v0_2_tx")
        controller._active_trial = {
            "agent_a": "A", "agent_b": "B", "role_a": "critical", "role_b": "support",
            "resources_a": {"skills": ["S"], "memories": ["M"]},
            "resources_b": {"skills": [], "memories": []},
        }
        state = {
            "skills": {"S": {"owner": "A", "status": "operational", "certifications": {"A": {"success": True}}}},
            "memories": {"M": {"owner": "A", "status": "active", "scope": "role"}},
        }

        selected = controller.select_knowledge(
            agent_id="B", role="critical", state=state, knowledge={"skills": {}, "memories": {}},
        )

        self.assertTrue(selected["skills"]["S"]["temporary_delegation"])
        self.assertTrue(selected["memories"]["M"]["temporary_delegation"])
        self.assertEqual(state["skills"]["S"]["owner"], "A")
        self.assertEqual(state["skills"]["S"]["status"], "operational")
        self.assertEqual(controller._transfer_actions({}, "B", "A", "trial"), [])

    def test_transactional_commit_copies_and_recertifies_for_receiver(self):
        controller = build_method_controller("trace_evo_align_v0_2_tx")
        controller._role_importance = {"critical": 1.0, "support": 1.0}
        controller._active_trial = {
            "started_at": "R1", "history_index": 0,
            "role_a": "critical", "role_b": "support", "agent_a": "A", "agent_b": "B",
            "pair_key": ("critical", "A", "support", "B"), "predicted_gain": 1.0,
            "world_version": "v1",
            "resources_a": {"skills": ["S"], "memories": ["M"]},
            "resources_b": {"skills": [], "memories": []},
            "baseline": {
                "weighted_raw_value": 5.0, "weighted_residual_value": 0.0,
                "role_residual_means": {"critical": 0.0, "support": 0.0},
                "role_observation_counts": {"critical": 1, "support": 1},
                "catastrophe_count": 0,
            },
        }
        history = [{
            "episode_id": "T1", "score": 7.0,
            "per_role": {"roles": {
                "critical": {"normalized_score": 8.0},
                "support": {"normalized_score": 8.0},
            }},
        }]
        state = {"organization": {"leader": "A"}}

        actions = controller._finalize_trial("R2", history, state)
        tools = [action.tool for action in actions]

        self.assertIn("skill.copy", tools)
        self.assertIn("skill.recertify", tools)
        self.assertIn("memory.copy", tools)
        self.assertNotIn("skill.transfer", tools)
        self.assertNotIn("memory.transfer", tools)
        recertify = next(action for action in actions if action.tool == "skill.recertify")
        self.assertEqual(recertify.actor, "B")


if __name__ == "__main__":
    unittest.main()
