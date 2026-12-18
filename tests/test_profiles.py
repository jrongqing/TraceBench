from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.method_controllers import build_method_controller
from tracebench.profiles import (
    build_profile_snapshot, evaluate_profile_predictions, recommend_assignment,
    select_profile_knowledge, transferable_resources,
)
from tracebench.scenario_suite import build_suite_case
from tracebench.suite_runner import run_suite_method_oracle


def _state() -> dict:
    return {
        "organization": {
            "roles": {"leader": "E1", "engineer": "E2", "reviewer": "E3", "sre": "E4", "planner": "E5"},
            "leader": "E1", "change_cost": 0,
        },
        "main": {"policy_version": 3, "tool_version": 2},
        "role_cards": {
            "leader": {"archetype": "leader", "responsibilities": [], "critical_failures": []},
            "engineer": {"archetype": "executor", "responsibilities": [], "critical_failures": []},
            "reviewer": {"archetype": "reviewer", "responsibilities": [], "critical_failures": []},
            "sre": {"archetype": "executor", "responsibilities": [], "critical_failures": []},
            "planner": {"archetype": "planner", "responsibilities": [], "critical_failures": []},
        },
        "skills": {}, "memories": {}, "documents": {},
    }


def _employees() -> dict:
    return {
        employee: {"model_tier": "strong" if employee in {"E2", "E4"} else "light", "style": "behavior-only"}
        for employee in ("E1", "E2", "E3", "E4", "E5")
    }


def _history(*, world: str = "policy-v3-tool-v2", engineer: float = 4.0, sre: float = 9.0, count: int = 6) -> list[dict]:
    return [{
        "episode_id": f"X{index:02d}", "world_version": world,
        "per_role": {"roles": {
            "engineer": {"normalized_score": engineer}, "sre": {"normalized_score": sre},
        }},
        "stages": [
            {"role": "engineer", "agent_id": "E2"}, {"role": "sre", "agent_id": "E4"},
        ],
    } for index in range(1, count + 1)]


class ProfileTests(unittest.TestCase):
    def test_controller_state_round_trip_preserves_profile_decisions(self):
        controller = build_method_controller("profile_guided_evolution")
        controller._profile_decisions = [{"review_window": "R2", "executed_action": "schedule_shadow"}]
        controller._shadow_plan = {"role": "reviewer", "candidate": "E3"}
        controller._active_trial = {"role": "reviewer", "incumbent": "E2", "candidate": "E3"}

        restored = build_method_controller("profile_guided_evolution")
        restored.restore_state(controller.snapshot_state())

        self.assertEqual(restored.diagnostics()["decision_count"], 1)
        self.assertEqual(restored.shadow_plan(), {"role": "reviewer", "candidate": "E3"})
        self.assertEqual(restored._active_trial["candidate"], "E3")

    def test_role_family_candidate_must_clear_all_conservative_gates(self):
        state = _state()
        snapshot = build_profile_snapshot(_history(), state, _employees())
        decision = recommend_assignment(snapshot, state)

        self.assertEqual(decision["action"], "assign")
        self.assertEqual(decision["winner"]["role"], "engineer")
        self.assertEqual(decision["winner"]["candidate"], "E4")
        self.assertEqual(decision["winner"]["candidate_match"]["evidence_source"], "role_family")
        self.assertGreaterEqual(decision["winner"]["predicted_net_gain"], 1.0)

    def test_two_isolated_shadow_scores_can_qualify_a_candidate(self):
        history = _history(sre=8.0)
        for index in range(2):
            history[index]["shadow_observations"] = [{
                "agent_id": "E4", "role": "engineer", "normalized_score": 10.0,
            }]
        decision = recommend_assignment(build_profile_snapshot(history, _state(), _employees()), _state())
        self.assertEqual(decision["action"], "assign")
        self.assertEqual(decision["winner"]["candidate"], "E4")
        self.assertEqual(decision["winner"]["candidate_match"]["evidence_source"], "shadow_target_role")

    def test_insufficient_or_old_world_evidence_abstains(self):
        state = _state()
        for history in (
            _history(count=2),
            _history(world="policy-v2-tool-v1"),
        ):
            with self.subTest(history=history[0]["world_version"]):
                decision = recommend_assignment(build_profile_snapshot(history, state, _employees()), state)
                self.assertEqual(decision["action"], "keep")

    def test_critical_failures_block_high_average_candidate(self):
        state = _state()
        history = _history(sre=9.0, count=5)
        history.append({
            "episode_id": "X06", "world_version": "policy-v3-tool-v2",
            "per_role": {"roles": {"engineer": {"normalized_score": 4.0}, "sre": {"normalized_score": 0.0}}},
            "stages": [{"role": "engineer", "agent_id": "E2"}, {"role": "sre", "agent_id": "E4"}],
        })
        decision = recommend_assignment(build_profile_snapshot(history, state, _employees()), state)
        candidate = next(item for item in decision["evaluations"] if item["role"] == "engineer" and item["candidate"] == "E4")
        self.assertFalse(candidate["hard_gates"]["critical_risk"])
        self.assertFalse(candidate["eligible"])

    def test_profile_retrieval_filters_world_and_bounds_context(self):
        knowledge = {
            "skills": {
                "best": {"status": "operational", "target_roles": ["engineer"], "world_version": "policy-v3-tool-v2", "attempts": 4, "successes": 4},
                "second": {"status": "repeatable", "target_roles": ["engineer"], "world_version": "current"},
                "old": {"status": "operational", "target_roles": ["engineer"], "world_version": "policy-v2-tool-v1"},
            },
            "memories": {
                "m1": {"status": "active", "scope": "role", "target_roles": ["engineer"], "world_version": "current", "successful_use_count": 3},
                "m2": {"status": "active", "scope": "team", "world_version": "policy-v3-tool-v2", "successful_use_count": 2},
                "m3": {"status": "active", "scope": "team", "world_version": "current"},
                "old": {"status": "active", "scope": "team", "world_version": "policy-v2-tool-v1", "successful_use_count": 9},
            },
        }
        selected = select_profile_knowledge(knowledge, role="engineer", current_world="policy-v3-tool-v2")
        self.assertEqual(list(selected["skills"]), ["best"])
        self.assertEqual(set(selected["memories"]), {"m1", "m2"})

    def test_initial_and_old_world_knowledge_are_not_transferred_after_regime_change(self):
        state = _state()
        state["skills"] = {
            "old": {"owner": "E2", "status": "operational", "target_roles": ["engineer"], "world_version": "initial", "successes": 9, "attempts": 9},
            "current": {"owner": "E2", "status": "repeatable", "target_roles": ["engineer"], "world_version": "policy-v3-tool-v2", "successes": 2, "attempts": 2},
        }
        state["memories"] = {
            "old": {"owner": "E2", "status": "active", "scope": "private", "world_version": "initial", "successful_use_count": 99},
            "current": {"owner": "E2", "status": "active", "scope": "private", "world_version": "policy-v3-tool-v2", "successful_use_count": 1},
        }

        selected = transferable_resources(
            state, role="engineer", owner="E2", current_world="policy-v3-tool-v2",
        )

        self.assertEqual(selected, {"skills": ["current"], "memories": ["current"]})

    def test_partial_world_scope_must_match_its_declared_dimension(self):
        knowledge = {
            "skills": {
                "policy-current": {"status": "operational", "world_version": "policy-v3"},
                "policy-old": {"status": "operational", "world_version": "policy-v2"},
            },
            "memories": {
                "tool-current": {"status": "active", "scope": "team", "world_version": "tool-v2"},
                "tool-future": {"status": "active", "scope": "team", "world_version": "tool-v3"},
            },
        }

        selected = select_profile_knowledge(
            knowledge, role="engineer", current_world="policy-v3-tool-v2",
        )

        self.assertEqual(list(selected["skills"]), ["policy-current"])
        self.assertEqual(list(selected["memories"]), ["tool-current"])

    def test_frozen_profile_is_evaluated_without_heldout_update(self):
        snapshot = build_profile_snapshot(_history(), _state(), _employees())
        heldout = [{
            "episode_id": "HT01",
            "stages": [{"role": "engineer", "agent_id": "E2"}],
            "evaluation": {"per_role": {"roles": {"engineer": {"normalized_score": 2.0}}}},
        }]
        result = evaluate_profile_predictions(snapshot, heldout)
        self.assertEqual(result["status"], "observed")
        self.assertEqual(result["observation_count"], 1)
        self.assertFalse(result["profile_updated_from_heldout"])
        self.assertGreater(result["mean_absolute_error"], 0.0)

    def test_controller_waits_before_r3_and_writes_profile_artifact(self):
        controller = build_method_controller("profile_guided_evolution")
        actions = controller.review(
            review_window="R1", history=_history(), state=_state(), employees=_employees(),
        )
        self.assertEqual([action.tool for action in actions], ["organization.keep"])

        with tempfile.TemporaryDirectory() as temporary:
            result = run_suite_method_oracle(
                "shieldsoc", "profile_guided_evolution", Path(temporary), role_seed=71603,
            )
            self.assertEqual(result.completed, 36)
            metrics = json.loads((Path(temporary) / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["method_diagnostics"]["profile_version"], "tracebench-profile-v0.1")
            self.assertEqual(metrics["method_diagnostics"]["decision_count"], 4)
            self.assertEqual(metrics["method_diagnostics"]["decisions"][-1]["review_window"], "R4")
            self.assertEqual(metrics["method_diagnostics"]["heldout_prediction_validity"]["status"], "observed")
            self.assertNotIn("latest_snapshot", metrics["method_diagnostics"])
            self.assertTrue((Path(temporary) / "profile_snapshot.json").is_file())
            shadow_episodes = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in (Path(temporary) / "episodes").glob("*/episode_result.json")
                if json.loads(path.read_text(encoding="utf-8")).get("shadow")
            ]
            self.assertGreater(len(shadow_episodes), 0)
            self.assertTrue(all(not record["heldout"] for record in shadow_episodes))
            self.assertTrue(all(record["shadow"]["production_state_mutated"] is False for record in shadow_episodes))

    def test_profile_method_is_available_for_real_suite_configuration(self):
        spec = build_suite_case("atlaspay", role_seed=71601)
        controller = build_method_controller("profile_guided_evolution")
        controller.configure_spec(spec)
        self.assertEqual(spec["method_profile"]["profile_version"], "tracebench-profile-v0.1")
        self.assertEqual(spec["method_profile"]["retrieval_limits"], {"skills": 1, "memories": 2})


if __name__ == "__main__":
    unittest.main()
