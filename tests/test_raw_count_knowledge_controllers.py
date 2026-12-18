from __future__ import annotations

from copy import deepcopy
import unittest

from tracebench.method_controllers import build_method_controller
from tracebench.rke import visible_knowledge
from tracebench.scenario_suite import build_suite_case


METHODS = {
    "raw_count_skill_growth": {"skill.create", "skill.refine", "skill.recertify"},
    "raw_count_memory_growth": {"memory.write"},
    "raw_count_skill_memory": {"skill.create", "skill.refine", "skill.recertify", "memory.write"},
    "raw_count_knowledge_handoff": {
        "skill.create", "skill.refine", "skill.recertify", "skill.transfer",
        "memory.write", "memory.transfer", "organization.handoff",
    },
}


def _state() -> dict:
    return {
        "organization": {
            "roles": {"leader": "E1", "operator": "E2", "reviewer": "E3"},
            "leader": "E1", "change_cost": 0,
        },
        "policy": {"version": 2},
        "tooling": {"version": 3},
        "skills": {},
        "memories": {},
    }


def _episode(episode_id: str = "G01", *, heldout: bool = False) -> dict:
    return {
        "episode_id": episode_id,
        "title": "Reconcile production ledger",
        "public_goal": "Verify the disputed debit against source records.",
        "heldout": heldout,
        "stages": [
            {"role": "operator", "stage_id": "reconcile", "tools": ["ledger.inspect", "ledger.commit"]},
        ],
    }


def _evaluation(*, success: bool = True) -> dict:
    return {
        "success": success,
        "checks": [
            {"check_id": "source_verified", "passed": True},
            {"check_id": "amount_balanced", "passed": success},
            {"check_id": "unrelated_failure", "passed": False},
        ],
    }


def _observe_success(controller, actor: str = "E2") -> None:
    controller.normalize_agent_action("ledger.inspect", {"account": "A-17"}, actor)
    controller.normalize_agent_action("ledger.commit", {"decision": "reject"}, actor)


class RawCountKnowledgeControllerTests(unittest.TestCase):
    def test_skills_require_explicit_owner_transfer(self):
        state = _state()
        state["skills"] = {
            "operator-skill": {
                "owner": "E2", "status": "operational", "target_roles": ["operator"],
            }
        }
        self.assertIn("operator-skill", visible_knowledge(state, "E2")["skills"])
        self.assertNotIn("operator-skill", visible_knowledge(state, "E1")["skills"])
        state["organization"]["roles"]["operator"] = "E1"
        self.assertNotIn("operator-skill", visible_knowledge(state, "E1")["skills"])
        state["skills"]["operator-skill"]["owner"] = "E1"
        self.assertIn("operator-skill", visible_knowledge(state, "E1")["skills"])

    def test_heldout_never_exposes_mutating_knowledge_tools(self):
        controller = build_method_controller("raw_count_knowledge_handoff")
        spec = build_suite_case("shieldsoc", role_seed=71603)
        controller.configure_spec(spec)
        exposed = {
            tool
            for episode in spec["heldout"]
            for stage in episode["stages"]
            for tool in stage["tools"]
        }
        self.assertFalse(exposed & set(controller.allowed_rke_tools))

    def test_registered_controllers_are_separate_and_have_exact_tool_whitelists(self):
        controllers = [build_method_controller(name) for name in METHODS]
        self.assertEqual(len({type(controller) for controller in controllers}), 4)
        for controller in controllers:
            self.assertEqual(set(controller.allowed_rke_tools), METHODS[controller.name])

    def test_skill_and_memory_use_real_completed_episode_evidence(self):
        controller = build_method_controller("raw_count_skill_memory")
        _observe_success(controller)
        actions = controller.after_episode(
            episode=_episode(), evaluation=_evaluation(), state=_state(), employees={},
        )

        create = next(action for action in actions if action.tool == "skill.create")
        memory = next(action for action in actions if action.tool == "memory.write")
        for content in (create.args["procedure"], memory.args["content"]):
            self.assertIn("Reconcile production ledger", content)
            self.assertIn("Verify the disputed debit against source records.", content)
            self.assertIn("source_verified", content)
            self.assertIn("ledger.inspect, ledger.commit", content)
            self.assertNotIn("unrelated_failure", content)
        self.assertEqual(memory.args["evidence_ids"], ["G01"])

    def test_growth_is_bounded_to_one_refinable_skill_per_role_and_one_memory_per_episode(self):
        controller = build_method_controller("raw_count_skill_memory")
        state = _state()
        _observe_success(controller)
        first = controller.after_episode(
            episode=_episode(), evaluation=_evaluation(), state=state, employees={},
        )
        skill = next(action for action in first if action.tool == "skill.create")
        state["skills"][skill.args["id"]] = {
            "owner": "E2", "status": "operational", "target_roles": ["operator"],
        }
        memory = next(action for action in first if action.tool == "memory.write")
        state["memories"][memory.args["id"]] = {
            "owner": "E2", "status": "active", "target_roles": ["operator"],
        }

        _observe_success(controller)
        second = controller.after_episode(
            episode=_episode(), evaluation=_evaluation(), state=state, employees={},
        )
        self.assertEqual([action.tool for action in second].count("skill.refine"), 1)
        self.assertNotIn("skill.create", [action.tool for action in second])
        self.assertNotIn("memory.write", [action.tool for action in second])

    def test_failed_and_heldout_episodes_never_learn_or_leak_observations(self):
        for name in METHODS:
            with self.subTest(method=name):
                controller = build_method_controller(name)
                _observe_success(controller)
                heldout_actions = controller.after_episode(
                    episode=_episode("H01", heldout=True), evaluation=_evaluation(),
                    state=_state(), employees={},
                )
                self.assertEqual(heldout_actions, [])
                growth_without_new_execution = controller.after_episode(
                    episode=_episode("G02"), evaluation=_evaluation(), state=_state(), employees={},
                )
                self.assertEqual(growth_without_new_execution, [])

                _observe_success(controller)
                failed_actions = controller.after_episode(
                    episode=_episode("G03"), evaluation=_evaluation(success=False),
                    state=_state(), employees={},
                )
                self.assertEqual(failed_actions, [])

    def test_r3_handoff_transfers_active_role_knowledge_before_original_update(self):
        controller = build_method_controller("raw_count_knowledge_handoff")
        state = _state()
        state["skills"] = {
            "leader-skill": {"owner": "E1", "status": "operational", "target_roles": ["leader"]},
            "operator-skill": {"owner": "E2", "status": "repeatable", "target_roles": ["operator"]},
            "stale-skill": {"owner": "E1", "status": "retired", "target_roles": ["leader"]},
        }
        state["memories"] = {
            "leader-memory": {"owner": "E1", "status": "active", "target_roles": ["leader"]},
            "operator-memory": {"owner": "E2", "status": "active", "target_roles": ["operator"]},
        }
        employees = {
            "E1": {"model_tier": "light", "style": "coordination"},
            "E2": {"model_tier": "strong", "style": "coordination"},
            "E3": {"model_tier": "medium", "style": "precision reviewer"},
        }
        history = [{"stages": [
            {"agent_id": "E1", "tool_results": [{"ok": False}]},
            {"agent_id": "E2", "tool_results": [{"ok": True}] * 5},
        ]}]

        actions = controller.review(
            review_window="R3", history=history, state=state, employees=employees,
        )
        tools = [action.tool for action in actions]
        update_index = tools.index("organization.update")
        handoff_indexes = [index for index, tool in enumerate(tools) if tool == "organization.handoff"]
        transfer_indexes = [index for index, tool in enumerate(tools) if tool.endswith(".transfer")]
        self.assertTrue(transfer_indexes)
        self.assertTrue(handoff_indexes)
        self.assertLess(max(transfer_indexes), min(handoff_indexes))
        self.assertLess(max(handoff_indexes), update_index)
        self.assertNotIn("stale-skill", {
            action.args.get("id") for action in actions if action.tool == "skill.transfer"
        })
        self.assertEqual(actions[update_index].args["swap_roles"], [["leader", "operator"]])

        swapped = deepcopy(state)
        swapped["organization"]["roles"].update({"leader": "E2", "operator": "E1"})
        swapped["organization"]["leader"] = "E2"
        swapped["skills"]["leader-skill"].update({"owner": "E2", "status": "candidate"})
        swapped["skills"]["operator-skill"].update({"owner": "E1", "status": "candidate"})
        controller.normalize_agent_action("ledger.audit", {}, "E2")
        recertification = controller.after_episode(
            episode={
                **_episode("G02"),
                "stages": [{"role": "leader", "stage_id": "audit", "tools": ["ledger.audit"]}],
            },
            evaluation=_evaluation(), state=swapped, employees=employees,
        )
        inherited = [
            action for action in recertification
            if action.tool == "skill.recertify" and action.args["id"] == "leader-skill"
        ]
        self.assertEqual(len(inherited), 1)
        self.assertEqual(inherited[0].actor, "E2")
        self.assertEqual(inherited[0].args["evidence_id"], "G02")


if __name__ == "__main__":
    unittest.main()
