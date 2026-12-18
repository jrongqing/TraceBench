import unittest

from tracebench.method_controllers import (
    SharedWorkflowMemoryController,
    SkillLibraryTransferController,
)


def _state():
    return {
        "organization": {
            "leader": "A1",
            "roles": {
                "leader": "A1",
                "engineer": "A2",
                "analyst": "A3",
                "operator": "A4",
                "reviewer": "A5",
            },
        },
        "main": {"policy_version": 1, "tool_version": 1},
        "skills": {},
        "memories": {},
    }


def _employees():
    return {
        "A1": {"model_tier": "strong"},
        "A2": {"model_tier": "light"},
        "A3": {"model_tier": "strong"},
        "A4": {"model_tier": "light"},
        "A5": {"model_tier": "light"},
    }


def _episode(number, role="leader", tool="repo.patch", heldout=False):
    return {
        "episode_id": f"T{number}",
        "title": f"Task {number}",
        "public_goal": "complete and verify the operational change",
        "heldout": heldout,
        "stages": [{"role": role, "tool_results": [{"tool": tool}]}],
    }


def _success():
    return {"success": True, "checks": [{"check_id": "C1", "passed": True}]}


class StrongBaselineControllerTests(unittest.TestCase):
    def test_shared_workflow_is_grounded_in_real_trace(self):
        actions = SharedWorkflowMemoryController().after_episode(
            episode=_episode(6), evaluation=_success(), state=_state(), employees=_employees(),
        )
        self.assertEqual([action.tool for action in actions], ["memory.write", "memory.distill"])
        content = actions[0].args["content"]
        self.assertIn("repo.patch", content)
        self.assertIn("C1", content)
        self.assertIn("leader", content)

    def test_skill_receiver_is_not_immediately_recertified(self):
        controller = SkillLibraryTransferController()
        actions = controller.after_episode(
            episode=_episode(6), evaluation=_success(), state=_state(), employees=_employees(),
        )
        receiver_certifications = [
            action for action in actions
            if action.tool == "skill.recertify" and action.actor == "A2"
        ]
        self.assertEqual(receiver_certifications, [])
        self.assertIn("SL-T6-A2", controller._pending_recertification)

    def test_skill_receiver_recertifies_only_after_later_real_work(self):
        controller = SkillLibraryTransferController()
        state = _state()
        controller.after_episode(
            episode=_episode(6), evaluation=_success(), state=state, employees=_employees(),
        )
        state["skills"]["SL-T6-A2"] = {
            "owner": "A2", "status": "candidate", "target_roles": ["leader", "engineer"],
        }
        actions = controller.after_episode(
            episode=_episode(7, role="engineer", tool="tests.run"),
            evaluation=_success(), state=state, employees=_employees(),
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].tool, "skill.recertify")
        self.assertEqual(actions[0].actor, "A2")
        self.assertEqual(actions[0].args["evidence_id"], "T7")

    def test_frozen_task_never_recertifies(self):
        controller = SkillLibraryTransferController()
        state = _state()
        controller._pending_recertification["SL-T6-A2"] = ("engineer", "A2")
        state["skills"]["SL-T6-A2"] = {
            "owner": "A2", "status": "candidate", "target_roles": ["engineer"],
        }
        actions = controller.after_episode(
            episode=_episode(25, role="engineer", tool="tests.run", heldout=True),
            evaluation=_success(), state=state, employees=_employees(),
        )
        self.assertEqual(actions, [])


if __name__ == "__main__":
    unittest.main()
