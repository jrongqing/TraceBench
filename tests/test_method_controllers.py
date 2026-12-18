from __future__ import annotations

from pathlib import Path
import json
import tempfile
import unittest

from tracebench.method_controllers import METHOD_NAMES, PrivateExperienceController, build_method_controller
from tracebench.scenario_suite import build_suite_case
from tracebench.suite_runner import run_suite_method_oracle


class MethodControllerTests(unittest.TestCase):
    def test_every_registered_method_has_an_independent_controller(self):
        classes = {type(build_method_controller(name)) for name in METHOD_NAMES}
        self.assertEqual(len(classes), len(METHOD_NAMES))

    def test_private_experience_forces_private_scope(self):
        controller = PrivateExperienceController()
        tool, args = controller.normalize_agent_action(
            "memory.write", {"id": "m", "content": "x", "scope": "team", "target_roles": ["leader"]}, "E1",
        )
        self.assertEqual(tool, "memory.write")
        self.assertEqual(args["scope"], "private")
        self.assertEqual(args["target_roles"], [])
        with self.assertRaises(ValueError):
            controller.normalize_agent_action("organization.assign", {}, "E1")

    def test_method_profiles_filter_disallowed_stage_tools(self):
        for name in METHOD_NAMES:
            with self.subTest(method=name):
                spec = build_suite_case("shieldsoc", role_seed=71603)
                controller = build_method_controller(name)
                controller.configure_spec(spec)
                exposed = {tool for episode in spec["episodes"] for stage in episode["stages"] for tool in stage["tools"]}
                rke_exposed = {tool for tool in exposed if tool.startswith(("memory.", "skill.", "organization.", "communication.", "permission."))}
                legacy = {"memory.quarantine", "skill.record", "skill.validate", "skill.update", "organization.keep", "organization.update"}
                self.assertLessEqual(rke_exposed - legacy, set(controller.allowed_rke_tools))

    def test_all_methods_complete_a_deterministic_paired_pilot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in METHOD_NAMES:
                with self.subTest(method=name):
                    result = run_suite_method_oracle("shieldsoc", name, root / name, role_seed=71603)
                    self.assertEqual(result.completed, 36)
                    self.assertEqual(result.mean_score, 10.0)
                    metrics = json.loads((root / name / "metrics.json").read_text(encoding="utf-8"))
                    self.assertEqual(metrics["protocol"]["method_controller"], name)


if __name__ == "__main__":
    unittest.main()
