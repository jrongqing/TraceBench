from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tracebench.agents import AgentResponse, ScriptedAgentAdapter
from tracebench.memory import MemoryStore
from tracebench.pilot import PilotRunner
from tracebench.reliability import ReliabilityError
from tracebench.templates import build_stream


class PilotRunnerTests(unittest.TestCase):
    def test_persists_resumable_episode_and_deterministic_memory(self) -> None:
        stream = build_stream("MEM", 4101).to_dict()
        stream["episodes"] = stream["episodes"][:1]
        expected = stream["episodes"][0]["truth"]["expected_answer"]

        def handler(request):
            return AgentResponse(
                answer={"value": expected},
                summary={"outcome": request.stage_id, "evidence": []},
                usage={"prompt_tokens": 1, "completion_tokens": 1},
            )

        adapters = {agent: ScriptedAgentAdapter(handler) for agent in ("agent_A", "agent_B", "agent_C")}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pilot"
            store = MemoryStore()
            first = PilotRunner([stream], adapters, store, root, "test_policy").run()
            self.assertTrue(first.ok)
            self.assertEqual(len(first.completed), 1)
            self.assertTrue((root / "memory_audit.jsonl").is_file())
            self.assertEqual(len(store.records), 3)
            self.assertEqual(json.loads((root / "run_manifest.json").read_text())["status"], "completed")

            second = PilotRunner([stream], adapters, store, root, "test_policy").run()
            self.assertTrue(second.ok)
            self.assertEqual(len(second.resumed), 1)
            self.assertEqual(len(store.records), 3)

    def test_failure_manifest_contains_safe_stage_diagnostics(self) -> None:
        stream = build_stream("MEM", 4101).to_dict()
        stream["episodes"] = stream["episodes"][:1]

        def handler(request):
            raise ReliabilityError(
                "timeout", 2, task_id=request.task_id,
                stage_id=request.stage_id, reason_code="request_timeout",
            )

        adapters = {agent: ScriptedAgentAdapter(handler) for agent in ("agent_A", "agent_B", "agent_C")}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pilot"
            result = PilotRunner([stream], adapters, MemoryStore(), root, "test_policy").run()
            failure = json.loads(next(root.rglob("failure.json")).read_text())

        self.assertFalse(result.ok)
        self.assertEqual(failure["error"]["diagnostics"], {
            "attempts": 2,
            "category": "timeout",
            "reason_code": "request_timeout",
            "stage_id": "collect",
        })


if __name__ == "__main__":
    unittest.main()
