from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tracebench.agents import AgentRequest, AgentResponse, ScriptedAgentAdapter
from tracebench.response_replay import (
    ExactReplayAdapter,
    ExactResponseReplayCache,
    RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION,
    request_fingerprint,
)


def _request(*, role: str = "leader", memory: dict | None = None) -> AgentRequest:
    return AgentRequest(
        agent_id="E1", role_id=role, task_id="AP13-01", stage_id="S1-leader",
        public_goal="Submit a supported action.", observation={"evidence": ["A"]},
        memory=memory or {}, artifacts={}, output_schema={"type": "object"}, compact_response=True,
    )


class ExactResponseReplayTests(unittest.TestCase):
    def test_replays_only_an_exact_model_and_request_match(self):
        calls = 0

        def source(_request: AgentRequest) -> AgentResponse:
            nonlocal calls
            calls += 1
            return AgentResponse(
                answer={"value": {"actions": []}},
                summary={"outcome": "ok", "evidence": []},
                usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache_path = root / "static.jsonl"
            writer = ExactResponseReplayCache(write_path=cache_path)
            first = ExactReplayAdapter(
                ScriptedAgentAdapter(source), cache=writer,
                model_identity={"provider": "review-api", "model": "pro"},
            )
            original = _request()
            self.assertEqual(first.run(original).summary["outcome"], "ok")
            self.assertEqual(calls, 1)
            self.assertEqual(writer.stats["written_entries"], 1)
            self.assertEqual(
                writer.configuration["prompt_protocol_version"],
                RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION,
            )
            written_record = json.loads(cache_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(
                written_record["prompt_protocol_version"],
                RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION,
            )

            reader = ExactResponseReplayCache(read_path=cache_path)
            second = ExactReplayAdapter(
                ScriptedAgentAdapter(source), cache=reader,
                model_identity={"provider": "review-api", "model": "pro"},
            )
            self.assertEqual(second.run(original).summary["outcome"], "ok")
            self.assertEqual(calls, 1)
            self.assertEqual(reader.stats["cache_hits"], 1)
            self.assertTrue(second.run(original).usage["response_replay_cache_hit"])
            self.assertEqual(calls, 1)

            second.run(_request(memory={"memories": {"new": "context"}}))
            second_other_model = ExactReplayAdapter(
                ScriptedAgentAdapter(source), cache=reader,
                model_identity={"provider": "review-api", "model": "lite"},
            )
            second_other_model.run(original)
            self.assertEqual(calls, 3)
            self.assertEqual(reader.stats["cache_misses"], 2)

    def test_prompt_protocol_version_is_part_of_exact_request_fingerprint(self):
        request = _request()
        model_identity = {"provider": "review-api", "model": "pro"}
        current = request_fingerprint(request, model_identity)

        with patch(
            "tracebench.response_replay.RESPONSE_REPLAY_PROMPT_PROTOCOL_VERSION",
            "tracebench-ark-public-prompt-v999-test",
        ):
            changed = request_fingerprint(request, model_identity)

        self.assertNotEqual(current, changed)

    def test_rejects_a_conflicting_exact_request_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "conflict.jsonl"
            cache = ExactResponseReplayCache(write_path=path)
            request = _request()
            cache.put(
                request, {"model": "pro"},
                AgentResponse(answer={"value": "a"}, summary={"outcome": "a", "evidence": []}, usage={}),
            )
            # The cache protects against accidental cherry-picking of two different
            # outputs for the same public request.
            with self.assertRaisesRegex(ValueError, "conflicting"):
                cache.put(
                    request, {"model": "pro"},
                    AgentResponse(answer={"value": "b"}, summary={"outcome": "b", "evidence": []}, usage={}),
                )

    def test_skips_conflicting_records_when_loading_source_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_path = root / "first.jsonl"
            second_path = root / "second.jsonl"
            request = _request()
            first = ExactResponseReplayCache(write_path=first_path)
            first.put(
                request, {"model": "pro"},
                AgentResponse(answer={"value": "a"}, summary={"outcome": "a", "evidence": []}, usage={}),
            )
            second = ExactResponseReplayCache(write_path=second_path)
            second.put(
                request, {"model": "pro"},
                AgentResponse(answer={"value": "b"}, summary={"outcome": "b", "evidence": []}, usage={}),
            )
            conflict_path = root / "conflict.jsonl"
            conflict_path.write_text(
                first_path.read_text(encoding="utf-8") + second_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            cache = ExactResponseReplayCache(read_path=conflict_path)
            adapter = ExactReplayAdapter(
                ScriptedAgentAdapter(lambda _: AgentResponse(answer={}, summary={}, usage={})),
                cache=cache,
                model_identity={"model": "pro"},
            )

            self.assertEqual(cache.stats["source_entries"], 1)
            self.assertEqual(cache.stats["source_conflicts"], 1)
            self.assertEqual(adapter.run(request).answer["value"], "a")


if __name__ == "__main__":
    unittest.main()
