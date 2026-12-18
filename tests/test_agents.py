import unittest

from tracebench.agents import (
    AgentAdapter,
    AgentRequest,
    AgentResponse,
    PublicSummaryValidationError,
    ScriptedAgentAdapter,
    sanitize_public_context,
    validate_public_summary,
)


class AgentRequestResponseTests(unittest.TestCase):
    def test_public_context_strips_nested_deliberative_fields(self):
        state = {
            "evidence": {"item": {"outcome": "kept", "reasoning": "private"}},
            "status": "active",
        }

        sanitized = sanitize_public_context(state)

        self.assertEqual(sanitized, {
            "evidence": {"item": {"outcome": "kept"}}, "status": "active",
        })
        self.assertIn("reasoning", state["evidence"]["item"])

    def make_request(self, **overrides):
        values = {
            "agent_id": "agent_A",
            "role_id": "analyst",
            "task_id": "MEM-4101-01",
            "stage_id": "analyze_decision",
            "public_goal": "Submit a supported decision.",
            "observation": {"current_policy": "v2"},
            "memory": {"prior_result": "v1 was superseded"},
            "artifacts": {"evidence_id": "e-17"},
            "output_schema": {"type": "object", "required": ["decision"]},
        }
        values.update(overrides)
        return AgentRequest(**values)

    def test_request_and_response_copy_structured_inputs(self):
        observation = {"facts": ["policy_v2"]}
        answer = {"decision": "approve"}
        usage = {"input_tokens": 12, "latency_ms": 4.5}
        request = self.make_request(observation=observation)
        response = AgentResponse(
            answer=answer,
            summary={"outcome": "approve", "evidence": ["policy_v2"]},
            usage=usage,
        )

        observation["facts"].append("mutated")
        answer["decision"] = "changed"
        usage["input_tokens"] = 99

        self.assertEqual(request.observation, {"facts": ["policy_v2"]})
        self.assertEqual(response.answer, {"decision": "approve"})
        self.assertEqual(response.usage, {"input_tokens": 12, "latency_ms": 4.5})

    def test_scripted_handler_receives_request_and_returns_response(self):
        request = self.make_request()
        seen_requests = []

        def handler(received_request):
            seen_requests.append(received_request)
            return AgentResponse(
                answer={"decision": "approve"},
                summary={"outcome": "approved", "next_action": "record decision"},
                usage={"requests": 1},
            )

        adapter = ScriptedAgentAdapter(handler)
        response = adapter.run(request)

        self.assertIs(seen_requests[0], request)
        self.assertEqual(response.answer["decision"], "approve")
        self.assertIsInstance(adapter, AgentAdapter)

    def test_scripted_handler_must_return_agent_response(self):
        adapter = ScriptedAgentAdapter(lambda request: {"decision": "approve"})

        with self.assertRaisesRegex(TypeError, "AgentResponse"):
            adapter.run(self.make_request())


class PublicOutputValidationTests(unittest.TestCase):
    def test_public_summary_accepts_only_auditable_fields_and_copies_values(self):
        evidence = {"sources": ["policy_v2"]}
        summary = validate_public_summary(
            {
                "outcome": "approve",
                "evidence": evidence,
                "limitations": "No production execution.",
                "next_action": "record the decision",
            }
        )
        evidence["sources"].append("mutated")

        self.assertEqual(summary["evidence"], {"sources": ["policy_v2"]})

    def test_response_rejects_empty_or_non_mapping_public_structures(self):
        with self.assertRaises(PublicSummaryValidationError):
            AgentResponse(answer={"decision": "approve"}, summary={})

        with self.assertRaises(PublicSummaryValidationError):
            validate_public_summary([])

        with self.assertRaises(TypeError):
            AgentResponse(answer=[], summary={"outcome": "approve"})

        with self.assertRaises(TypeError):
            AgentRequest(
                agent_id="agent_A",
                role_id="analyst",
                task_id="MEM-4101-01",
                stage_id="analyze_decision",
                public_goal="Submit a supported decision.",
                observation=None,
            )

    def test_response_rejects_non_public_deliberation_and_non_json_values(self):
        for invalid_summary in (
            {"private_notes": "do not persist"},
            {"evidence": {"chain_of_thought": "hidden rationale"}},
            {"evidence": {"items": [{"scratchpad": "hidden work"}]}},
            {"outcome": object()},
        ):
            with self.subTest(summary=invalid_summary):
                with self.assertRaises(PublicSummaryValidationError):
                    AgentResponse(answer={"decision": "approve"}, summary=invalid_summary)

    def test_usage_must_be_json_compatible_mapping(self):
        with self.assertRaises(TypeError):
            AgentResponse(
                answer={"decision": "approve"},
                summary={"outcome": "approved"},
                usage=[("input_tokens", 3)],
            )

        with self.assertRaises(PublicSummaryValidationError):
            AgentResponse(
                answer={"decision": "approve"},
                summary={"outcome": "approved"},
                usage={"raw": b"not json"},
            )


if __name__ == "__main__":
    unittest.main()
