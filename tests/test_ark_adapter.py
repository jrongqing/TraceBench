from __future__ import annotations

import json
import errno
import time
import unittest

from tracebench.agents import AgentRequest
from tracebench.ark_adapter import ArkAdapterError, ArkChatAdapter, ResponsesAdapter, adapter_for_base_url, adapter_provider_label
from tracebench.reliability import BudgetGuard, ReliabilityError, RetryingAdapter, RetryPolicy


def _request() -> AgentRequest:
    return AgentRequest(
        agent_id="agent_A",
        role_id="analyst",
        task_id="MEM-4101",
        stage_id="analyze",
        public_goal="Choose the supported conclusion.",
        observation={"current_evidence": ["record-1"]},
        output_schema={"type": "object", "required": ["value"]},
    )


def _chat_response(content: str, *, usage: dict | None = None) -> dict:
    return {
        "status": 200,
        "body": json.dumps(
            {
                "model": "provider-model-id",
                "choices": [{"message": {"content": content}}],
                "usage": usage or {"prompt_tokens": 17, "completion_tokens": 9, "total_tokens": 26},
            }
        ),
        "latency_ms": 42.5,
    }


def _responses_response(content: str, *, usage: dict | None = None, status: str = "completed") -> dict:
    return {
        "status": 200,
        "body": json.dumps(
            {
                "status": status,
                "model": "provider-responses-model-id",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": content}],
                    }
                ],
                "usage": usage or {"input_tokens": 17, "output_tokens": 9, "total_tokens": 26},
            }
        ),
        "latency_ms": 42.5,
    }


class ResponsesAdapterTests(unittest.TestCase):
    def test_request_body_does_not_contain_api_key(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _responses_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        adapter = ResponsesAdapter(
            model="gpt-5.4",
            api_key="secret-api-key",
            base_url="https://example.invalid/v1/codex/proxy",
            transport=transport,
        )
        adapter.run(_request())

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["url"], "https://example.invalid/v1/codex/proxy/responses")
        self.assertEqual(captured[0]["headers"]["Authorization"], "Bearer secret-api-key")
        body = captured[0]["body"]
        self.assertNotIn("api_key", body)
        self.assertNotIn("secret-api-key", json.dumps(body))
        self.assertEqual(body["model"], "gpt-5.4")
        self.assertIn("instructions", body)
        self.assertIn("input", body)
        self.assertEqual(body["max_output_tokens"], 256)

    def test_parses_structured_json_and_maps_usage(self):
        response = _responses_response(
            '{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}',
            usage={
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
                "output_tokens_details": {"reasoning_tokens": 3},
            },
        )
        adapter = ResponsesAdapter(model="gpt-5.4", transport=lambda request: response)

        result = adapter.run(_request())

        self.assertEqual(result.answer, {"value": "supported"})
        self.assertEqual(result.summary["outcome"], "supported")
        self.assertEqual(result.usage["prompt_tokens"], 11)
        self.assertEqual(result.usage["completion_tokens"], 7)
        self.assertEqual(result.usage["total_tokens"], 18)
        self.assertEqual(result.usage["reasoning_tokens"], 3)
        self.assertEqual(result.usage["latency_ms"], 42.5)
        self.assertEqual(result.usage["provider_api"], "responses")
        self.assertEqual(result.usage["response_status"], "completed")
        self.assertEqual(result.usage["response_model"], "provider-responses-model-id")

    def test_compact_response_returns_answer_without_model_generated_summary(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _responses_response('{"value":"supported"}')

        request = AgentRequest(
            agent_id="agent_A", role_id="analyst", task_id="MEM-4101", stage_id="analyze",
            public_goal="Choose the supported conclusion.", observation={"current_evidence": ["record-1"]},
            output_schema={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            compact_response=True,
        )
        result = ResponsesAdapter(model="gpt-5.4", transport=transport).run(request)

        self.assertEqual(result.answer, {"value": "supported"})
        self.assertEqual(result.summary, {"outcome": "structured action response", "evidence": []})
        self.assertNotIn("response_format", captured[0]["body"])

    def test_incomplete_response_is_classified(self):
        adapter = ResponsesAdapter(
            model="gpt-5.4",
            transport=lambda request: _responses_response(
                '{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}',
                status="incomplete",
            ),
        )

        with self.assertRaises(ArkAdapterError) as caught:
            adapter.run(_request())

        self.assertEqual(caught.exception.category, "invalid_response")
        self.assertEqual(caught.exception.reason_code, "response_not_completed")

    def test_base_url_adapter_selection(self):
        self.assertIs(adapter_for_base_url("https://example.invalid/v1/codex/proxy"), ResponsesAdapter)
        self.assertEqual(adapter_provider_label("https://example.invalid/v1/codex/proxy"), "responses-api")
        self.assertIs(adapter_for_base_url("https://example.invalid/api/coding/v3"), ArkChatAdapter)
        self.assertEqual(adapter_provider_label("https://example.invalid/api/coding/v3"), "review-api")


class ArkChatAdapterTests(unittest.TestCase):
    def test_total_wall_clock_timeout_interrupts_slow_transport(self):
        def slow_transport(_request):
            time.sleep(0.2)
            return {"status": 200, "body": "{}"}

        adapter = ArkChatAdapter(transport=slow_transport, timeout=0.02, max_tokens=32)
        with self.assertRaises(ArkAdapterError) as raised:
            adapter.run(_request())
        self.assertEqual(raised.exception.category, "timeout")
        self.assertEqual(raised.exception.reason_code, "request_timeout")

    def test_request_body_does_not_contain_api_key(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        adapter = ArkChatAdapter(model="ep-test-model", api_key="secret-api-key", transport=transport)
        adapter.run(_request())

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["url"], "https://example.invalid/api/coding/v3/chat/completions")
        self.assertEqual(captured[0]["headers"]["Authorization"], "Bearer secret-api-key")
        body = captured[0]["body"]
        self.assertNotIn("api_key", body)
        self.assertNotIn("secret-api-key", json.dumps(body))
        self.assertEqual(body["model"], "ep-test-model")

    def test_thinking_mode_is_explicit_when_configured(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        ArkChatAdapter(model="ep-test-model", thinking="disabled", transport=transport).run(_request())
        self.assertEqual(captured[0]["body"]["thinking"], {"type": "disabled"})

    def test_parses_structured_json_and_records_usage_and_latency(self):
        response = _chat_response(
            '{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}',
            usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        )
        adapter = ArkChatAdapter(model="ep-test-model", transport=lambda request: response)

        result = adapter.run(_request())

        self.assertEqual(result.answer, {"value": "supported"})
        self.assertEqual(result.summary["outcome"], "supported")
        self.assertEqual(result.usage["prompt_tokens"], 11)
        self.assertEqual(result.usage["completion_tokens"], 7)
        self.assertEqual(result.usage["total_tokens"], 18)
        self.assertEqual(result.usage["latency_ms"], 42.5)
        self.assertEqual(result.usage["response_model"], "provider-model-id")

    def test_compact_response_returns_answer_without_model_generated_summary(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _chat_response('{"value":"supported"}')

        request = AgentRequest(
            agent_id="agent_A", role_id="analyst", task_id="MEM-4101", stage_id="analyze",
            public_goal="Choose the supported conclusion.", observation={"current_evidence": ["record-1"]},
            output_schema={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            compact_response=True,
        )
        result = ArkChatAdapter(model="ep-test-model", transport=transport).run(request)

        self.assertEqual(result.answer, {"value": "supported"})
        self.assertEqual(result.summary, {"outcome": "structured action response", "evidence": []})
        schema = captured[0]["body"]["response_format"]["json_schema"]
        self.assertEqual(schema["name"], "tracebench_compact_agent_response")
        self.assertEqual(schema["schema"], request.output_schema)

    def test_minimax_m2_omits_json_schema_response_format(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        ArkChatAdapter(model="minimax-m2.7", thinking="disabled", transport=transport).run(_request())

        self.assertNotIn("response_format", captured[0]["body"])
        self.assertNotIn("thinking", captured[0]["body"])
        system_content = captured[0]["body"]["messages"][0]["content"]
        self.assertIn("The provider will not enforce JSON mode", system_content)

    def test_gpt5_nano_omits_json_schema_response_format(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        ArkChatAdapter(model="gpt-5-nano", thinking="disabled", transport=transport).run(_request())

        self.assertNotIn("response_format", captured[0]["body"])
        self.assertIn("thinking", captured[0]["body"])
        system_content = captured[0]["body"]["messages"][0]["content"]
        self.assertIn("The provider will not enforce JSON mode", system_content)

    def test_gpt54_mini_omits_thinking_parameter(self):
        captured = []

        def transport(request):
            captured.append(request)
            return _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        ArkChatAdapter(model="gpt-5.4-mini", thinking="disabled", transport=transport).run(_request())

        self.assertNotIn("response_format", captured[0]["body"])
        self.assertNotIn("thinking", captured[0]["body"])
        system_content = captured[0]["body"]["messages"][0]["content"]
        self.assertIn("The provider will not enforce JSON mode", system_content)

    def test_minimax_m2_invalid_json_counts_as_empty_action(self):
        adapter = ArkChatAdapter(
            model="minimax-m2.7",
            transport=lambda request: _chat_response(
                "I cannot provide a JSON action here.",
                usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            ),
        )

        result = adapter.run(_request())

        self.assertEqual(result.answer, {"value": {"actions": [], "artifact": ""}})
        self.assertEqual(result.summary, {"outcome": "invalid json empty action", "evidence": []})
        self.assertEqual(result.usage["format_fallback"], "empty_actions")
        self.assertEqual(result.usage["format_fallback_reason"], "model_output_not_json")

    def test_minimax_m3_invalid_json_counts_as_empty_action(self):
        adapter = ArkChatAdapter(
            model="minimax-m3",
            transport=lambda request: _chat_response("not valid JSON"),
        )

        result = adapter.run(_request())

        self.assertEqual(result.answer, {"value": {"actions": [], "artifact": ""}})
        self.assertEqual(result.usage["format_fallback"], "empty_actions")

    def test_parses_a_single_fenced_json_result(self):
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda request: _chat_response(
                '```json\n{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}\n```'
            ),
        )
        self.assertEqual(adapter.run(_request()).answer, {"value": "supported"})

    def test_parses_one_json_object_with_provider_prose_wrapper(self):
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda request: _chat_response(
                'Result follows: {"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}} Done.'
            ),
        )
        self.assertEqual(adapter.run(_request()).answer, {"value": "supported"})

    def test_parses_unique_response_object_with_echoed_schema_noise(self):
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda request: _chat_response(
                'Schema was {"type":"object","properties":{"value":{"type":"string"}}}. '
                'Final answer: {"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}'
            ),
        )
        self.assertEqual(adapter.run(_request()).answer, {"value": "supported"})

    def test_rejects_multiple_response_shaped_objects_in_wrapper(self):
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda request: _chat_response(
                '{"answer":{"value":"a"},"summary":{"outcome":"a","evidence":[]}} '
                '{"answer":{"value":"b"},"summary":{"outcome":"b","evidence":[]}}'
            ),
        )

        with self.assertRaisesRegex(RuntimeError, "Ark model output was not valid JSON"):
            adapter.run(_request())

    def test_compact_parser_accepts_unique_value_object_with_noise(self):
        request = AgentRequest(
            agent_id="agent_A", role_id="analyst", task_id="MEM-4101", stage_id="analyze",
            public_goal="Choose the supported conclusion.", observation={"current_evidence": ["record-1"]},
            output_schema={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            compact_response=True,
        )
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda _request: _chat_response(
                'I will return JSON now. {"value":"supported"}'
            ),
        )

        self.assertEqual(adapter.run(request).answer, {"value": "supported"})

    def test_malformed_model_json_fails_without_exposing_transport_data(self):
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda request: _chat_response("not valid JSON"),
        )

        with self.assertRaisesRegex(RuntimeError, "Ark model output was not valid JSON"):
            adapter.run(_request())

    def test_http_error_fails_without_parsing_body(self):
        adapter = ArkChatAdapter(
            model="ep-test-model",
            transport=lambda request: {"status": 429, "body": "rate limited", "latency_ms": 7.0},
        )

        with self.assertRaisesRegex(RuntimeError, "HTTP status 429"):
            adapter.run(_request())

    def test_timeout_keeps_category_and_retries(self):
        attempts = 0

        def transport(request):
            nonlocal attempts
            attempts += 1
            raise TimeoutError("private transport detail")

        adapter = RetryingAdapter(
            ArkChatAdapter(model="ep-test-model", transport=transport),
            retry_policy=RetryPolicy(max_retries=1),
            budget_guard=BudgetGuard(max_model_requests=2),
        )
        with self.assertRaises(ReliabilityError) as caught:
            adapter.run(_request())

        self.assertEqual(attempts, 2)
        self.assertEqual(caught.exception.category, "timeout")
        self.assertEqual(caught.exception.stage_id, "analyze")
        self.assertEqual([record.will_retry for record in adapter.error_records], [True, False])

    def test_rate_limit_uses_exponential_backoff(self):
        attempts = 0
        sleeps = []

        def transport(request):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return {"status": 429, "body": "rate limited", "latency_ms": 1.0}
            return _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}')

        adapter = RetryingAdapter(
            ArkChatAdapter(model="ep-test-model", transport=transport),
            retry_policy=RetryPolicy(max_retries=2, backoff_seconds=1.0),
            budget_guard=BudgetGuard(max_model_requests=3), sleep=sleeps.append,
        )
        result = adapter.run(_request())

        self.assertEqual(result.answer, {"value": "supported"})
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_os_timeout_keeps_timeout_category(self):
        adapter = RetryingAdapter(
            ArkChatAdapter(
                model="ep-test-model",
                transport=lambda request: (_ for _ in ()).throw(OSError(errno.ETIMEDOUT, "private")),
            ),
            retry_policy=RetryPolicy(max_retries=0),
        )

        with self.assertRaises(ReliabilityError) as caught:
            adapter.run(_request())

        self.assertEqual(caught.exception.category, "timeout")
        self.assertEqual(caught.exception.reason_code, "request_timeout")

    def test_invalid_json_is_classified_and_retried(self):
        responses = iter([
            _chat_response("not valid JSON", usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
            _chat_response('{"answer":{"value":"supported"},"summary":{"outcome":"supported","evidence":[]}}', usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
        ])
        adapter = RetryingAdapter(
            ArkChatAdapter(model="ep-test-model", transport=lambda request: next(responses)),
            retry_policy=RetryPolicy(max_retries=1),
        )

        result = adapter.run(_request())

        self.assertEqual(result.answer, {"value": "supported"})
        self.assertEqual(adapter.error_records[0].category, "invalid_response")
        self.assertEqual(adapter.error_records[0].reason_code, "model_output_not_json")
        self.assertEqual(adapter.budget_usage.tokens, 36)

    def test_length_finish_reason_is_reported_as_truncation(self):
        response = _chat_response("not valid JSON")
        body = json.loads(response["body"])
        body["choices"][0]["finish_reason"] = "length"
        response["body"] = json.dumps(body)
        adapter = ArkChatAdapter(model="ep-test-model", transport=lambda request: response)

        with self.assertRaises(ArkAdapterError) as caught:
            adapter.run(_request())

        self.assertEqual(caught.exception.category, "invalid_response")
        self.assertEqual(caught.exception.reason_code, "output_truncated")



if __name__ == "__main__":
    unittest.main()
