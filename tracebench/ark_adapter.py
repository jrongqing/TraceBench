"""HTTP model adapters for TRACEBench :class:`AgentAdapter` calls."""

from __future__ import annotations

import json
import errno
from queue import Empty, Queue
import threading
import time
from collections.abc import Mapping
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .agents import AgentRequest, AgentResponse


class ArkAdapterError(RuntimeError):
    """Provider failure with a small, safe category for retry and audit logic."""

    def __init__(
        self, category: str, reason_code: str, message: str,
        *, usage: Mapping[str, Any] | None = None,
    ) -> None:
        self.category = category
        self.reason_code = reason_code
        self.usage = dict(usage) if isinstance(usage, Mapping) else None
        super().__init__(message)


class Transport(Protocol):
    """Minimal injectable HTTP boundary used by :class:`ArkAdapter`."""

    def __call__(self, request: Any) -> Any:
        """Return a response object exposing ``read()`` (and optionally close)."""


def _urlopen_transport(request: Request, timeout: float) -> Any:
    return urlopen(request, timeout=timeout)


class ArkAdapter:
    """Run TRACEBench stages through Ark's OpenAI chat-completions endpoint.

    The adapter deliberately requests only a public result and evidence summary;
    it neither asks for nor stores deliberative traces.
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "doubao-seed-2.0-pro",
        base_url: str = "https://example.invalid/api/coding/v3",
        timeout: float = 45.0,
        max_tokens: int = 256,
        thinking: str | None = None,
        *,
        transport: Transport | None = None,
    ) -> None:
        if not isinstance(api_key, str):
            raise ValueError("api_key must be a non-empty string")
        if not api_key and transport is None:
            raise ValueError("api_key must be a non-empty string")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be positive")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 32:
            raise ValueError("max_tokens must be an integer >= 32")
        if thinking not in {None, "enabled", "disabled", "auto"}:
            raise ValueError("thinking must be enabled, disabled, auto, or None")

        self._api_key = api_key
        self._model = model
        self._url = _chat_completions_url(base_url)
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._thinking = thinking
        self._transport = transport or _urlopen_transport

    def run(self, request: AgentRequest) -> AgentResponse:
        """Execute one stage and return its validated public structured output."""
        system_content = _system_instruction(compact_response=request.compact_response)
        if not _model_supports_json_schema_response_format(self._model):
            system_content += (
                " The provider will not enforce JSON mode for this model. The first "
                "character of your response must be { and the last character must be }. "
                "Return no preface, no code fence, no explanation, and no self-correction text."
            )
        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": system_content,
                },
                {"role": "user", "content": _request_content(request)},
            ],
            "max_tokens": self._max_tokens,
            "temperature": 0,
        }
        if _model_supports_json_schema_response_format(self._model):
            payload["response_format"] = _response_format(
                request.output_schema, compact_response=request.compact_response,
            )
        if self._thinking is not None and _model_supports_thinking_parameter(self._model):
            payload["thinking"] = {"type": self._thinking}
        body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

        started = time.perf_counter()
        try:
            raw_body, transport_latency = self._request_with_deadline(body, headers)
        except HTTPError as exc:
            category = _http_category(exc.code)
            raise ArkAdapterError(
                category, f"http_{exc.code}",
                f"Ark chat-completions request failed with HTTP status {exc.code}",
            ) from None
        except TimeoutError:
            raise ArkAdapterError("timeout", "request_timeout", "Ark chat-completions request timed out") from None
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ArkAdapterError("timeout", "request_timeout", "Ark chat-completions request timed out") from None
            raise ArkAdapterError("network", "url_error", "Ark chat-completions request failed") from None
        except OSError as exc:
            elapsed = time.perf_counter() - started
            if getattr(exc, "errno", None) == errno.ETIMEDOUT or elapsed >= self._timeout * 0.95:
                raise ArkAdapterError("timeout", "request_timeout", "Ark chat-completions request timed out") from None
            raise ArkAdapterError("network", "os_error", "Ark chat-completions request failed") from None
        except ArkAdapterError:
            raise
        except Exception as exc:
            # Do not preserve arbitrary transport text: it could contain request headers.
            raise ArkAdapterError(
                "network", "transport_error",
                f"Ark chat-completions transport failed ({type(exc).__name__})",
            ) from None
        latency_ms = transport_latency if transport_latency is not None else (time.perf_counter() - started) * 1000

        response_json = _decode_json(raw_body, "Ark chat-completions response", "response_not_json")
        finish_reason = _finish_reason(response_json)
        response_usage = _usage(response_json, latency_ms)
        try:
            content = _message_content(response_json)
            result = _decode_model_output(content)
            if request.compact_response:
                answer, summary = _validate_compact_result(result)
            else:
                answer, summary = _validate_result(result)
        except ArkAdapterError as exc:
            if _model_uses_empty_action_fallback(self._model) and exc.category == "invalid_response":
                fallback_usage = dict(response_usage)
                fallback_usage["format_fallback"] = "empty_actions"
                fallback_usage["format_fallback_reason"] = exc.reason_code
                return _empty_action_response(
                    compact_response=request.compact_response,
                    usage=fallback_usage,
                )
            if finish_reason in {"length", "max_tokens"}:
                raise ArkAdapterError(
                    "invalid_response", "output_truncated", str(exc), usage=response_usage,
                ) from None
            exc.usage = response_usage
            raise
        return AgentResponse(
            answer=answer,
            summary=summary,
            usage=response_usage,
        )

    def _request_with_deadline(self, body: bytes, headers: Mapping[str, str]) -> tuple[bytes | str, float | None]:
        """Return by the declared wall-clock deadline even if SSL restarts reads."""
        outcome: Queue[tuple[str, Any]] = Queue(maxsize=1)

        def perform() -> None:
            try:
                outcome.put(("response", self._request(body, headers)))
            except Exception as exc:
                outcome.put(("error", exc))

        worker = threading.Thread(target=perform, name="tracebench-ark-request", daemon=True)
        worker.start()
        try:
            kind, value = outcome.get(timeout=self._timeout)
        except Empty:
            raise TimeoutError("request wall-clock deadline exceeded") from None
        if kind == "error":
            raise value
        return value

    def _request(self, body: bytes, headers: Mapping[str, str]) -> tuple[bytes | str, float | None]:
        if self._transport is _urlopen_transport:
            request = Request(self._url, data=body, headers=dict(headers), method="POST")
            response = self._transport(request, self._timeout)
            try:
                return response.read(), None
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        transport_request = {"url": self._url, "headers": dict(headers), "body": json.loads(body.decode("utf-8"))}
        response = self._transport(transport_request)
        if not isinstance(response, Mapping):
            raise RuntimeError("Ark chat-completions transport returned an invalid response")
        status = response.get("status", 200)
        if status != 200:
            category = _http_category(status) if isinstance(status, int) else "unknown"
            raise ArkAdapterError(
                category, f"http_{status}",
                f"Ark chat-completions request failed with HTTP status {status}",
            )
        return response.get("body", ""), response.get("latency_ms") if isinstance(response.get("latency_ms"), (int, float)) else None


class ResponsesAdapter:
    """Run TRACEBench stages through an OpenAI Responses-compatible endpoint.

    The Provider Codex proxy documented for ``TRACEBENCH_STRONG_LLM_TOKEN`` exposes
    ``/responses`` rather than OpenAI chat-completions.  Keep it as a separate
    adapter so Ark/review-api experiments continue using their original request
    and response contracts.
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "gpt-5.4",
        base_url: str = "https://example.invalid/v1/codex/proxy",
        timeout: float = 45.0,
        max_tokens: int = 256,
        thinking: str | None = None,
        *,
        transport: Transport | None = None,
    ) -> None:
        if not isinstance(api_key, str):
            raise ValueError("api_key must be a non-empty string")
        if not api_key and transport is None:
            raise ValueError("api_key must be a non-empty string")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be positive")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 32:
            raise ValueError("max_tokens must be an integer >= 32")
        if thinking not in {None, "enabled", "disabled", "auto"}:
            raise ValueError("thinking must be enabled, disabled, auto, or None")

        self._api_key = api_key
        self._model = model
        self._url = _responses_url(base_url)
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._thinking = thinking
        self._transport = transport or _urlopen_transport

    def run(self, request: AgentRequest) -> AgentResponse:
        """Execute one stage and return its validated public structured output."""
        system_content = _system_instruction(compact_response=request.compact_response)
        system_content += (
            " The Responses endpoint does not enforce TRACEBench JSON schema locally. "
            "The first character of your response must be { and the last character must be }. "
            "Return no preface, no code fence, no explanation, and no self-correction text."
        )
        payload = {
            "model": self._model,
            "instructions": system_content,
            "input": _request_content(request),
            "max_output_tokens": self._max_tokens,
        }
        body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

        started = time.perf_counter()
        try:
            raw_body, transport_latency = self._request_with_deadline(body, headers)
        except HTTPError as exc:
            category = _http_category(exc.code)
            raise ArkAdapterError(
                category, f"http_{exc.code}",
                f"Responses request failed with HTTP status {exc.code}",
            ) from None
        except TimeoutError:
            raise ArkAdapterError("timeout", "request_timeout", "Responses request timed out") from None
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ArkAdapterError("timeout", "request_timeout", "Responses request timed out") from None
            raise ArkAdapterError("network", "url_error", "Responses request failed") from None
        except OSError as exc:
            elapsed = time.perf_counter() - started
            if getattr(exc, "errno", None) == errno.ETIMEDOUT or elapsed >= self._timeout * 0.95:
                raise ArkAdapterError("timeout", "request_timeout", "Responses request timed out") from None
            raise ArkAdapterError("network", "os_error", "Responses request failed") from None
        except ArkAdapterError:
            raise
        except Exception as exc:
            raise ArkAdapterError(
                "network", "transport_error",
                f"Responses transport failed ({type(exc).__name__})",
            ) from None
        latency_ms = transport_latency if transport_latency is not None else (time.perf_counter() - started) * 1000

        response_json = _decode_json(raw_body, "Responses response", "response_not_json")
        response_usage = _responses_usage(response_json, latency_ms)
        status = _responses_status(response_json)
        if status not in {None, "completed"}:
            raise ArkAdapterError(
                "invalid_response", "response_not_completed",
                f"Responses response status was {status}",
                usage=response_usage,
            )
        try:
            content = _responses_output_text(response_json)
            result = _decode_model_output(content)
            if request.compact_response:
                answer, summary = _validate_compact_result(result)
            else:
                answer, summary = _validate_result(result)
        except ArkAdapterError as exc:
            exc.usage = response_usage
            raise
        return AgentResponse(answer=answer, summary=summary, usage=response_usage)

    def _request_with_deadline(self, body: bytes, headers: Mapping[str, str]) -> tuple[bytes | str, float | None]:
        """Return by the declared wall-clock deadline even if SSL restarts reads."""
        outcome: Queue[tuple[str, Any]] = Queue(maxsize=1)

        def perform() -> None:
            try:
                outcome.put(("response", self._request(body, headers)))
            except Exception as exc:
                outcome.put(("error", exc))

        worker = threading.Thread(target=perform, name="tracebench-responses-request", daemon=True)
        worker.start()
        try:
            kind, value = outcome.get(timeout=self._timeout)
        except Empty:
            raise TimeoutError("request wall-clock deadline exceeded") from None
        if kind == "error":
            raise value
        return value

    def _request(self, body: bytes, headers: Mapping[str, str]) -> tuple[bytes | str, float | None]:
        if self._transport is _urlopen_transport:
            request = Request(self._url, data=body, headers=dict(headers), method="POST")
            response = self._transport(request, self._timeout)
            try:
                return response.read(), None
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        transport_request = {"url": self._url, "headers": dict(headers), "body": json.loads(body.decode("utf-8"))}
        response = self._transport(transport_request)
        if not isinstance(response, Mapping):
            raise RuntimeError("Responses transport returned an invalid response")
        status = response.get("status", 200)
        if status != 200:
            category = _http_category(status) if isinstance(status, int) else "unknown"
            raise ArkAdapterError(
                category, f"http_{status}",
                f"Responses request failed with HTTP status {status}",
            )
        return response.get("body", ""), response.get("latency_ms") if isinstance(response.get("latency_ms"), (int, float)) else None


def _chat_completions_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def _responses_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/responses"):
        return normalized
    return f"{normalized}/responses"


def uses_responses_endpoint(base_url: str) -> bool:
    """Return whether ``base_url`` should use the Responses API adapter."""
    normalized = base_url.rstrip("/")
    return normalized.endswith("/responses") or "/codex/proxy" in normalized


def adapter_for_base_url(base_url: str) -> type[ArkAdapter] | type[ResponsesAdapter]:
    return ResponsesAdapter if uses_responses_endpoint(base_url) else ArkAdapter


def adapter_provider_label(base_url: str) -> str:
    if uses_responses_endpoint(base_url):
        return "responses-api"
    if "/coding/" in base_url:
        return "review-api"
    return "custom-http-api"


def _request_content(request: AgentRequest) -> str:
    return json.dumps(
        {
            "agent_id": request.agent_id,
            "role_id": request.role_id,
            "task_id": request.task_id,
            "stage_id": request.stage_id,
            "public_goal": request.public_goal,
            "execution_rules": [
                "Use only values visible in observation, memory, and artifacts.",
                "If private_observation contains procedure_call_hint, prefer exactly one procedure.invoke action. Copy fixed_inputs unchanged, then copy resolved_handoff_inputs unchanged. Only if missing_handoff_input_fields remain may you retrieve those named values from visible memory or artifact; never invent them. Supply optional_input_fields only when visibly relevant. Never submit a textual formula or placeholder where a computed result is required.",
                "When memory.skills contains an operational owned Skill with program_id and its action_templates tool is available for this stage, invoke that Skill with exactly one procedure.invoke action instead of calling the business tool directly. Use skill_id and an explicit inputs object. Supply every required input yourself from current documents, visible handoffs, and valid memory; the program cannot recover omitted values from hidden evaluator state.",
                "Only when no matching operational owned program Skill is visible should you call an allowed business tool directly. Do not call organization, memory, or Skill mutation tools during a worker stage.",
                "If you cannot determine a required business value from visible inputs, still return a parseable JSON action using the most specific visible value or source record available. Never answer with prose such as cannot proceed; the simulator will judge the submitted action.",
            ],
            "observation": request.observation,
            "memory": request.memory,
            "artifacts": request.artifacts,
            "answer_schema": request.output_schema,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )


def _system_instruction(*, compact_response: bool) -> str:
    if compact_response:
        return (
            "Return one JSON object that exactly conforms to answer_schema. Do not include "
            "reasoning, private deliberation, markdown, an answer wrapper, or a summary. "
            "When an action requires arguments, return them as an ordinary nested JSON object "
            "required by the schema; never serialize an object into an escaped JSON string. "
            "Even when the task cannot be solved from visible inputs, return valid JSON rather "
            "than prose."
        )
    return (
        "Return one JSON object with exactly top-level keys answer and summary. "
        "answer must contain exactly value; summary must contain outcome and evidence. "
        "Do not include reasoning, private deliberation, or markdown. Keep summary.outcome "
        "under 12 words and summary.evidence as an empty array unless a short public identifier "
        "is essential. Do not repeat task context, code, tool arguments, or artifacts inside the "
        "summary. When an action requires arguments, return them as an ordinary nested JSON "
        "object required by the schema; never serialize an object into an escaped JSON string. "
        "Even when the task cannot be solved from visible inputs, return valid JSON rather "
        "than prose."
    )


def _response_format(
    answer_schema: Mapping[str, Any], *, compact_response: bool = False,
) -> dict[str, Any]:
    if compact_response:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "tracebench_compact_agent_response",
                "strict": True,
                "schema": answer_schema,
            },
        }
    # ``answer_schema`` describes the stage answer.  TRACEBench requires that
    # answer to be wrapped as ``{"value": ...}``, so retain a provided value
    # schema while fixing the public envelope shape.
    properties = answer_schema.get("properties", {})
    value_schema = properties.get("value", {}) if isinstance(properties, Mapping) else {}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "tracebench_agent_response",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "object",
                        "properties": {"value": value_schema},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                    "summary": {
                        "type": "object",
                        "properties": {
                            "outcome": {"type": "string"},
                            "evidence": {"type": "array", "items": {}},
                        },
                        "required": ["outcome", "evidence"],
                        "additionalProperties": False,
                    },
                },
                "required": ["answer", "summary"],
                "additionalProperties": False,
            },
        },
    }


def _model_supports_json_schema_response_format(model: str) -> bool:
    """Return whether Ark accepts ``response_format.type=json_schema``.

    MiniMax M2-family reasoning models currently reject this parameter with
    HTTP 400, while still following the JSON-only system instruction well
    enough for TRACEBench's local validator and retry loop.
    ChatAnywhere's GPT-5 nano and GPT-5.4 mini routes accept simple schemas
    but have returned transient 503s for TRACEBench's larger nested action
    schemas; local validation plus retry is more stable for those light-model
    routes.
    """
    normalized = model.lower()
    if normalized.startswith(("gpt-5-nano", "gpt-5.4-mini")):
        return False
    return not normalized.startswith("minimax-m2")


def _model_supports_thinking_parameter(model: str) -> bool:
    """Return whether sending Ark's ``thinking`` knob is useful for the model."""
    normalized = model.lower()
    if normalized.startswith("gpt-5.4-mini"):
        return False
    return not normalized.startswith("minimax-m2")


def _model_uses_empty_action_fallback(model: str) -> bool:
    """Return whether invalid JSON should count as an empty action.

    MiniMax models on Ark can occasionally emit non-JSON on long interactive
    TRACEBench stages. Treating a formatting miss as an empty action preserves
    the business-score penalty without discarding a whole 36-episode run as an
    infrastructure failure.
    """
    normalized = model.lower()
    return normalized.startswith("minimax-")


def _empty_action_response(*, compact_response: bool, usage: Mapping[str, Any]) -> AgentResponse:
    if compact_response:
        return AgentResponse(
            answer={"value": {"actions": []}},
            summary={"outcome": "invalid json empty action", "evidence": []},
            usage=usage,
        )
    return AgentResponse(
        answer={"value": {"actions": [], "artifact": ""}},
        summary={"outcome": "invalid json empty action", "evidence": []},
        usage=usage,
    )


def _decode_json(value: bytes | str, label: str, reason_code: str) -> Any:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            raise ArkAdapterError("invalid_response", reason_code, f"{label} was not UTF-8 JSON") from None
    if not isinstance(value, str):
        raise ArkAdapterError("invalid_response", reason_code, f"{label} was not JSON")
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        raise ArkAdapterError("invalid_response", reason_code, f"{label} was not valid JSON") from None


def _decode_model_output(value: str) -> Any:
    """Decode a strict model result, tolerating one harmless presentation wrapper.

    Some OpenAI-compatible coding endpoints occasionally emit a JSON object in a
    fenced block despite accepting ``response_format``.  Treat that as a format
    normalization issue. A provider may also prepend or append plain prose to
    one JSON object despite ``response_format``. Accept that one unambiguous
    object only when the surrounding text cannot itself contain a second JSON
    structure; never search through multiple objects.
    """
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        pass
    stripped = value.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            candidate = stripped[first_newline + 1 : -3].strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
    start = stripped.find("{")
    if start >= 0:
        try:
            decoded, end = json.JSONDecoder().raw_decode(stripped[start:])
        except json.JSONDecodeError:
            decoded = None
        else:
            suffix = stripped[start + end :].strip()
            prefix = stripped[:start].strip()
            wrapper_has_json_delimiter = any(marker in prefix or marker in suffix for marker in "{}[]")
            if not wrapper_has_json_delimiter:
                return decoded
    candidates = _unique_agent_response_candidates(stripped, compact=False)
    if len(candidates) == 1:
        return candidates[0]
    candidates = _unique_agent_response_candidates(stripped, compact=True)
    if len(candidates) == 1:
        return candidates[0]
    raise ArkAdapterError("invalid_response", "model_output_not_json", "Ark model output was not valid JSON")


def _unique_agent_response_candidates(value: str, *, compact: bool) -> list[Any]:
    """Extract unambiguous response-shaped JSON objects from provider wrappers.

    Some OpenAI-compatible endpoints occasionally include a short natural
    language preface, an echoed schema, or a trailing note around the JSON
    object.  We only accept this normalization when exactly one decoded object
    has the expected top-level response shape; multiple matching objects remain
    ambiguous and are rejected by the caller.
    """
    decoder = json.JSONDecoder()
    candidates: list[Any] = []
    seen: set[str] = set()
    for index, char in enumerate(value):
        if char != "{":
            continue
        try:
            decoded, _end = decoder.raw_decode(value[index:])
        except json.JSONDecodeError:
            continue
        if not _looks_like_agent_response(decoded, compact=compact):
            continue
        key = json.dumps(decoded, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        if key not in seen:
            seen.add(key)
            candidates.append(decoded)
    return candidates


def _looks_like_agent_response(value: Any, *, compact: bool) -> bool:
    if not isinstance(value, Mapping):
        return False
    if compact:
        return set(value) == {"value"} and isinstance(value.get("value"), Mapping)
    return set(value) == {"answer", "summary"} and isinstance(value.get("answer"), Mapping) and isinstance(value.get("summary"), Mapping)


def _message_content(response: Any) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ArkAdapterError(
            "invalid_response", "missing_message",
            "Ark chat-completions response did not contain a message",
        ) from None
    if not isinstance(content, str):
        raise ArkAdapterError(
            "invalid_response", "message_not_text",
            "Ark chat-completions response message content was not text",
        )
    return content


def _responses_status(response: Any) -> str | None:
    if not isinstance(response, Mapping):
        raise ArkAdapterError(
            "invalid_response", "invalid_response_object",
            "Responses response was not a JSON object",
        )
    status = response.get("status")
    return status if isinstance(status, str) and status else None


def _responses_output_text(response: Any) -> str:
    if not isinstance(response, Mapping):
        raise ArkAdapterError(
            "invalid_response", "invalid_response_object",
            "Responses response was not a JSON object",
        )
    direct = response.get("output_text")
    if isinstance(direct, str) and direct:
        return direct
    chunks: list[str] = []
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content")
            if isinstance(content, str):
                chunks.append(content)
                continue
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, str):
                    chunks.append(part)
                    continue
                if not isinstance(part, Mapping):
                    continue
                text = part.get("text")
                if isinstance(text, str) and text:
                    chunks.append(text)
    if chunks:
        return "\n".join(chunks)
    raise ArkAdapterError(
        "invalid_response", "missing_message",
        "Responses response did not contain output text",
    )


def _validate_result(result: Any) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(result, Mapping) or set(result) != {"answer", "summary"}:
        raise ArkAdapterError(
            "invalid_response", "invalid_envelope",
            "Ark model output must contain exactly answer and summary",
        )
    answer = result["answer"]
    summary = result["summary"]
    if not isinstance(answer, Mapping) or set(answer) != {"value"}:
        raise ArkAdapterError(
            "invalid_response", "invalid_answer",
            "Ark model output answer must contain exactly value",
        )
    if not isinstance(summary, Mapping) or set(summary) != {"outcome", "evidence"}:
        raise ArkAdapterError(
            "invalid_response", "invalid_summary",
            "Ark model output summary must contain exactly outcome and evidence",
        )
    return answer, summary


def _validate_compact_result(result: Any) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(result, Mapping) or "value" not in result:
        raise ArkAdapterError(
            "invalid_response", "invalid_answer",
            "Ark compact model output must contain a value object",
        )
    return result, {"outcome": "structured action response", "evidence": []}


def _finish_reason(response: Any) -> str | None:
    try:
        value = response["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return value if isinstance(value, str) and value else None


def _usage(response: Any, latency_ms: float) -> dict[str, int | float | str]:
    usage = response.get("usage", {}) if isinstance(response, Mapping) else {}
    if not isinstance(usage, Mapping):
        usage = {}
    completion_details = usage.get("completion_tokens_details", {})
    if not isinstance(completion_details, Mapping):
        completion_details = {}
    result: dict[str, int | float | str] = {
        "prompt_tokens": _token_count(usage.get("prompt_tokens")),
        "completion_tokens": _token_count(usage.get("completion_tokens")),
        "total_tokens": _token_count(usage.get("total_tokens")),
        "reasoning_tokens": _token_count(
            completion_details.get("reasoning_tokens", usage.get("reasoning_tokens"))
        ),
        "latency_ms": latency_ms,
    }
    finish_reason = _finish_reason(response)
    if finish_reason is not None:
        result["finish_reason"] = finish_reason
    response_model = response.get("model") if isinstance(response, Mapping) else None
    if isinstance(response_model, str) and response_model:
        result["response_model"] = response_model
    return result


def _responses_usage(response: Any, latency_ms: float) -> dict[str, int | float | str]:
    usage = response.get("usage", {}) if isinstance(response, Mapping) else {}
    if not isinstance(usage, Mapping):
        usage = {}
    output_details = usage.get("output_tokens_details", {})
    if not isinstance(output_details, Mapping):
        output_details = {}
    result: dict[str, int | float | str] = {
        "prompt_tokens": _token_count(usage.get("input_tokens")),
        "completion_tokens": _token_count(usage.get("output_tokens")),
        "total_tokens": _token_count(usage.get("total_tokens")),
        "reasoning_tokens": _token_count(
            output_details.get("reasoning_tokens", usage.get("reasoning_tokens"))
        ),
        "latency_ms": latency_ms,
        "provider_api": "responses",
    }
    status = _responses_status(response)
    if status is not None:
        result["response_status"] = status
    response_model = response.get("model") if isinstance(response, Mapping) else None
    if isinstance(response_model, str) and response_model:
        result["response_model"] = response_model
    return result


def _http_category(status: int) -> str:
    if status == 429:
        return "rate_limit"
    if 500 <= status <= 599:
        return "server_error"
    if 400 <= status <= 499:
        return "client_error"
    return "unknown"


def _token_count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


ArkChatAdapter = ArkAdapter
ResponsesApiAdapter = ResponsesAdapter
