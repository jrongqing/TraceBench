"""Retry and budget controls for :class:`tracebench.agents.AgentAdapter`.

This module deliberately records only small, public operational facts.  In
particular, it never retains exception text, request objects, headers, keys,
or prompts.  It is therefore suitable for sharing a reliability record with a
benchmark run artifact.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import time
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError

from .agents import AgentAdapter, AgentRequest, AgentResponse


_RETRYABLE_CATEGORIES = frozenset({"timeout", "network", "rate_limit", "server_error", "invalid_response"})
_PUBLIC_ERROR_CATEGORIES = _RETRYABLE_CATEGORIES | frozenset({"client_error", "invalid_response", "unknown"})


class ReliabilityError(RuntimeError):
    """A safe operational error that contains no provider or request details."""

    def __init__(
        self, category: str, attempts: int, *, task_id: str | None = None,
        stage_id: str | None = None, reason_code: str | None = None,
    ) -> None:
        self.category = category
        self.attempts = attempts
        self.task_id = task_id
        self.stage_id = stage_id
        self.reason_code = reason_code
        super().__init__(f"agent request failed ({category}) after {attempts} attempt(s)")


class BudgetExceededError(RuntimeError):
    """Raised when a public model-usage budget would be exceeded."""

    def __init__(self, budget: str) -> None:
        self.budget = budget
        super().__init__(f"model {budget} budget exceeded")


@dataclass(frozen=True)
class RetryPolicy:
    """Retry configuration for transient, publicly classifiable failures."""

    max_retries: int = 2
    retryable_categories: frozenset[str] = _RETRYABLE_CATEGORIES
    backoff_seconds: float = 0.0
    max_backoff_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if not isinstance(self.backoff_seconds, (int, float)) or isinstance(self.backoff_seconds, bool) or self.backoff_seconds < 0:
            raise ValueError("backoff_seconds must be non-negative")
        if not isinstance(self.max_backoff_seconds, (int, float)) or isinstance(self.max_backoff_seconds, bool) or self.max_backoff_seconds < 0:
            raise ValueError("max_backoff_seconds must be non-negative")
        categories = frozenset(self.retryable_categories)
        if not categories <= _PUBLIC_ERROR_CATEGORIES:
            raise ValueError("retryable_categories must contain only public error categories")
        object.__setattr__(self, "retryable_categories", categories)

    def should_retry(self, category: str, failed_attempts: int) -> bool:
        """Return whether another attempt is allowed after ``failed_attempts``."""
        return category in self.retryable_categories and failed_attempts <= self.max_retries

    def backoff_delay(self, category: str, failed_attempts: int) -> float:
        """Return a bounded delay; sustained provider throttling backs off exponentially."""
        if not self.backoff_seconds:
            return 0.0
        if category in {"rate_limit", "server_error"}:
            delay = float(self.backoff_seconds) * (2 ** max(0, failed_attempts - 1))
            if self.max_backoff_seconds:
                return min(delay, float(self.max_backoff_seconds))
            return delay
        return float(self.backoff_seconds)


@dataclass(frozen=True)
class BudgetUsage:
    """Cumulative, public resource accounting for a :class:`BudgetGuard`."""

    model_requests: int = 0
    tokens: int = 0
    latency_ms: float = 0.0


class BudgetGuard:
    """Thread-safe cumulative guard for model request, token, and latency budgets.

    A request attempt is reserved before calling the wrapped adapter.  Token
    and latency totals are then charged once the attempt returns or fails.
    Since those two values are only known after an attempt, their limit is
    enforced immediately after accounting and before a response is returned.
    """

    def __init__(
        self,
        *,
        max_model_requests: int | None = None,
        max_tokens: int | None = None,
        max_latency_ms: float | None = None,
    ) -> None:
        self._max_model_requests = _non_negative_limit(max_model_requests, "max_model_requests")
        self._max_tokens = _non_negative_limit(max_tokens, "max_tokens")
        self._max_latency_ms = _non_negative_limit(max_latency_ms, "max_latency_ms")
        self._usage = BudgetUsage()
        self._lock = Lock()

    @property
    def usage(self) -> BudgetUsage:
        """Return a snapshot of cumulative public usage."""
        with self._lock:
            return self._usage

    def reserve_request(self) -> None:
        """Reserve one model request, failing before it is sent when necessary."""
        with self._lock:
            if self._max_model_requests is not None and self._usage.model_requests >= self._max_model_requests:
                raise BudgetExceededError("request")
            self._usage = BudgetUsage(
                model_requests=self._usage.model_requests + 1,
                tokens=self._usage.tokens,
                latency_ms=self._usage.latency_ms,
            )

    def record_attempt(self, *, usage: Mapping[str, Any] | None = None, latency_ms: float = 0.0) -> None:
        """Charge public usage for a request attempt and enforce known limits."""
        token_count = _token_count(usage or {})
        measured_latency = _non_negative_number(latency_ms)
        if usage is not None:
            reported_latency = _non_negative_number(usage.get("latency_ms"))
            measured_latency = max(measured_latency, reported_latency)
        with self._lock:
            updated = BudgetUsage(
                model_requests=self._usage.model_requests,
                tokens=self._usage.tokens + token_count,
                latency_ms=self._usage.latency_ms + measured_latency,
            )
            self._usage = updated
            if self._max_tokens is not None and updated.tokens > self._max_tokens:
                raise BudgetExceededError("token")
            if self._max_latency_ms is not None and updated.latency_ms > self._max_latency_ms:
                raise BudgetExceededError("latency")


@dataclass(frozen=True)
class PublicErrorRecord:
    """A safe retry record; it intentionally excludes exception text and inputs."""

    attempt: int
    category: str
    will_retry: bool
    task_id: str | None = None
    stage_id: str | None = None
    reason_code: str | None = None


class RetryingAdapter:
    """Wrap an :class:`AgentAdapter` with retry and cumulative budget controls."""

    def __init__(
        self,
        adapter: AgentAdapter,
        *,
        retry_policy: RetryPolicy | None = None,
        budget_guard: BudgetGuard | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(adapter, AgentAdapter):
            raise TypeError("adapter must implement AgentAdapter")
        if not callable(sleep):
            raise TypeError("sleep must be callable")
        self._adapter = adapter
        self._retry_policy = retry_policy or RetryPolicy()
        self._budget_guard = budget_guard or BudgetGuard()
        self._sleep = sleep
        self._error_records: list[PublicErrorRecord] = []
        self._record_lock = Lock()

    @property
    def error_records(self) -> tuple[PublicErrorRecord, ...]:
        """Return safe error categories observed by this wrapper."""
        with self._record_lock:
            return tuple(self._error_records)

    @property
    def budget_usage(self) -> BudgetUsage:
        """Return the wrapped guard's cumulative usage snapshot."""
        return self._budget_guard.usage

    def run(self, request: AgentRequest) -> AgentResponse:
        """Run one stage, retrying only safe transient categories."""
        attempt = 0
        while True:
            attempt += 1
            self._budget_guard.reserve_request()
            started = time.perf_counter()
            try:
                response = self._adapter.run(request)
                if not isinstance(response, AgentResponse):
                    raise TypeError("AgentAdapter.run must return an AgentResponse")
            except BudgetExceededError:
                raise
            except Exception as exc:
                usage = getattr(exc, "usage", None)
                self._budget_guard.record_attempt(
                    usage=usage if isinstance(usage, Mapping) else None,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
                category = _error_category(exc)
                reason_code = _error_reason_code(exc)
                will_retry = self._retry_policy.should_retry(category, attempt)
                self._record_error(PublicErrorRecord(
                    attempt, category, will_retry, request.task_id, request.stage_id, reason_code,
                ))
                if not will_retry:
                    raise ReliabilityError(
                        category, attempt, task_id=request.task_id,
                        stage_id=request.stage_id, reason_code=reason_code,
                    ) from None
                delay = self._retry_policy.backoff_delay(category, attempt)
                if delay:
                    self._sleep(delay)
                continue

            self._budget_guard.record_attempt(
                usage=response.usage,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            return response

    def _record_error(self, record: PublicErrorRecord) -> None:
        with self._record_lock:
            self._error_records.append(record)


def _non_negative_limit(value: int | float | None, name: str) -> int | float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative number or None")
    return value


def _non_negative_number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0.0


def _token_count(usage: Mapping[str, Any]) -> int:
    total = usage.get("total_tokens")
    if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
        return total
    return sum(
        value
        for key in ("prompt_tokens", "input_tokens", "completion_tokens", "output_tokens")
        if isinstance((value := usage.get(key)), int) and not isinstance(value, bool) and value >= 0
    )


def _error_category(exc: Exception) -> str:
    """Classify without retaining or exposing arbitrary exception text."""
    declared_category = getattr(exc, "category", None)
    if declared_category in _PUBLIC_ERROR_CATEGORIES:
        return declared_category
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, HTTPError):
        return _http_category(exc.code)
    if isinstance(exc, (URLError, ConnectionError, OSError)):
        return "network"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "invalid_response"
    # Some minimal adapters expose an HTTP status only through their safe,
    # normalized RuntimeError message.  Read it solely to classify; never store it.
    if isinstance(exc, RuntimeError):
        message = str(exc)
        if "HTTP status 429" in message:
            return "rate_limit"
        if any(f"HTTP status {status}" in message for status in range(500, 600)):
            return "server_error"
        if any(f"HTTP status {status}" in message for status in range(400, 500)):
            return "client_error"
    return "unknown"


def _error_reason_code(exc: Exception) -> str | None:
    reason_code = getattr(exc, "reason_code", None)
    return reason_code if isinstance(reason_code, str) and reason_code else None


def _http_category(status: int) -> str:
    if status == 429:
        return "rate_limit"
    if 500 <= status <= 599:
        return "server_error"
    if 400 <= status <= 499:
        return "client_error"
    return "unknown"
