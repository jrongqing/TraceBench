"""Persistent, phase-ordered scheduler for the TRACE-EVO Main campaign."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name("campaign_main_v03.json")
RUNS = ROOT / "runs" / "trace_evo_campaign_main_v03"
STATE = RUNS / "campaign_state.json"
LOCK = RUNS / "campaign_runner.lock"
# Transport failures are repaired from the first invalid episode. Keep enough
# audited attempts for transient provider incidents without accepting an
# incomplete run as a result.
MAX_INVALID_RESTARTS = 20


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seconds_since_iso(timestamp: str | None) -> float:
    if not timestamp:
        return float("inf")
    try:
        return time.time() - datetime.fromisoformat(timestamp).timestamp()
    except ValueError:
        return float("inf")


def _load_config(path: Path = CONFIG) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jobs(config: dict[str, Any], methods: list[str] | None = None) -> list[dict[str, Any]]:
    selected_methods = methods or config["methods"]
    default_allocations = config.get("model_allocations", [None])
    default_seeds = config.get("role_seeds")
    default_profiles = config.get("initialization_profiles")
    def make_job(
        case: dict[str, Any], seed: int | None, profile: str | None,
        allocation: str | None, method: str,
    ) -> dict[str, Any]:
        seed_fragment = f"_seed{seed}" if seed is not None else ""
        profile_fragment = f"_init{profile}" if profile else ""
        suffix = f"_{allocation}" if allocation else ""
        return {
            "case_id": case["case_id"], "seed": seed, "initialization_profile": profile,
            "model_allocation": allocation, "method": method,
            "name": f"{case['case_id']}{seed_fragment}{profile_fragment}{suffix}_{method}",
        }
    def case_seeds(case: dict[str, Any]) -> list[int | None]:
        seeds = case.get("role_seeds", default_seeds)
        return list(seeds) if seeds is not None else [None]
    def case_allocations(case: dict[str, Any]) -> list[str | None]:
        return list(case.get("model_allocations", default_allocations))
    def case_profiles(case: dict[str, Any]) -> list[str | None]:
        profiles = case.get("initialization_profiles", default_profiles)
        return list(profiles) if profiles is not None else [None]
    if config.get("job_order") == "paired_cell":
        # Keep all methods for one case/seed close in wall-clock time so that
        # provider load or endpoint drift is less likely to bias a comparison.
        return [
            make_job(case, seed, profile, allocation, method)
            for case in config["cases"]
            for seed in case_seeds(case)
            for profile in case_profiles(case)
            for allocation in case_allocations(case)
            for method in selected_methods
        ]
    return [
        make_job(case, seed, profile, allocation, method)
        for method in selected_methods for case in config["cases"]
        for seed in case_seeds(case)
        for profile in case_profiles(case)
        for allocation in case_allocations(case)
    ]


def _metrics(run: Path) -> dict[str, Any] | None:
    path = run / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _valid_complete(run: Path) -> bool:
    metrics = _metrics(run)
    return bool(metrics and metrics.get("execution_validity", {}).get("valid_for_comparison"))


def _invalid_complete(run: Path) -> bool:
    metrics = _metrics(run)
    return bool(metrics and not metrics.get("execution_validity", {}).get("valid_for_comparison"))


def _episode_count(run: Path) -> int:
    return len(list((run / "episodes").glob("*/episode_result.json"))) if run.exists() else 0


def _archive_invalid(run: Path) -> Path:
    index = 1
    while run.with_name(f"{run.name}__invalid_{index:02d}").exists():
        index += 1
    destination = run.with_name(f"{run.name}__invalid_{index:02d}")
    shutil.move(str(run), str(destination))
    return destination


def _json_mentions_any(value: Any, needles: set[str]) -> bool:
    if isinstance(value, str):
        return value in needles
    if isinstance(value, dict):
        return any(_json_mentions_any(item, needles) for item in value.values())
    if isinstance(value, list):
        return any(_json_mentions_any(item, needles) for item in value)
    return False


def _truncate_trace_suffix(run: Path, episode_ids: set[str]) -> None:
    trace_path = run / "trace.jsonl"
    if not trace_path.is_file() or not episode_ids:
        return
    kept: list[str] = []
    for line in trace_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            kept.append(line)
            continue
        if not _json_mentions_any(event, episode_ids):
            kept.append(line)
    trace_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


def _truncate_invalid_suffix(run: Path) -> tuple[str, int]:
    """Repair an invalid run while preserving only auditable transport prefixes.

    Execution-channel failures are usually provider/network incidents, so the
    valid prefix before the first failed episode can be retained. Persistent
    model-output failures are model behavior, not a resumable transport
    incident; archive the whole run and retry from scratch so partial results do
    not enter a comparison cell.
    """
    metrics = _metrics(run)
    if not metrics:
        raise ValueError("cannot repair a run without metrics")
    validity = metrics.get("execution_validity", {})
    failures = validity.get("execution_channel_failures", [])
    if not failures:
        reason = validity.get("invalid_reason")
        if reason == "missing_trace_before_resume":
            _archive_invalid(run)
            return f"full_restart:{reason}", 0
        _archive_invalid(run)
        return f"full_restart:{reason or 'non_transport_invalid'}", 0
    spec = json.loads((run / "case_spec.json").read_text(encoding="utf-8"))
    ordered = [str(item["episode_id"]) for item in spec["episodes"] + spec["heldout"]]
    failure_ids = {str(item["episode_id"]) for item in failures}
    failure_indexes = [
        index for index, episode_id in enumerate(ordered) if episode_id in failure_ids
    ]
    if not failure_indexes:
        _archive_invalid(run)
        return "full_restart:unknown_transport_failure_episode", 0
    # Keep only the prefix before the earliest still-recorded transport failure.
    # Once trace suffixes are also truncated, retaining a later prefix would keep
    # earlier failure events and can make every resumed run invalid again.
    first_index = min(failure_indexes)
    first_episode = ordered[first_index]

    attempts = run / "invalid_attempts"
    attempts.mkdir(exist_ok=True)
    attempt = len(list(attempts.glob("attempt_*.json"))) + 1
    record = {
        "attempt": attempt, "recorded_at": _now(), "first_failed_episode": first_episode,
        "retained_episode_count": first_index, "repair_policy": "earliest_transport_failure_clean_prefix",
        "all_failed_episodes": sorted(failure_ids), "metrics": metrics,
        "run_summary": json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
        if (run / "run_summary.json").is_file() else None,
    }
    (attempts / f"attempt_{attempt:02d}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8",
    )
    suffix_episode_ids = set(ordered[first_index:])
    for episode_id in suffix_episode_ids:
        shutil.rmtree(run / "episodes" / episode_id, ignore_errors=True)
    _truncate_trace_suffix(run, suffix_episode_ids)
    for name in ("metrics.json", "final_state.json", "run_summary.json"):
        (run / name).unlink(missing_ok=True)
    return first_episode, first_index


def _invalid_restart_count(run: Path) -> int:
    return (
        len(list(run.parent.glob(f"{run.name}__invalid_*")))
        + len(list((run / "invalid_attempts").glob("attempt_*.json")))
    )


def _retry_exhausted(run: Path) -> bool:
    restart_count = _invalid_restart_count(run)
    if restart_count < MAX_INVALID_RESTARTS:
        return False
    return _invalid_complete(run) or not run.exists()


def _api_accounts(config: dict[str, Any], workers: int | None = None) -> list[dict[str, Any]]:
    """Return public API-account scheduling metadata without loading secrets."""
    api = config.get("api", {})
    default_base_url = api.get("base_url")
    raw_accounts = api.get("api_accounts")
    if raw_accounts is None and api.get("api_key_envs"):
        raw_accounts = api["api_key_envs"]
    if raw_accounts is None:
        env = str(api.get("api_key_env", "TRACEBENCH_LLM_TOKEN"))
        return [{"name": "default", "api_key_env": env, "max_active": workers}]
    if not isinstance(raw_accounts, list) or not raw_accounts:
        raise ValueError("api.api_accounts or api.api_key_envs must be a non-empty list")
    default_limit = api.get("per_account_workers")
    if default_limit is None and workers is not None:
        default_limit = max(1, workers // len(raw_accounts))
    accounts: list[dict[str, Any]] = []
    for index, item in enumerate(raw_accounts, start=1):
        if isinstance(item, str):
            env = item
            name = "review-api" if index == 1 else f"review-api{index}"
            max_active = default_limit
            base_url = default_base_url
        elif isinstance(item, dict):
            env = str(item.get("api_key_env", ""))
            name = str(item.get("name") or ("review-api" if index == 1 else f"review-api{index}"))
            max_active = item.get("max_active", default_limit)
            base_url = item.get("base_url", default_base_url)
        else:
            raise ValueError("api account entries must be strings or objects")
        if not env:
            raise ValueError("api account api_key_env must be non-empty")
        if max_active is not None:
            if not isinstance(max_active, int) or isinstance(max_active, bool) or max_active <= 0:
                raise ValueError("api account max_active must be a positive integer")
        accounts.append({
            "name": name, "api_key_env": env, "max_active": max_active,
            "base_url": str(base_url) if base_url else None,
        })
    return accounts


def _api_key_env_for_job(job: dict[str, Any], config: dict[str, Any]) -> str | None:
    if job.get("_api_key_env"):
        return str(job["_api_key_env"])
    api = config.get("api", {})
    if api.get("api_key_env"):
        return str(api["api_key_env"])
    accounts = _api_accounts(config)
    return str(accounts[0]["api_key_env"]) if accounts else None


def _api_account_counts(active: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in active.values():
        env = item["job"].get("_api_key_env")
        if env:
            counts[str(env)] = counts.get(str(env), 0) + 1
    return counts


def _select_api_account(
    config: dict[str, Any], active: dict[str, dict[str, Any]],
    disabled_api_accounts: dict[str, dict[str, str]], workers: int,
    runtime_api_limits: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    counts = _api_account_counts(active)
    candidates = []
    for account in _api_accounts(config, workers):
        env = str(account["api_key_env"])
        if env in disabled_api_accounts:
            continue
        current = counts.get(env, 0)
        limit = (runtime_api_limits or {}).get(env, account.get("max_active"))
        if limit is not None and current >= int(limit):
            continue
        candidates.append((current, env, account))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (item[0], item[1]))[0][2]


def _job_with_api_account(job: dict[str, Any], account: dict[str, Any]) -> dict[str, Any]:
    clone = dict(job)
    clone["_api_account_name"] = str(account["name"])
    clone["_api_key_env"] = str(account["api_key_env"])
    if account.get("base_url"):
        clone["_base_url"] = str(account["base_url"])
    return clone


def _job_without_runtime_api(job: dict[str, Any]) -> dict[str, Any]:
    clone = dict(job)
    clone.pop("_api_account_name", None)
    clone.pop("_api_key_env", None)
    clone.pop("_base_url", None)
    return clone


def _run_config_api_key_env(run: Path) -> str | None:
    path = run / "run_config.json"
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    env = config.get("api_key_env")
    return str(env) if isinstance(env, str) and env else None


def _api_exhaustion_reason(run: Path) -> str | None:
    """Return a public quota/rate-limit reason when switching accounts may repair the run."""
    retry_records: list[dict[str, Any]] = []
    summary_path = run / "run_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
        records = summary.get("retry_errors", []) if isinstance(summary, dict) else []
        if isinstance(records, list):
            retry_records.extend(record for record in records if isinstance(record, dict))
    metrics = _metrics(run) or {}
    validity = metrics.get("execution_validity", {}) if isinstance(metrics, dict) else {}
    for failure in validity.get("execution_channel_failures", []) if isinstance(validity, dict) else []:
        if isinstance(failure, dict):
            retry_records.append({
                "category": failure.get("error_category"),
                "reason_code": failure.get("reason_code"),
            })
    for record in retry_records:
        category = record.get("category")
        reason_code = record.get("reason_code")
        if category == "rate_limit":
            return str(reason_code or "rate_limit")
        if reason_code in {"http_429", "http_402"}:
            return str(reason_code)
    return None


def _account_for_env(config: dict[str, Any], env: str, workers: int | None = None) -> dict[str, Any] | None:
    for account in _api_accounts(config, workers):
        if str(account["api_key_env"]) == env:
            return account
    return None


def _probe_api_account(config: dict[str, Any], account: dict[str, Any]) -> dict[str, Any]:
    """Probe one account with a tiny public request and return a safe status."""
    api = config.get("api", {})
    if api.get("health_probe") is False:
        return {"ok": True, "reason": "health_probe_disabled"}
    try:
        from tracebench.cli import _load_api_key
    except Exception:
        return {"ok": False, "reason": "loader_unavailable"}
    env = str(account["api_key_env"])
    key = _load_api_key(env)
    if not key:
        return {"ok": False, "reason": "missing_credential"}
    base_url = str(
        account.get("base_url") or api.get("base_url", "https://example.invalid/api/coding/v3")
    ).rstrip("/")
    try:
        from tracebench.ark_adapter import uses_responses_endpoint
    except Exception:
        uses_responses_endpoint = lambda _base_url: False
    model = str(config.get("models", {}).get("strong", "doubao-seed-2.0-pro"))
    if uses_responses_endpoint(base_url):
        url = base_url if base_url.endswith("/responses") else f"{base_url}/responses"
        payload = {
            "model": model,
            "instructions": "只回复 OK",
            "input": "只回复 OK",
            "max_output_tokens": 16,
        }
    else:
        url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "只回复 OK"}],
            "max_tokens": 16,
        }
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    request = Request(
        url, data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    timeout = float(api.get("health_probe_timeout", 30))
    try:
        with urlopen(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            response.read()
    except HTTPError as exc:
        raw = exc.read()
        text = raw.decode("utf-8", errors="replace").lower() if raw else ""
        if exc.code == 429 and any(marker in text for marker in ("usage quota", "quota", "balance")):
            return {"ok": False, "reason": "quota_exceeded_http_429"}
        if exc.code in {402, 403} and any(marker in text for marker in ("quota", "balance", "insufficient")):
            return {"ok": False, "reason": f"quota_exceeded_http_{exc.code}"}
        return {"ok": False, "reason": f"http_{exc.code}"}
    except (TimeoutError, URLError):
        return {"ok": False, "reason": "probe_transport_failure"}
    except OSError:
        return {"ok": False, "reason": "probe_os_error"}
    if status == 200:
        return {"ok": True, "reason": "ok"}
    return {"ok": False, "reason": f"http_{status}"}


def _is_quota_exhausted_reason(reason: str | None) -> bool:
    return bool(reason) and (
        "quota_exceeded" in reason
        or reason == "missing_credential"
        or reason == "http_402"
    )


def _disable_quota_exhausted_accounts(config: dict[str, Any], workers: int) -> dict[str, dict[str, str]]:
    disabled: dict[str, dict[str, str]] = {}
    if not config.get("api", {}).get("preflight_health_probe", True):
        return disabled
    for account in _api_accounts(config, workers):
        probe = _probe_api_account(config, account)
        reason = str(probe.get("reason", "unknown"))
        env = str(account["api_key_env"])
        if not probe.get("ok") and _is_quota_exhausted_reason(reason):
            disabled[env] = {"reason": reason, "disabled_at": _now()}
            print(f"[api-disabled-preflight] env={env} reason={reason}", flush=True)
        elif not probe.get("ok"):
            print(f"[api-probe-warning] env={env} reason={reason}; keep enabled", flush=True)
    return disabled


def _maybe_disable_failed_api_account(
    config: dict[str, Any], workers: int, failed_env: str | None, observed_reason: str,
    disabled_api_accounts: dict[str, dict[str, str]],
) -> str:
    if not failed_env or failed_env in disabled_api_accounts:
        return "ignored"
    account = _account_for_env(config, failed_env, workers)
    if account is None:
        return "ignored"
    probe = _probe_api_account(config, account)
    probe_reason = str(probe.get("reason", "unknown"))
    if not probe.get("ok") and _is_quota_exhausted_reason(probe_reason):
        disabled_api_accounts[failed_env] = {"reason": probe_reason, "disabled_at": _now()}
        print(f"[api-disabled] env={failed_env} reason={probe_reason}", flush=True)
        return "disabled"
    else:
        status = "ok" if probe.get("ok") else probe_reason
        print(
            f"[api-transient] env={failed_env} observed={observed_reason} probe={status}; keep enabled",
            flush=True,
        )
        return "transient"


def _maybe_reenable_disabled_api_accounts(
    config: dict[str, Any], workers: int, disabled_api_accounts: dict[str, dict[str, str]],
) -> None:
    """Re-probe disabled accounts after a cooldown so quota resets can restore capacity."""
    if not disabled_api_accounts:
        return
    api = config.get("api", {})
    interval = int(api.get("disabled_account_reprobe_interval_sec", 600))
    if interval <= 0:
        return
    for env, record in list(disabled_api_accounts.items()):
        last_probe = record.get("last_probe_at") or record.get("disabled_at")
        if _seconds_since_iso(last_probe) < interval:
            continue
        account = _account_for_env(config, env, workers)
        if account is None:
            continue
        record["last_probe_at"] = _now()
        probe = _probe_api_account(config, account)
        reason = str(probe.get("reason", "unknown"))
        if probe.get("ok"):
            del disabled_api_accounts[env]
            print(f"[api-enabled] env={env} probe=ok", flush=True)
        else:
            record["reason"] = reason
            print(f"[api-still-disabled] env={env} reason={reason}", flush=True)


def _initial_runtime_api_limits(config: dict[str, Any], workers: int) -> dict[str, int]:
    limits: dict[str, int] = {}
    for account in _api_accounts(config, workers):
        limit = account.get("max_active")
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            limits[str(account["api_key_env"])] = limit
    return limits


def _reduce_runtime_api_limit(
    config: dict[str, Any], env: str | None, runtime_api_limits: dict[str, int],
) -> None:
    if not env:
        return
    current = runtime_api_limits.get(env)
    if current is None:
        account = _account_for_env(config, env)
        limit = account.get("max_active") if account else None
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            current = limit
        else:
            return
    minimum = int(config.get("api", {}).get("min_active_after_rate_limit", 1))
    minimum = max(1, minimum)
    if current <= minimum:
        return
    updated = current - 1
    runtime_api_limits[env] = updated
    print(f"[api-throttle] env={env} max_active {current}->{updated}", flush=True)


def _command(
    job: dict[str, Any], config: dict[str, Any], run: Path, *, branch_review: bool = False,
) -> list[str]:
    budget = config["budget_per_run"]
    command = [
        sys.executable, "-m", "tracebench.cli", "suite-ark",
        "--case", job["case_id"],
        "--method", job["method"], "--output", str(run),
        "--strong-model", config["models"]["strong"], "--default-model", config["models"]["light"],
        "--thinking", config["models"]["thinking"],
        "--max-model-requests", str(budget["max_model_requests"]), "--max-tokens", str(budget["max_tokens"]),
        "--max-retries", str(budget["max_retries"]), "--max-output-tokens", str(budget["max_output_tokens"]),
        "--request-timeout", str(budget["request_timeout"]),
    ]
    if "retry_backoff_seconds" in budget:
        command.extend(["--retry-backoff-seconds", str(budget["retry_backoff_seconds"])])
    if "retry_max_backoff_seconds" in budget:
        command.extend(["--retry-max-backoff-seconds", str(budget["retry_max_backoff_seconds"])])
    if job.get("seed") is not None:
        command.extend(["--role-seed", str(job["seed"])])
    if job.get("initialization_profile"):
        command.extend(["--initialization-profile", str(job["initialization_profile"])])
    api = config.get("api", {})
    base_url = job.get("_base_url") or api.get("base_url")
    if base_url:
        command.extend(["--base-url", str(base_url)])
    api_key_env = _api_key_env_for_job(job, config)
    if api_key_env:
        command.extend(["--api-key-env", api_key_env])
    model_routes = api.get("model_routes", {})
    if isinstance(model_routes, dict):
        strong_route = model_routes.get("strong")
        if isinstance(strong_route, dict):
            if strong_route.get("base_url"):
                command.extend(["--strong-base-url", str(strong_route["base_url"])])
            if strong_route.get("api_key_env"):
                command.extend(["--strong-api-key-env", str(strong_route["api_key_env"])])
            if strong_route.get("max_output_tokens"):
                command.extend(["--strong-max-output-tokens", str(strong_route["max_output_tokens"])])
        light_route = model_routes.get("light") or model_routes.get("default")
        if isinstance(light_route, dict):
            if light_route.get("base_url"):
                command.extend(["--default-base-url", str(light_route["base_url"])])
            if light_route.get("api_key_env"):
                command.extend(["--default-api-key-env", str(light_route["api_key_env"])])
            if light_route.get("max_output_tokens"):
                command.extend(["--default-max-output-tokens", str(light_route["max_output_tokens"])])
    replay = config.get("response_replay", {})
    if replay.get("enabled"):
        cache_out = _response_cache_path(job, config, run)
        command.extend(["--response-cache-out", str(cache_out)])
        if job["method"] in set(replay.get("target_methods", [])):
            source_method = str(replay["source_method"])
            source = _response_cache_path(_job_with_method(job, source_method), config, run)
            if replay.get("require_source", True) and not source.is_file():
                raise FileNotFoundError(f"paired response replay source is missing: {source}")
            if source.is_file():
                command.extend(["--response-replay-from", str(source)])
    if job.get("model_allocation"):
        command.extend(["--model-allocation", str(job["model_allocation"])])
    repair_attempts = int(config.get("guided_contract_repair_attempts", 0))
    if repair_attempts:
        command.extend(["--guided-contract-repair-attempts", str(repair_attempts)])
    if _episode_count(run) or (run / "initial_state.json").exists():
        command.append("--resume")
    if branch_review:
        command.append("--recompute-skipped-review-on-resume")
    return command


def _job_with_method(job: dict[str, Any], method: str) -> dict[str, Any]:
    clone = dict(job)
    suffix = f"_{job['method']}"
    if str(clone["name"]).endswith(suffix):
        clone["name"] = f"{str(clone['name'])[:-len(suffix)]}_{method}"
    else:
        clone["name"] = f"{clone['name']}_{method}"
    clone["method"] = method
    return clone


def _response_cache_path(job: dict[str, Any], config: dict[str, Any], run: Path) -> Path:
    replay = config.get("response_replay", {})
    cache_dir = Path(str(replay.get("cache_dir", "cache")))
    if not cache_dir.is_absolute():
        cache_dir = run.parent / cache_dir
    return cache_dir / f"{job['name']}.jsonl"


def _write_state(
    active: dict[str, dict[str, Any]], config: dict[str, Any], status: str, *,
    runs: Path = RUNS, state_path: Path = STATE, methods: list[str] | None = None,
    workers: int | None = None, disabled_api_accounts: dict[str, dict[str, str]] | None = None,
    runtime_api_limits: dict[str, int] | None = None,
) -> None:
    jobs = _jobs(config, methods)
    disabled_api_accounts = disabled_api_accounts or {}
    counts = _api_account_counts(active)
    payload = {
        "status": status, "updated_at": _now(), "pid": os.getpid(), "total": len(jobs),
        "current_phase": _current_phase(config, active, runs=runs, methods=methods),
        "completed": sum(_valid_complete(runs / job["name"]) for job in jobs),
        "invalid": sum(_invalid_complete(runs / job["name"]) for job in jobs),
        "active": [{"name": name, "case_id": item["job"]["case_id"], "seed": item["job"]["seed"],
                    "initialization_profile": item["job"].get("initialization_profile"),
                    "method": item["job"]["method"], "api_account": item["job"].get("_api_account_name"),
                    "api_key_env": item["job"].get("_api_key_env"), "episodes": _episode_count(runs / name),
                    "started_at": item["started_at"]} for name, item in sorted(active.items())],
        "api_accounts": [{
            "name": account["name"], "api_key_env": account["api_key_env"],
            "base_url": account.get("base_url"),
            "active": counts.get(str(account["api_key_env"]), 0),
            "max_active": (runtime_api_limits or {}).get(str(account["api_key_env"]), account.get("max_active")),
            "configured_max_active": account.get("max_active"),
            "disabled": str(account["api_key_env"]) in disabled_api_accounts,
            "disabled_reason": disabled_api_accounts.get(str(account["api_key_env"]), {}).get("reason"),
            "disabled_at": disabled_api_accounts.get(str(account["api_key_env"]), {}).get("disabled_at"),
            "last_probe_at": disabled_api_accounts.get(str(account["api_key_env"]), {}).get("last_probe_at"),
        } for account in _api_accounts(config, workers)],
    }
    state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _current_phase(
    config: dict[str, Any], active: dict[str, dict[str, Any]], *,
    runs: Path = RUNS, methods: list[str] | None = None,
) -> str | None:
    active_methods = {item["job"]["method"] for item in active.values()}
    jobs = _jobs(config, methods)
    for method in methods or config["methods"]:
        if method in active_methods:
            return method
        if any(job["method"] == method and not _valid_complete(runs / job["name"])
               and not _retry_exhausted(runs / job["name"]) for job in jobs):
            return method
    return None


def run_campaign(
    workers: int, *, output_root: Path = RUNS, methods: list[str] | None = None,
    strategy: str | None = None, branch_review: bool = False, config_path: Path = CONFIG,
) -> int:
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "campaign_state.json"
    lock_path = output_root / "campaign_runner.lock"
    if lock_path.exists():
        try:
            pid = int(lock_path.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
        except (ValueError, ProcessLookupError, PermissionError):
            lock_path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"campaign runner already active: pid {pid}")
    lock_path.write_text(str(os.getpid()), encoding="utf-8")
    config = _load_config(config_path)
    tasks_per_run = int(config.get("task_protocol", {}).get("tasks_per_run", 14))
    total_jobs = len(_jobs(config, methods))
    pending = _jobs(config, methods)
    active: dict[str, dict[str, Any]] = {}
    disabled_api_accounts: dict[str, dict[str, str]] = _disable_quota_exhausted_accounts(config, workers)
    runtime_api_limits = _initial_runtime_api_limits(config, workers)
    stopping = False

    def stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while pending or active:
            _maybe_reenable_disabled_api_accounts(config, workers, disabled_api_accounts)
            pending = [job for job in pending if not _valid_complete(output_root / job["name"]) and not _retry_exhausted(output_root / job["name"])]
            while not stopping and pending and len(active) < workers:
                _maybe_reenable_disabled_api_accounts(config, workers, disabled_api_accounts)
                if config.get("phase_ordered", True):
                    phase = _current_phase(config, active, runs=output_root, methods=methods)
                    eligible = next((index for index, candidate in enumerate(pending) if candidate["method"] == phase), None)
                else:
                    eligible = 0
                if eligible is None:
                    break
                base_job = pending.pop(eligible)
                run = output_root / base_job["name"]
                if _invalid_complete(run):
                    exhaustion = _api_exhaustion_reason(run)
                    if exhaustion:
                        failed_env = _run_config_api_key_env(run)
                        outcome = _maybe_disable_failed_api_account(
                            config, workers, failed_env, exhaustion, disabled_api_accounts,
                        )
                        if outcome == "transient":
                            _reduce_runtime_api_limit(config, failed_env, runtime_api_limits)
                    failed_episode, retained = _truncate_invalid_suffix(run)
                    print(f"[repair] {base_job['name']} from={failed_episode} retained={retained}", flush=True)
                    if branch_review:
                        from .prepare_r3_branches import prepare_run
                        static_source = RUNS / base_job["name"].replace("_credit_guided", "_static_growth")
                        if not prepare_run(static_source, run, prefix_tasks=18):
                            raise RuntimeError(f"cannot restore static branch prefix from {static_source}")
                account = _select_api_account(
                    config, active, disabled_api_accounts, workers, runtime_api_limits,
                )
                if account is None:
                    pending.insert(eligible, base_job)
                    break
                job = _job_with_api_account(base_job, account)
                run.mkdir(parents=True, exist_ok=True)
                log = (run / "scheduler.log").open("a", encoding="utf-8")
                process = subprocess.Popen(_command(job, config, run, branch_review=branch_review), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env={**os.environ, "PYTHONPYCACHEPREFIX": "/tmp/tracebench-pycache",
                                                **({"TRACE_EVO_STRATEGY": strategy} if strategy else {})})
                active[job["name"]] = {"job": job, "process": process, "log": log, "started_at": _now()}
                print(
                    f"[start] {job['name']} pid={process.pid} resume={_episode_count(run) > 0} "
                    f"api={job.get('_api_account_name')} env={job.get('_api_key_env')}",
                    flush=True,
                )

            for name, item in list(active.items()):
                code = item["process"].poll()
                if code is None:
                    continue
                item["log"].close()
                del active[name]
                run = output_root / name
                if _valid_complete(run):
                    print(f"[complete] {name}", flush=True)
                elif _invalid_complete(run):
                    exhaustion = _api_exhaustion_reason(run)
                    if exhaustion:
                        failed_env = _run_config_api_key_env(run) or item["job"].get("_api_key_env")
                        outcome = _maybe_disable_failed_api_account(
                            config, workers, str(failed_env) if failed_env else None,
                            exhaustion, disabled_api_accounts,
                        )
                        if outcome == "transient":
                            _reduce_runtime_api_limit(
                                config, str(failed_env) if failed_env else None, runtime_api_limits,
                            )
                    print(f"[invalid] {name}; retry queued", flush=True)
                    # Repair transport failures before starting fresh cells so
                    # the campaign does not carry unverifiable runs to the end.
                    pending.insert(0, _job_without_runtime_api(item["job"]))
                else:
                    print(f"[resume] {name} exit={code} episodes={_episode_count(run)}/{tasks_per_run}", flush=True)
                    pending.insert(0, _job_without_runtime_api(item["job"]))

            status = "stopping" if stopping else "running"
            if pending and not active and _select_api_account(
                config, active, disabled_api_accounts, workers, runtime_api_limits,
            ) is None:
                status = "blocked_no_enabled_api_accounts"
                _write_state(
                    active, config, status, runs=output_root, state_path=state_path,
                    methods=methods, workers=workers, disabled_api_accounts=disabled_api_accounts,
                    runtime_api_limits=runtime_api_limits,
                )
                print("[api-blocked] no enabled API accounts remain; stop campaign", flush=True)
                return 2
            _write_state(
                active, config, status, runs=output_root, state_path=state_path,
                methods=methods, workers=workers, disabled_api_accounts=disabled_api_accounts,
                runtime_api_limits=runtime_api_limits,
            )
            if stopping:
                for item in active.values():
                    item["process"].terminate()
                break
            state = json.loads(state_path.read_text(encoding="utf-8"))
            print(f"[heartbeat] complete={state['completed']}/{total_jobs} active={len(active)} pending={len(pending)}", flush=True)
            time.sleep(10)
        _write_state(
            active, config, "stopped" if stopping else "complete", runs=output_root,
            state_path=state_path, methods=methods, workers=workers,
            disabled_api_accounts=disabled_api_accounts, runtime_api_limits=runtime_api_limits,
        )
        return 130 if stopping else 0
    finally:
        for item in active.values():
            item["log"].close()
        lock_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    preliminary, _ = parser.parse_known_args()
    config = _load_config(preliminary.config)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(config["scheduler_workers"]),
        choices=(1, 2, 3, 4, 6, 8, 9, 12, 16, 18),
        help="并行运行数；默认读取 campaign_main_v03.json 的 scheduler_workers",
    )
    parser.add_argument("--output-root", type=Path, default=RUNS)
    from tracebench.method_controllers import METHOD_NAMES
    parser.add_argument("--methods", nargs="+", choices=("credit_guided", *METHOD_NAMES))
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--branch-review", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_campaign(
        args.workers, output_root=args.output_root, methods=args.methods, strategy=args.strategy,
        branch_review=args.branch_review, config_path=args.config,
    ))


if __name__ == "__main__":
    main()
