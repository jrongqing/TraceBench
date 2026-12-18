"""Small, dependency-free CLI for TRACEBench v0.1 generation and smoke runs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
from typing import Any

from .runner import run_episode, write_episode_run
from .templates import build_pilot_manifest
from .validation import validate_manifest
from .organization import build_organization_manifest, validate_organization_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracebench")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate the fixed v0.1 pilot manifest")
    generate.add_argument("--output", required=True)
    validate = commands.add_parser("validate-benchmark", help="validate a generated v0.1 manifest")
    validate.add_argument("--benchmark", required=True)
    generate_main = commands.add_parser("generate-main", help="generate the 3/5/8-person Main manifest")
    generate_main.add_argument("--output", required=True)
    validate_main = commands.add_parser("validate-main", help="validate a generated Main manifest")
    validate_main.add_argument("--benchmark", required=True)
    org_generate = commands.add_parser("generate-organization", help="generate the fixed 5/8-person organization benchmark")
    org_generate.add_argument("--output", required=True)
    org_validate = commands.add_parser("validate-organization", help="validate a generated organization benchmark")
    org_validate.add_argument("--benchmark", required=True)
    smoke = commands.add_parser("smoke", help="run the deterministic scripted smoke fixture")
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--episodes-per-stream", type=int, default=5)
    ark = commands.add_parser("ark-smoke", help="run a short real-LLM TRACEBench stream")
    ark.add_argument("--output", required=True)
    ark.add_argument("--template", choices=["DEP", "INT", "REP", "MEM"], default="MEM")
    ark.add_argument("--seed", type=int, default=4101)
    ark.add_argument("--start", type=int, default=1)
    ark.add_argument("--count", type=int, default=3)
    ark.add_argument("--model", default="doubao-seed-2.0-pro")
    ark.add_argument("--base-url", default="https://example.invalid/api/coding/v3")
    pilot = commands.add_parser("ark-pilot", help="run a bounded, resumable real-LLM PilotBench slice")
    pilot.add_argument("--output", required=True)
    pilot.add_argument("--templates", nargs="+", choices=["DEP", "INT", "REP", "MEM"], default=["MEM"])
    pilot.add_argument("--seeds", nargs="+", type=int)
    pilot.add_argument("--start", type=int, default=1)
    pilot.add_argument("--count", type=int, default=3)
    pilot.add_argument("--model", default="doubao-seed-2.0-pro")
    pilot.add_argument("--base-url", default="https://example.invalid/api/coding/v3")
    pilot.add_argument("--max-model-requests", type=int, default=24)
    pilot.add_argument("--max-tokens", type=int, default=24000)
    pilot.add_argument("--max-retries", type=int, default=1)
    pilot.add_argument("--max-output-tokens", type=int, default=512)
    pilot.add_argument("--request-timeout", type=float, default=120.0)
    main_smoke = commands.add_parser("ark-main-smoke", help="run a bounded real-LLM 5/8-person MainBench slice")
    main_smoke.add_argument("--output", required=True)
    main_smoke.add_argument("--team-size", choices=[5, 8], type=int, required=True)
    main_smoke.add_argument("--profile", required=True)
    main_smoke.add_argument("--template", choices=["DEP", "INT", "REP", "MEM"], default="MEM")
    main_smoke.add_argument("--count", type=int, default=1)
    main_smoke.add_argument("--strong-model", default="doubao-seed-2.0-pro")
    main_smoke.add_argument("--default-model", default="doubao-seed-2.0-lite")
    main_smoke.add_argument("--base-url", default="https://example.invalid/api/coding/v3")
    main_smoke.add_argument("--max-model-requests", type=int, default=16)
    main_smoke.add_argument("--max-tokens", type=int, default=24000)
    main_smoke.add_argument("--max-retries", type=int, default=1)
    main_smoke.add_argument("--max-output-tokens", type=int, default=512)
    main_smoke.add_argument("--request-timeout", type=float, default=120.0)
    golden_scripted = commands.add_parser("golden-scripted", help="run one complete executable golden case with the deterministic oracle")
    golden_scripted.add_argument("--output", required=True)
    golden_scripted.add_argument("--case", choices=["atlaspay", "northstar"], required=True)
    golden_scripted.add_argument("--scenario")
    golden_ark = commands.add_parser("golden-ark", help="run one complete executable golden case with real Ark models")
    golden_ark.add_argument("--output", required=True)
    golden_ark.add_argument("--case", choices=["atlaspay", "northstar"], required=True)
    golden_ark.add_argument("--scenario")
    golden_ark.add_argument("--strong-model", default="doubao-seed-2.0-pro")
    golden_ark.add_argument("--default-model", default="doubao-seed-2.0-lite")
    golden_ark.add_argument("--base-url", default="https://example.invalid/api/coding/v3")
    golden_ark.add_argument("--max-model-requests", type=int, default=160)
    golden_ark.add_argument("--max-tokens", type=int, default=600000)
    golden_ark.add_argument("--max-retries", type=int, default=1)
    golden_ark.add_argument("--max-output-tokens", type=int, default=1200)
    golden_ark.add_argument("--request-timeout", type=float, default=180.0)
    golden_ark.add_argument("--thinking", choices=["enabled", "disabled", "auto"], default="disabled")
    from .scenario_suite import CASE_SUITE_IDS
    from .research_cases import INITIALIZATION_PROFILES as RESEARCH_INITIALIZATIONS, RESEARCH_CASES
    from .research_v11_cases import INITIALIZATION_PROFILES_V11, RESEARCH_V11_CASES
    from .research_v12_cases import INITIALIZATION_PROFILES_V12, RESEARCH_V12_CASES
    from .research_v13_cases import INITIALIZATION_PROFILES_V13, RESEARCH_V13_CASES
    from .research_v14_cases import INITIALIZATION_PROFILES_V14, RESEARCH_V14_CASES
    from .research_v15_cases import INITIALIZATION_PROFILES_V15, RESEARCH_V15_CASES
    commands.add_parser("suite-list", help="list the 12 selected Main case worlds")
    suite_generate = commands.add_parser("suite-generate", help="write the selected 12-case Main manifest")
    suite_generate.add_argument("--output", required=True)
    suite_smoke = commands.add_parser("suite-smoke", help="run deterministic Oracle closure for selected suite cases")
    suite_smoke.add_argument("--output", required=True)
    suite_smoke.add_argument("--cases", nargs="+", choices=CASE_SUITE_IDS)
    suite_ark = commands.add_parser("suite-ark", help="run one suite case with real Ark models")
    suite_ark.add_argument("--output", required=True)
    suite_ark.add_argument(
        "--case", choices=[
            *CASE_SUITE_IDS, *RESEARCH_CASES, *RESEARCH_V11_CASES, *RESEARCH_V12_CASES, *RESEARCH_V13_CASES,
            *RESEARCH_V14_CASES, *RESEARCH_V15_CASES,
        ],
        required=True,
    )
    suite_ark.add_argument("--scenario")
    suite_ark.add_argument("--role-seed", type=int, help="deterministic employee-to-role initialization seed")
    from .model_allocations import MODEL_ALLOCATIONS
    suite_ark.add_argument(
        "--model-allocation", choices=sorted(MODEL_ALLOCATIONS),
        help="predefined five-agent Pro/Lite assignment (M00-M11)",
    )
    from .initialization_profiles import PROFILE_TEST_TARGETS
    suite_ark.add_argument(
        "--initialization-profile", choices=sorted(
            set(PROFILE_TEST_TARGETS) | set(RESEARCH_INITIALIZATIONS)
            | set(INITIALIZATION_PROFILES_V11) | set(INITIALIZATION_PROFILES_V12)
            | set(INITIALIZATION_PROFILES_V13) | set(INITIALIZATION_PROFILES_V14)
            | set(INITIALIZATION_PROFILES_V15),
        ),
        help="named initial organization condition",
    )
    from .method_controllers import METHOD_NAMES
    suite_ark.add_argument(
        "--method", choices=["static_no_growth", "dynamic", "credit_guided", *METHOD_NAMES],
        default="static_growth", help="registered baseline or TRACE-RKE method for a controlled comparison",
    )
    suite_ark.add_argument("--resume", action="store_true", help="resume from durable completed episode records in --output")
    suite_ark.add_argument(
        "--stop-after-episode-id",
        help="bounded integration-test stop point; omitted for complete benchmark runs",
    )
    suite_ark.add_argument(
        "--recompute-skipped-review-on-resume", action="store_true",
        help="branch from a static prefix by recomputing its skipped organization review",
    )
    suite_ark.add_argument("--strong-model", default="doubao-seed-2.0-pro")
    suite_ark.add_argument("--default-model", default="doubao-seed-2.0-lite")
    suite_ark.add_argument("--base-url", default="https://example.invalid/api/coding/v3")
    suite_ark.add_argument(
        "--api-key-env", default="TRACEBENCH_LLM_TOKEN",
        help="credential environment variable to load from the process or ~/.env; the value is never persisted",
    )
    suite_ark.add_argument(
        "--strong-base-url",
        help="override provider base URL for strong-tier employees; defaults to --base-url",
    )
    suite_ark.add_argument(
        "--strong-api-key-env",
        help="override credential env var for strong-tier employees; defaults to --api-key-env",
    )
    suite_ark.add_argument(
        "--default-base-url",
        help="override provider base URL for non-strong employees; defaults to --base-url",
    )
    suite_ark.add_argument(
        "--default-api-key-env",
        help="override credential env var for non-strong employees; defaults to --api-key-env",
    )
    suite_ark.add_argument(
        "--strong-max-output-tokens", type=int,
        help="override max output tokens for strong-tier employees; defaults to --max-output-tokens",
    )
    suite_ark.add_argument(
        "--default-max-output-tokens", type=int,
        help="override max output tokens for non-strong employees; defaults to --max-output-tokens",
    )
    suite_ark.add_argument("--max-model-requests", type=int, default=240)
    suite_ark.add_argument("--max-tokens", type=int, default=600000)
    suite_ark.add_argument("--max-retries", type=int, default=1)
    suite_ark.add_argument("--retry-backoff-seconds", type=float, default=1.0)
    suite_ark.add_argument("--retry-max-backoff-seconds", type=float, default=30.0)
    suite_ark.add_argument("--max-output-tokens", type=int, default=1200)
    suite_ark.add_argument("--request-timeout", type=float, default=180.0)
    suite_ark.add_argument("--thinking", choices=["enabled", "disabled", "auto"], default="disabled")
    suite_ark.add_argument(
        "--response-replay-from",
        help=(
            "JSONL cache from a paired source run. Only exact public request plus model-identity matches "
            "are replayed; all other stages call the provider normally."
        ),
    )
    suite_ark.add_argument(
        "--response-cache-out",
        help="write successful public responses to an auditable JSONL exact-request cache",
    )
    suite_ark.add_argument(
        "--guided-contract-repair-attempts", type=int, choices=[0, 1, 2], default=0,
        help="growth-stage retries after exact deterministic contract diagnostics; frozen tasks never receive guidance",
    )
    args = parser.parse_args(argv)
    if args.command == "generate":
        output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(build_pilot_manifest(), indent=2, sort_keys=True), encoding="utf-8")
        print(output)
        return 0
    if args.command == "validate-benchmark":
        payload = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
        validate_manifest(payload)
        print("valid")
        return 0
    if args.command == "generate-main":
        from .mainbench import write_main_manifest
        print(write_main_manifest(args.output))
        return 0
    if args.command == "validate-main":
        from .mainbench import validate_main_manifest
        validate_main_manifest(json.loads(Path(args.benchmark).read_text(encoding="utf-8")))
        print("valid")
        return 0
    if args.command == "generate-organization":
        output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(build_organization_manifest(), indent=2, sort_keys=True), encoding="utf-8")
        print(output)
        return 0
    if args.command == "validate-organization":
        payload = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
        validate_organization_manifest(payload)
        print("valid")
        return 0
    if args.command == "ark-smoke":
        return _run_ark_smoke(args)
    if args.command == "ark-pilot":
        return _run_ark_pilot(args)
    if args.command == "ark-main-smoke":
        return _run_ark_main_smoke(args)
    if args.command == "golden-scripted":
        return _run_golden_scripted(args)
    if args.command == "golden-ark":
        return _run_golden_ark(args)
    if args.command == "suite-list":
        from .scenario_suite import suite_catalog
        print(json.dumps(suite_catalog(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "suite-generate":
        from .scenario_suite import write_suite_manifest
        print(write_suite_manifest(args.output))
        return 0
    if args.command == "suite-smoke":
        return _run_suite_smoke(args)
    if args.command == "suite-ark":
        return _run_suite_ark(args)
    return _run_smoke(Path(args.output), args.episodes_per_stream)


def _run_smoke(output: Path, episodes_per_stream: int) -> int:
    if not 1 <= episodes_per_stream <= 20:
        raise ValueError("--episodes-per-stream must be in [1, 20]")
    manifest = build_pilot_manifest()
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    records: list[dict[str, Any]] = []
    for stream in manifest["streams"]:
        for episode in stream["episodes"][:episodes_per_stream]:
            run = run_episode(episode)
            write_episode_run(run, output / "episodes" / episode["task_id"])
            records.append({"task_id": run.task_id, **run.evaluation.to_dict()})
    (output / "metrics.json").write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    print(f"completed {len(records)} scripted episodes in {output}")
    return 0


def _run_ark_smoke(args: Any) -> int:
    from .agent_runner import run_agent_episode, write_agent_episode_run
    from .ark_adapter import adapter_for_base_url
    from .templates import build_stream

    api_key = os.environ.get("TRACEBENCH_LLM_TOKEN")
    if not api_key:
        raise RuntimeError("TRACEBENCH_LLM_TOKEN must be present in the process environment")
    stream = build_stream(args.template, args.seed).to_dict()
    start_index = args.start - 1
    if args.start < 1 or args.count < 1 or start_index + args.count > len(stream["episodes"]):
        raise ValueError("requested episode range is outside the stream")
    AdapterClass = adapter_for_base_url(args.base_url)
    adapter = AdapterClass(api_key=api_key, model=args.model, base_url=args.base_url, timeout=60.0)
    adapters = {"agent_A": adapter, "agent_B": adapter, "agent_C": adapter}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for episode in stream["episodes"][start_index : start_index + args.count]:
        run = run_agent_episode(episode, adapters, memories={"agent_A": {"legacy_rule": "Use the prior policy only if it remains active."}, "agent_C": {"verification_checklist": "Compare the final answer to the active rule and supplied artifacts."}})
        write_agent_episode_run(run, output / "episodes" / episode["task_id"])
        records.append({"task_id": run.task_id, "answer": run.answer, **run.evaluation.to_dict(), "model_requests": run.model_requests})
    (output / "metrics.json").write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    (output / "run_config.json").write_text(json.dumps({"template": args.template, "seed": args.seed, "start": args.start, "count": args.count, "model": args.model, "base_url": args.base_url}, indent=2, sort_keys=True), encoding="utf-8")
    print(f"completed {len(records)} real-LLM episodes in {output}")
    return 0


def _run_ark_pilot(args: Any) -> int:
    """Run a bounded real-model slice with durable artifacts and a shared budget."""
    from .ark_adapter import adapter_for_base_url
    from .memory import MemoryStore
    from .metrics import aggregate_runs
    from .pilot import PilotRunner
    from .reliability import BudgetGuard, RetryingAdapter, RetryPolicy

    api_key = os.environ.get("TRACEBENCH_LLM_TOKEN")
    if not api_key:
        raise RuntimeError("TRACEBENCH_LLM_TOKEN must be present in the process environment")
    if args.start < 1 or args.count < 1 or args.start + args.count - 1 > 20:
        raise ValueError("--start and --count must select episodes within [1, 20]")
    if args.max_model_requests < 4 or args.max_tokens < 1 or args.max_retries < 0 or args.max_output_tokens < 32 or args.request_timeout <= 0:
        raise ValueError("budget limits must be non-negative and request budget must allow one episode")

    manifest = build_pilot_manifest()
    selected = []
    seed_filter = set(args.seeds or [])
    for stream in manifest["streams"]:
        if stream["template"] not in args.templates:
            continue
        if seed_filter and stream["seed"] not in seed_filter:
            continue
        selected.append({**stream, "episodes": stream["episodes"][args.start - 1 : args.start - 1 + args.count]})
    if not selected:
        raise ValueError("no streams match --templates and --seeds")

    guard = BudgetGuard(max_model_requests=args.max_model_requests, max_tokens=args.max_tokens)
    retry = RetryPolicy(max_retries=args.max_retries, backoff_seconds=args.retry_backoff_seconds)
    AdapterClass = adapter_for_base_url(args.base_url)
    base_adapter = AdapterClass(
        api_key=api_key, model=args.model, base_url=args.base_url, timeout=args.request_timeout,
        max_tokens=args.max_output_tokens,
    )
    adapters = {agent_id: RetryingAdapter(base_adapter, retry_policy=retry, budget_guard=guard) for agent_id in ("agent_A", "agent_B", "agent_C")}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "kind": "tracebench_real_pilot_config", "templates": args.templates, "seeds": args.seeds,
        "start": args.start, "count": args.count, "model": args.model, "base_url": args.base_url,
        "max_model_requests": args.max_model_requests, "max_tokens": args.max_tokens,
        "max_retries": args.max_retries, "max_output_tokens": args.max_output_tokens,
        "request_timeout": args.request_timeout,
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    result = PilotRunner(selected, adapters, MemoryStore(), output, "fixed_roles_memory_outcomes_v0").run()
    metrics = aggregate_runs(output)
    metrics["budget_usage"] = {"model_requests": guard.usage.model_requests, "tokens": guard.usage.tokens, "latency_ms": guard.usage.latency_ms}
    metrics["retry_errors"] = [record.__dict__ for adapter in adapters.values() for record in adapter.error_records]
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"completed": len(result.completed), "resumed": len(result.resumed), "failed": len(result.failed), "budget_usage": metrics["budget_usage"], "output": str(output)}, sort_keys=True))
    return 0 if result.ok else 2


def _run_ark_main_smoke(args: Any) -> int:
    from .ark_adapter import adapter_for_base_url
    from .mainbench import build_main_manifest
    from .memory import MemoryStore
    from .organization_runner import run_organization_episode, write_organization_episode_run
    from .pilot import PilotRunner
    from .reliability import BudgetGuard, RetryingAdapter, RetryPolicy

    api_key = os.environ.get("TRACEBENCH_LLM_TOKEN")
    if not api_key:
        raise RuntimeError("TRACEBENCH_LLM_TOKEN must be present in the process environment")
    if args.count < 1 or args.count > 24 or args.max_model_requests < args.team_size or args.max_tokens < 1 or args.max_retries < 0 or args.max_output_tokens < 32 or args.request_timeout <= 0:
        raise ValueError("invalid MainBench count or budget limits")
    manifest = build_main_manifest()
    candidates = [
        stream for stream in manifest["streams"]
        if stream["team_size"] == args.team_size and stream["organization_profile"] == args.profile and stream["template"] == args.template
    ]
    if not candidates:
        raise ValueError("no MainBench stream matches team size, profile, and template")
    stream = dict(candidates[0])
    stream["episodes"] = stream["episodes"][:args.count]
    guard = BudgetGuard(max_model_requests=args.max_model_requests, max_tokens=args.max_tokens)
    retry = RetryPolicy(max_retries=args.max_retries, backoff_seconds=args.retry_backoff_seconds)
    adapters = {}
    AdapterClass = adapter_for_base_url(args.base_url)
    for agent_id, attributes in stream["initial_organization"]["employee_attributes"].items():
        model = args.strong_model if attributes["model_tier"] == "strong" else args.default_model
        base = AdapterClass(api_key=api_key, model=model, base_url=args.base_url, timeout=args.request_timeout, max_tokens=args.max_output_tokens)
        adapters[agent_id] = RetryingAdapter(base, retry_policy=retry, budget_guard=guard)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "kind": "tracebench_main_real_smoke", "team_size": args.team_size, "profile": args.profile,
        "template": args.template, "count": args.count, "strong_model": args.strong_model,
        "default_model": args.default_model, "max_model_requests": args.max_model_requests,
        "max_tokens": args.max_tokens, "max_output_tokens": args.max_output_tokens,
        "request_timeout": args.request_timeout,
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    result = PilotRunner(
        [stream], adapters, MemoryStore(), output, "mainbench_fixed_organization_smoke_v0",
        episode_runner=run_organization_episode, episode_writer=write_organization_episode_run,
    ).run()
    summary = {"completed": len(result.completed), "resumed": len(result.resumed), "failed": len(result.failed), "budget_usage": guard.usage.__dict__, "output": str(output)}
    (output / "main_smoke_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if result.ok else 2


def _run_golden_scripted(args: Any) -> int:
    from .golden_cases import build_golden_case
    from .golden_runner import GoldenCaseRunner, GoldenOracleAdapter

    spec = build_golden_case(args.case, args.scenario)
    oracle = GoldenOracleAdapter(args.case, spec)
    adapters = {employee_id: oracle for employee_id in spec["initialization"]["employees"]}
    result = GoldenCaseRunner(spec, adapters, args.output).run()
    print(json.dumps({
        "case_id": result.case_id, "scenario_id": result.scenario_id,
        "completed_tasks": result.completed, "mean_score": result.mean_score,
        "output": str(args.output),
    }, ensure_ascii=False, sort_keys=True))
    return 0


def _run_golden_ark(args: Any) -> int:
    return _run_case_ark(args, suite=False)


def _run_suite_ark(args: Any) -> int:
    return _run_case_ark(args, suite=True)


def _run_case_ark(args: Any, *, suite: bool) -> int:
    from .ark_adapter import adapter_for_base_url, adapter_provider_label
    from .golden_runner import GoldenCaseRunner
    from .reliability import BudgetGuard, RetryingAdapter, RetryPolicy
    from .response_replay import ExactReplayAdapter, ExactResponseReplayCache

    if suite:
        from .research_cases import RESEARCH_CASES, build_research_case, research_simulator_factory
        from .research_v11_cases import RESEARCH_V11_CASES, build_research_v11_case, research_v11_simulator_factory
        from .research_v12_cases import RESEARCH_V12_CASES, build_research_v12_case, research_v12_simulator_factory
        from .research_v13_cases import RESEARCH_V13_CASES, build_research_v13_case, research_v13_simulator_factory
        from .research_v14_cases import RESEARCH_V14_CASES, build_research_v14_case, research_v14_simulator_factory
        from .research_v15_cases import RESEARCH_V15_CASES, build_research_v15_case, research_v15_simulator_factory

        research_case = args.case in RESEARCH_CASES
        research_v11_case = args.case in RESEARCH_V11_CASES
        research_v12_case = args.case in RESEARCH_V12_CASES
        research_v13_case = args.case in RESEARCH_V13_CASES
        research_v14_case = args.case in RESEARCH_V14_CASES
        research_v15_case = args.case in RESEARCH_V15_CASES
        if research_case or research_v11_case or research_v12_case or research_v13_case or research_v14_case or research_v15_case:
            if getattr(args, "role_seed", None) is not None or getattr(args, "model_allocation", None) is not None:
                raise ValueError("Research v1-v1.5 fixes employee identity/model capacity; role_seed and model_allocation are not allowed")
            if getattr(args, "scenario", None) is not None:
                raise ValueError("Research v1-v1.5 uses --initialization-profile instead of --scenario")
            profile = getattr(args, "initialization_profile", None) or "partial_mismatch"
            if research_v11_case:
                spec = build_research_v11_case(args.case, profile)
                simulator_factory = research_v11_simulator_factory(args.case)
            elif research_v12_case:
                spec = build_research_v12_case(args.case, profile)
                simulator_factory = research_v12_simulator_factory(args.case)
            elif research_v13_case:
                spec = build_research_v13_case(args.case, profile)
                simulator_factory = research_v13_simulator_factory(args.case)
            elif research_v14_case:
                spec = build_research_v14_case(args.case, profile)
                simulator_factory = research_v14_simulator_factory(args.case)
            elif research_v15_case:
                spec = build_research_v15_case(args.case, profile)
                simulator_factory = research_v15_simulator_factory(args.case)
            else:
                spec = build_research_case(args.case, profile)
                simulator_factory = research_simulator_factory(args.case)
        else:
            from .scenario_suite import build_suite_case
            from .suite_runner import suite_simulator_factory
            spec = build_suite_case(
                args.case, args.scenario, role_seed=getattr(args, "role_seed", None),
                initialization_profile=getattr(args, "initialization_profile", None),
            )
            model_allocation = getattr(args, "model_allocation", None)
            if model_allocation:
                from .model_allocations import apply_model_allocation
                spec = apply_model_allocation(spec, model_allocation)
            simulator_factory = suite_simulator_factory(args.case)
    else:
        from .golden_cases import build_golden_case
        spec = build_golden_case(args.case, args.scenario)
        simulator_factory = None

    # Preserve a method-independent fingerprint before a controller annotates
    # its own method profile or episode metadata. This is the pairing key for
    # a Static-vs-TRACE-EVO comparison; the later full-spec hash remains useful
    # for exact replay of a particular method run.
    paired_task_sha256 = _paired_task_sha256(spec)
    method = getattr(args, "method", "dynamic")
    method_controller = None
    review_signal_provider = None
    if suite and method not in {"static_no_growth", "dynamic", "credit_guided"}:
        from .method_controllers import build_method_controller
        method_controller = build_method_controller(method)
        if spec.get("benchmark_version") == "tracebench-research-v1.5":
            from .research_protocol import controller_configuration_view
            controller_view = controller_configuration_view(spec)
            method_controller.configure_spec(controller_view)
            spec["method_profile"] = deepcopy(controller_view.get("method_profile", {}))
            for episode in spec.get("episodes", []):
                if isinstance(episode, dict):
                    episode["method"] = method
        else:
            method_controller.configure_spec(spec)
    if suite and spec.get("benchmark_version") == "tracebench-research-v1":
        from .research_controllers import RESEARCH_V1_METHODS
        if method not in RESEARCH_V1_METHODS:
            raise ValueError(f"Research v1 requires one of the predefined methods: {', '.join(RESEARCH_V1_METHODS)}")
    if suite and spec.get("benchmark_version") == "tracebench-research-v1.1":
        from .research_v11_controllers import RESEARCH_V11_METHODS
        if method not in RESEARCH_V11_METHODS:
            raise ValueError(f"Research v1.1 requires one of the predefined methods: {', '.join(RESEARCH_V11_METHODS)}")
    if suite and spec.get("benchmark_version") == "tracebench-research-v1.2":
        from .research_v12_controllers import RESEARCH_V12_METHODS
        if method not in RESEARCH_V12_METHODS:
            raise ValueError(f"Research v1.2 requires one of the predefined methods: {', '.join(RESEARCH_V12_METHODS)}")
        if getattr(args, "guided_contract_repair_attempts", 0):
            raise ValueError(
                "Research v1.2 forbids guided contract repair because it would disclose the hidden correct selection"
            )
    if suite and spec.get("benchmark_version") == "tracebench-research-v1.3":
        from .research_v13_controllers import RESEARCH_V13_METHODS
        if method not in RESEARCH_V13_METHODS:
            raise ValueError(f"Research v1.3 requires one of the predefined methods: {', '.join(RESEARCH_V13_METHODS)}")
        if getattr(args, "guided_contract_repair_attempts", 0):
            raise ValueError(
                "Research v1.3 forbids guided contract repair because it would disclose hidden contract values"
            )
    if suite and spec.get("benchmark_version") == "tracebench-research-v1.4":
        from .research_v14_controllers import RESEARCH_V14_METHODS
        if method not in RESEARCH_V14_METHODS:
            raise ValueError(f"Research v1.4 requires one of the predefined methods: {', '.join(RESEARCH_V14_METHODS)}")
        if getattr(args, "guided_contract_repair_attempts", 0):
            raise ValueError(
                "Research v1.4 forbids guided contract repair because it would disclose hidden contract values"
            )
    if suite and spec.get("benchmark_version") == "tracebench-research-v1.5":
        from .research_v15_controllers import RESEARCH_V15_METHODS
        if method not in RESEARCH_V15_METHODS:
            raise ValueError(f"Research v1.5 requires one of the predefined methods: {', '.join(RESEARCH_V15_METHODS)}")
        if getattr(args, "guided_contract_repair_attempts", 0):
            raise ValueError(
                "Research v1.5 forbids guided contract repair because it would disclose private business contract values"
            )

    api_key_env = getattr(args, "api_key_env", "TRACEBENCH_LLM_TOKEN")
    strong_route = {
        "base_url": getattr(args, "strong_base_url", None) or args.base_url,
        "api_key_env": getattr(args, "strong_api_key_env", None) or api_key_env,
        "max_output_tokens": getattr(args, "strong_max_output_tokens", None) or args.max_output_tokens,
    }
    default_route = {
        "base_url": getattr(args, "default_base_url", None) or args.base_url,
        "api_key_env": getattr(args, "default_api_key_env", None) or api_key_env,
        "max_output_tokens": getattr(args, "default_max_output_tokens", None) or args.max_output_tokens,
    }
    route_keys: dict[str, str] = {}
    for route in (strong_route, default_route):
        env_name = str(route["api_key_env"])
        if (
            not isinstance(route["max_output_tokens"], int)
            or isinstance(route["max_output_tokens"], bool)
            or route["max_output_tokens"] < 32
        ):
            raise ValueError("per-route max output tokens must be an integer >= 32")
        if env_name not in route_keys:
            key = _load_api_key(env_name)
            if not key:
                raise RuntimeError(f"{env_name} must be present in the process environment or ~/.env")
            route_keys[env_name] = key
    required_worker_requests = _required_worker_requests_for_run(
        spec, getattr(args, "stop_after_episode_id", None),
    )
    if args.max_model_requests < required_worker_requests or args.max_tokens < 1 or args.max_retries < 0 or args.max_output_tokens < 32 or args.request_timeout <= 0:
        raise ValueError(
            f"Run budget must allow at least {required_worker_requests} worker requests and use positive limits"
        )

    guard = BudgetGuard(max_model_requests=args.max_model_requests, max_tokens=args.max_tokens)
    retry = RetryPolicy(
        max_retries=args.max_retries,
        backoff_seconds=args.retry_backoff_seconds,
        max_backoff_seconds=args.retry_max_backoff_seconds,
    )
    replay_cache = None
    replay_source = getattr(args, "response_replay_from", None)
    replay_output = getattr(args, "response_cache_out", None)
    if replay_source or replay_output:
        replay_cache = ExactResponseReplayCache(read_path=replay_source, write_path=replay_output)
    adapters = {}
    model_assignments = {}
    provider_routes = {
        "strong": {
            "base_url": str(strong_route["base_url"]),
            "api_key_env": str(strong_route["api_key_env"]),
            "max_output_tokens": int(strong_route["max_output_tokens"]),
            "provider": adapter_provider_label(str(strong_route["base_url"])),
        },
        "light": {
            "base_url": str(default_route["base_url"]),
            "api_key_env": str(default_route["api_key_env"]),
            "max_output_tokens": int(default_route["max_output_tokens"]),
            "provider": adapter_provider_label(str(default_route["base_url"])),
        },
    }
    provider_label = (
        provider_routes["strong"]["provider"]
        if provider_routes["strong"] == provider_routes["light"]
        else "mixed-http-api"
    )
    for employee_id, employee in spec["initialization"]["employees"].items():
        model = args.strong_model if employee["model_tier"] == "strong" else args.default_model
        tier = "strong" if employee["model_tier"] == "strong" else "light"
        route = provider_routes[tier]
        AdapterClass = adapter_for_base_url(route["base_url"])
        model_assignments[employee_id] = model
        base = AdapterClass(
            api_key=route_keys[route["api_key_env"]], model=model, base_url=route["base_url"],
            timeout=args.request_timeout, max_tokens=route["max_output_tokens"], thinking=args.thinking,
        )
        adapter = RetryingAdapter(base, retry_policy=retry, budget_guard=guard)
        if replay_cache is not None:
            adapter = ExactReplayAdapter(
                adapter,
                cache=replay_cache,
                model_identity={
                    "provider": route["provider"],
                    "base_url": route["base_url"],
                    "model": model,
                    "max_output_tokens": route["max_output_tokens"],
                    "thinking": args.thinking,
                },
            )
        adapters[employee_id] = adapter
    if method in {
        "profile_guided_evolution_v0_2", "trace_evo_align_v0_1", "trace_evo_align_v0_2",
        "trace_evo_align_v0_2_tx", "trace_evo_global_align_v0_3_tx",
        "capability_first_global_align_v0_1", "capability_first_global_align_v0_2",
        "capability_first_with_team_sharing_v0_1",
        "align_knowledge_only_v0_2", "align_role_only_v0_2",
    }:
        from .review_signals import CodingReviewSignalProvider

        strong_adapter_class = adapter_for_base_url(provider_routes["strong"]["base_url"])
        judge = RetryingAdapter(strong_adapter_class(
            api_key=route_keys[provider_routes["strong"]["api_key_env"]],
            model=args.strong_model, base_url=provider_routes["strong"]["base_url"],
            timeout=args.request_timeout,
            max_tokens=provider_routes["strong"]["max_output_tokens"],
            thinking=args.thinking,
        ), retry_policy=retry, budget_guard=guard)
        review_signal_provider = CodingReviewSignalProvider(adapters, judge)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "kind": "tracebench_suite_real_v0_5_rke" if suite else "tracebench_golden_real_v0_2_main", "case_id": args.case,
        "scenario_id": spec["scenario_id"], "strong_model": args.strong_model,
        "default_model": args.default_model, "model_assignments": model_assignments,
        "base_url": args.base_url, "max_model_requests": args.max_model_requests,
        "max_tokens": args.max_tokens, "max_retries": args.max_retries,
        "retry_backoff_seconds": args.retry_backoff_seconds,
        "retry_max_backoff_seconds": args.retry_max_backoff_seconds,
        "max_output_tokens": args.max_output_tokens, "request_timeout": args.request_timeout,
        "thinking": args.thinking,
        "api_key_env": api_key_env,
        "role_seed": getattr(args, "role_seed", None),
        "model_allocation": getattr(args, "model_allocation", None),
        "initialization_profile": getattr(args, "initialization_profile", None),
        "method": getattr(args, "method", "dynamic"),
        "api_provider": provider_label,
        "model_provider_routes": provider_routes,
        "agent_model_binding": "fixed_for_full_run",
        "resume": getattr(args, "resume", False),
        "recompute_skipped_review_on_resume": getattr(args, "recompute_skipped_review_on_resume", False),
        "guided_contract_repair_attempts": getattr(args, "guided_contract_repair_attempts", 0),
        "stop_after_episode_id": getattr(args, "stop_after_episode_id", None),
        "initial_roles": spec["initialization"]["roles"],
        "case_spec_sha256": _canonical_sha256(spec),
        "paired_task_sha256": paired_task_sha256,
        "implementation_sha256": _research_implementation_hashes()
        if spec.get("benchmark_version") in {
            "tracebench-research-v1.1", "tracebench-research-v1.2", "tracebench-research-v1.3",
            "tracebench-research-v1.4", "tracebench-research-v1.5",
        } else {},
        "response_replay": replay_cache.configuration if replay_cache is not None else None,
    }
    (output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    runner_kwargs = {
        "model_assignments": model_assignments,
        "learning_enabled": method != "static_no_growth",
        "organization_updates_enabled": (
            method in {"dynamic", "credit_guided"}
            or bool(method_controller and method_controller.organization_changes)
        ),
        "organization_policy": "credit_guided" if method == "credit_guided" else "leader_review",
        "method_controller": method_controller,
        "review_signal_provider": review_signal_provider,
        "resume": getattr(args, "resume", False),
        "recompute_skipped_review_on_resume": getattr(args, "recompute_skipped_review_on_resume", False),
        "guided_contract_repair_attempts": getattr(args, "guided_contract_repair_attempts", 0),
        "stop_after_episode_id": getattr(args, "stop_after_episode_id", None),
    }
    if simulator_factory is not None:
        runner_kwargs["simulator_factory"] = simulator_factory
    result = GoldenCaseRunner(spec, adapters, output, **runner_kwargs).run()
    retry_errors = [record.__dict__ for adapter in adapters.values() for record in adapter.error_records]
    # ``result.usage`` counts logical worker-stage responses. With exact
    # response replay that can be larger than paid API traffic, so the
    # provider budget must come directly from the network-facing guard.
    provider_budget = {
        "model_requests": guard.usage.model_requests,
        "tokens": guard.usage.tokens,
        "latency_ms": guard.usage.latency_ms,
    }
    metrics_path = output / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["execution_accounting"] = {
        "logical_successful_response_usage": result.usage,
        "paid_provider_usage_this_invocation": provider_budget,
        "response_replay_stats": replay_cache.stats if replay_cache is not None else None,
        "interpretation": (
            "logical usage counts all completed worker-stage responses; paid usage counts only actual provider "
            "requests, excluding exact-response replay hits"
        ),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "case_id": result.case_id, "scenario_id": result.scenario_id,
        "completed_tasks": result.completed, "mean_score": result.mean_score,
        "successful_response_usage": result.usage,
        "budget_usage": provider_budget,
        "accounting_policy": (
            "successful_response_usage is logical completed-stage usage; budget_usage is paid provider usage "
            "for this invocation and excludes exact-response replay hits"
        ),
        "retry_errors": retry_errors,
        "response_replay_stats": replay_cache.stats if replay_cache is not None else None,
        "execution_validity": json.loads((output / "metrics.json").read_text(encoding="utf-8"))["execution_validity"],
        "output": str(output),
    }
    (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def _run_suite_smoke(args: Any) -> int:
    from .scenario_suite import CASE_SUITE_IDS, suite_catalog
    from .suite_runner import run_suite_oracle

    selected = tuple(args.cases or CASE_SUITE_IDS)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for case_id in selected:
        result = run_suite_oracle(case_id, output / "cases" / case_id)
        records.append({
            "case_id": case_id, "scenario_id": result.scenario_id,
            "completed_tasks": result.completed, "mean_score": result.mean_score,
        })
    summary = {
        "version": "suite-v0.5-rke", "selected_cases": list(selected),
        "case_count": len(records), "completed_tasks": sum(record["completed_tasks"] for record in records),
        "all_full_score": all(record["mean_score"] == 10.0 for record in records),
        "results": records, "catalog": [item for item in suite_catalog() if item["case_id"] in selected],
    }
    (output / "suite_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("case_count", "completed_tasks", "all_full_score")}, sort_keys=True))
    return 0 if summary["all_full_score"] else 2


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _paired_task_sha256(spec: Mapping[str, Any]) -> str:
    """Fingerprint a case before any method controller adds its metadata."""
    return _canonical_sha256(spec)


def _required_worker_requests_for_run(spec: Mapping[str, Any], stop_after_episode_id: str | None) -> int:
    """Return the worker-call floor for a full run or an explicit bounded slice."""
    episodes = list(spec.get("episodes", [])) + list(spec.get("heldout", []))
    if stop_after_episode_id is not None:
        selected: list[Mapping[str, Any]] = []
        for episode in episodes:
            selected.append(episode)
            if str(episode.get("episode_id")) == stop_after_episode_id:
                break
        else:
            raise ValueError("stop_after_episode_id must identify an episode in the case")
        episodes = selected
    return sum(
        _stage_worker_request_floor(stage)
        for episode in episodes for stage in episode.get("stages", [])
    )


def _stage_worker_request_floor(stage: Mapping[str, Any]) -> int:
    """Count a bounded document-retrieval follow-up in the public call budget."""
    raw = stage.get("max_agent_rounds", 1)
    if isinstance(raw, bool):
        raise ValueError("max_agent_rounds must be an integer")
    try:
        rounds = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_agent_rounds must be an integer") from exc
    if rounds < 1 or rounds > 2:
        raise ValueError("max_agent_rounds must be between one and two")
    return rounds


def _research_implementation_hashes() -> dict[str, str]:
    """Record exact local implementation inputs for a versioned Research run.

    The mapping intentionally excludes configuration credentials and runtime
    traces. It lets a later report distinguish a changed benchmark/controller
    implementation from a changed model response.
    """
    root = Path(__file__).resolve().parent
    names = (
        "agents.py", "ark_adapter.py", "cli.py", "declarative_simulator.py", "golden_runner.py",
        "reliability.py",
        "research_protocol.py", "research_v11_cases.py", "research_v11_controllers.py", "research_v11_profiles.py",
        "research_v12_cases.py", "research_v12_controllers.py",
        "research_v13_cases.py", "research_v13_controllers.py",
        "research_v14_cases.py", "research_v14_controllers.py",
        "research_v15_cases.py", "research_v15_controllers.py", "research_v15_simulator.py",
        "research_v11_programs.py", "rke.py",
    )
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in names
    }


def _load_api_key(env_name: str = "TRACEBENCH_LLM_TOKEN") -> str:
    """Load one named local credential without invoking a shell or logging it."""
    if not isinstance(env_name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", env_name):
        raise ValueError("api key environment variable must use uppercase shell identifier syntax")
    value = os.environ.get(env_name, "").strip()
    if value:
        return value
    env_file = Path.home() / ".env"
    if not env_file.is_file():
        return ""
    found = ""
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        if not line.startswith(f"{env_name}="):
            continue
        candidate = line.split("=", 1)[1].strip()
        if candidate:
            try:
                parsed = shlex.split(candidate, comments=True)
            except ValueError:
                continue
            if len(parsed) == 1 and parsed[0]:
                found = parsed[0]
    return found


def _load_trace_api_key() -> str:
    """Backward-compatible TRACEBENCH_LLM_TOKEN loader."""
    return _load_api_key("TRACEBENCH_LLM_TOKEN")


if __name__ == "__main__":
    raise SystemExit(main())
