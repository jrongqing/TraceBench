"""Run checkpointed Organization Oracle branches with real Agent Plan models."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracebench.ark_adapter import ArkAdapter
from tracebench.cli import _load_api_key
from tracebench.credit_controller import CreditGuidedController
from tracebench.golden_runner import GoldenCaseRunner
from tracebench.organization_oracle import (
    OrganizationCandidate,
    choose_candidate,
    enumerate_organization_candidates,
    episode_windows,
    equivalent_optima,
    prepare_checkpoint_branch,
    score_episode_window,
)
from tracebench.reliability import BudgetGuard, RetryingAdapter, RetryPolicy
from tracebench.scenario_suite import ANCHOR_CASE_IDS
from tracebench.suite_runner import suite_simulator_factory


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _resolve(path: str, config_path: Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    project_relative = ROOT / candidate
    return project_relative if project_relative.exists() or candidate.parts[:1] == ("runs",) else config_path.parent / candidate


class OracleExperiment:
    def __init__(self, config: Mapping[str, Any], config_path: Path, *, workers: int | None = None) -> None:
        self.config = deepcopy(dict(config))
        self.config_path = config_path
        self.source = _resolve(str(self.config["source_run"]), config_path)
        self.output = _resolve(str(self.config["output_root"]), config_path)
        self.output.mkdir(parents=True, exist_ok=True)
        self.spec = _read_json(self.source / "case_spec.json")
        self.source_config = _read_json(self.source / "run_config.json")
        self._validate_source()

        oracle = self.config["oracle"]
        review_by_window = {window: episode_id for episode_id, window in self.spec["review_windows"].items()}
        try:
            self.online_checkpoint = review_by_window[str(oracle["online_diagnostic_after_window"])]
            self.decision_checkpoint = review_by_window[str(oracle["decision_window"])]
        except KeyError as exc:
            raise ValueError(f"unknown review window: {exc.args[0]}") from None
        self.windows = episode_windows(self.spec, self.online_checkpoint, self.decision_checkpoint)
        checkpoint_record = _read_json(
            self.source / "episodes" / self.decision_checkpoint / "episode_result.json"
        )
        roles = checkpoint_record["state_after"]["organization"]["roles"]
        self.candidates = enumerate_organization_candidates(roles, space=str(oracle["candidate_space"]))

        api = self.config["api"]
        self.api_key_env = str(api["api_key_env"])
        self.api_key = _load_api_key(self.api_key_env)
        if not self.api_key:
            raise RuntimeError(f"{self.api_key_env} must be present in the process environment or ~/.env")
        budget = self.config["budget"]
        self.guard = BudgetGuard(
            max_model_requests=int(budget["max_model_requests"]),
            max_tokens=int(budget["max_tokens"]),
        )
        self.retry = RetryPolicy(
            max_retries=int(budget["max_retries"]), backoff_seconds=float(budget["backoff_seconds"]),
        )
        self.workers = int(workers if workers is not None else self.config.get("workers", 2))
        if self.workers < 1 or self.workers > 8:
            raise ValueError("workers must be in [1, 8]")
        self.progress_lock = Lock()
        self.progress = {
            "status": "running", "started_at": _now(), "updated_at": _now(),
            "candidate_count": len(self.candidates), "diagnostic_complete": [], "future_complete": [],
        }
        self._write_progress()

    def _validate_source(self) -> None:
        if self.spec["case_id"] in ANCHOR_CASE_IDS:
            raise ValueError("v0.1 checkpoint branches currently support declarative suite cases, not filesystem-backed anchors")
        metrics_path = self.source / "metrics.json"
        if not metrics_path.is_file():
            raise ValueError("source run must be complete")
        metrics = _read_json(metrics_path)
        if metrics.get("completed_tasks") != len(self.spec["episodes"]) + len(self.spec["heldout"]):
            raise ValueError("source run must contain the complete 24+12 stream")
        if not metrics.get("execution_validity", {}).get("valid_for_comparison"):
            raise ValueError("source run is not valid for comparison")
        if self.source_config.get("method") != "static_growth":
            raise ValueError("source run must use static_growth so every branch shares an unmodified checkpoint")

    def run(self) -> dict[str, Any]:
        nonkeep = [candidate for candidate in self.candidates if candidate.candidate_id != "keep"]
        self._run_phase("diagnostic", nonkeep, stop_after=self.decision_checkpoint)
        self._run_phase("future", nonkeep, stop_after=None)
        rows = [self._candidate_row(candidate) for candidate in self.candidates]
        oracle = self.config["oracle"]
        cost_weight = float(oracle["change_cost_weight"])
        online = choose_candidate(rows, score_key="online_diagnostic", cost_weight=cost_weight)
        clairvoyant = choose_candidate(rows, score_key="future", cost_weight=cost_weight)
        tolerance = float(oracle["equivalent_optimum_tolerance"])
        best_future_mean = float(clairvoyant["future"]["mean_score"])
        source_row = next(row for row in rows if row["candidate"]["candidate_id"] == "keep")
        credit_decision, credit_row = self._credit_guided_on_source_history(rows)
        full_count = len(self.windows["full"])
        source_net = _net_mean(source_row, "full", cost_weight, full_count)
        credit_net = _net_mean(credit_row, "full", cost_weight, full_count)
        online_net = _net_mean(online, "full", cost_weight, full_count)
        clairvoyant_net = _net_mean(clairvoyant, "full", cost_weight, full_count)
        available_gap = clairvoyant_net - source_net
        summary = {
            "version": "organization_oracle_v0.1",
            "status": "complete",
            "completed_at": _now(),
            "scope": {
                "case_id": self.spec["case_id"], "scenario_id": self.spec["scenario_id"],
                "source_run": str(self.source), "candidate_space": oracle["candidate_space"],
                "candidate_count": len(rows), "online_diagnostic_checkpoint": self.online_checkpoint,
                "decision_checkpoint": self.decision_checkpoint,
                "future_episode_count": len(self.windows["future"]),
                "global_ceiling_claimed": oracle["candidate_space"] == "exhaustive_permutations",
            },
            "protocol": {
                "online": "selects by real counterfactual replay of completed tasks after the prior checkpoint; no future tasks are used for selection",
                "clairvoyant": "selects ex post by real replay of all post-decision growth and held-out tasks",
                "task_answer_oracle_used": False,
                "knowledge_migration": "memory and skill ownership remain attached to employees across role changes",
                "change_cost_weight": cost_weight,
                "equivalent_optimum_tolerance_mean_points": tolerance,
                "single_rollout_per_candidate": True,
            },
            "baseline": _selection_summary(source_row, cost_weight, "keep"),
            "credit_guided_controlled": {
                **_selection_summary(credit_row, cost_weight, "credit_guided_on_shared_history"),
                "decision": credit_decision,
                "full_net_mean_score": credit_net,
            },
            "oracle_online": _selection_summary(online, cost_weight, "online_diagnostic"),
            "oracle_clairvoyant": _selection_summary(clairvoyant, cost_weight, "future"),
            "equivalent_clairvoyant_optima": equivalent_optima(
                rows, score_key="future", best_mean=best_future_mean, tolerance=tolerance,
            ),
            "gaps": {
                "online_minus_static_full_mean": float(online["full"]["mean_score"]) - float(source_row["full"]["mean_score"]),
                "clairvoyant_minus_static_full_mean": float(clairvoyant["full"]["mean_score"]) - float(source_row["full"]["mean_score"]),
                "clairvoyant_minus_online_full_mean": float(clairvoyant["full"]["mean_score"]) - float(online["full"]["mean_score"]),
                "clairvoyant_minus_static_heldout_mean": float(clairvoyant["heldout"]["mean_score"]) - float(source_row["heldout"]["mean_score"]),
                "clairvoyant_minus_credit_guided_controlled_full_mean": float(clairvoyant["full"]["mean_score"]) - float(credit_row["full"]["mean_score"]),
                "online_minus_credit_guided_controlled_full_net_mean": online_net - credit_net,
                "credit_guided_fraction_of_available_net_gain": (
                    (credit_net - source_net) / available_gap if available_gap > 0 else None
                ),
            },
            "net_full_mean_scores": {
                "static": source_net, "credit_guided_controlled": credit_net,
                "oracle_online": online_net, "oracle_clairvoyant": clairvoyant_net,
            },
            "credit_guided_end_to_end_repeat": self._end_to_end_credit_summary(),
            "api": {
                "base_url": self.config["api"]["base_url"], "api_key_env": self.api_key_env,
                "strong_model": self.config["api"]["strong_model"], "light_model": self.config["api"]["light_model"],
            },
            "new_branch_budget_usage": self._persisted_branch_usage(),
            "candidates": rows,
            "limitations": [
                "A local-transposition run is an exact ceiling only inside that declared action set; it is a lower bound on the 5! assignment ceiling.",
                "One temperature-zero rollout per candidate does not remove provider nondeterminism or winner-selection bias.",
                "The online replay oracle assumes completed-task counterfactual replay is computationally available at the review checkpoint.",
            ],
        }
        _write_json(self.output / "oracle_summary.json", summary)
        self.progress.update({"status": "complete", "updated_at": _now()})
        self._write_progress()
        return summary

    def _run_phase(self, phase: str, candidates: list[OrganizationCandidate], *, stop_after: str | None) -> None:
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=f"oracle-{phase}") as pool:
            future_to_candidate = {
                pool.submit(self._run_branch, phase, candidate, stop_after): candidate
                for candidate in candidates
            }
            for future in as_completed(future_to_candidate):
                candidate = future_to_candidate[future]
                future.result()
                with self.progress_lock:
                    self.progress[f"{phase}_complete"].append(candidate.candidate_id)
                    self.progress[f"{phase}_complete"].sort()
                    self.progress["updated_at"] = _now()
                    self._write_progress()
                print(f"[{phase}] complete {candidate.candidate_id}", flush=True)

    def _run_branch(self, phase: str, candidate: OrganizationCandidate, stop_after: str | None) -> None:
        checkpoint = self.online_checkpoint if phase == "diagnostic" else self.decision_checkpoint
        branch = self.output / phase / candidate.candidate_id
        prepare_checkpoint_branch(
            self.source, branch, checkpoint_episode_id=checkpoint, candidate=candidate,
        )
        expected_last = stop_after or self.windows["full"][-1]
        metrics_path = branch / "metrics.json"
        if (branch / "episodes" / expected_last / "episode_result.json").is_file() and metrics_path.is_file():
            return
        adapters, retrying = self._adapters()
        _write_json(branch / "run_config.json", {
            "kind": "tracebench_organization_oracle_branch_v0.1", "phase": phase,
            "candidate": candidate.to_dict(), "source_run": str(self.source),
            "base_url": self.config["api"]["base_url"], "api_key_env": self.api_key_env,
            "strong_model": self.config["api"]["strong_model"], "light_model": self.config["api"]["light_model"],
            "thinking": self.config["api"]["thinking"], "stop_after_episode_id": stop_after,
        })
        runner = GoldenCaseRunner(
            self.spec, adapters, branch,
            model_assignments={employee_id: adapter["model"] for employee_id, adapter in retrying.items()},
            simulator_factory=suite_simulator_factory(self.spec["case_id"]),
            learning_enabled=True, organization_updates_enabled=False,
            organization_policy="leader_review", resume=True, stop_after_episode_id=stop_after,
        )
        runner.run()
        _write_json(branch / "retry_errors.json", [
            record.__dict__ for item in retrying.values() for record in item["adapter"].error_records
        ])

    def _adapters(self) -> tuple[dict[str, RetryingAdapter], dict[str, dict[str, Any]]]:
        api = self.config["api"]
        budget = self.config["budget"]
        adapters: dict[str, RetryingAdapter] = {}
        records: dict[str, dict[str, Any]] = {}
        for employee_id, employee in self.spec["initialization"]["employees"].items():
            model = api["strong_model"] if employee["model_tier"] == "strong" else api["light_model"]
            base = ArkAdapter(
                api_key=self.api_key, model=str(model), base_url=str(api["base_url"]),
                timeout=float(budget["request_timeout"]), max_tokens=int(budget["max_output_tokens"]),
                thinking=str(api["thinking"]),
            )
            adapter = RetryingAdapter(base, retry_policy=self.retry, budget_guard=self.guard)
            adapters[employee_id] = adapter
            records[employee_id] = {"model": str(model), "adapter": adapter}
        return adapters, records

    def _candidate_row(self, candidate: OrganizationCandidate) -> dict[str, Any]:
        diagnostic_root = self.source if candidate.candidate_id == "keep" else self.output / "diagnostic" / candidate.candidate_id
        future_root = self.source if candidate.candidate_id == "keep" else self.output / "future" / candidate.candidate_id
        metrics = _read_json(future_root / "metrics.json")
        return {
            "candidate": candidate.to_dict(),
            "online_diagnostic": score_episode_window(diagnostic_root, self.windows["online_diagnostic"]),
            "prefix_through_decision": score_episode_window(self.source, self.windows["prefix"]),
            "future_growth": score_episode_window(future_root, self.windows["future_growth"]),
            "heldout": score_episode_window(future_root, self.windows["heldout"]),
            "future": score_episode_window(future_root, self.windows["future"]),
            "full": score_episode_window(future_root, self.windows["full"]),
            "execution_validity": metrics["execution_validity"],
            "model_output_failure_count": metrics["execution_validity"]["model_output_failure_count"],
        }

    def _credit_guided_on_source_history(
        self, rows: list[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], Mapping[str, Any]]:
        decision_index = self.windows["prefix"].index(self.decision_checkpoint)
        history = []
        for episode_id in self.windows["prefix"][: decision_index + 1]:
            record = _read_json(self.source / "episodes" / episode_id / "episode_result.json")
            evaluation = record["evaluation"]
            history.append({
                "episode_id": episode_id, "score": evaluation["score"],
                "success": evaluation["success"], "stages": record["stages"],
            })
        state = _read_json(
            self.source / "episodes" / self.decision_checkpoint / "episode_result.json"
        )["state_after"]
        decision = CreditGuidedController().decide(
            review_window=str(self.config["oracle"]["decision_window"]),
            history=history, state=state, employees=self.spec["initialization"]["employees"],
        )
        roles = dict(state["organization"]["roles"])
        action = decision["actions"][0]
        args = json.loads(action["args_json"])
        if action["tool"] == "organization.update":
            for first, second in args.get("swap_roles", []):
                roles[first], roles[second] = roles[second], roles[first]
        match = next((row for row in rows if row["candidate"]["roles"] == roles), None)
        if match is None:
            raise ValueError("credit-guided action is outside the declared candidate space")
        public_decision = {
            "controller": decision["controller"], "action": decision["action"],
            "reason": decision["reason"], "selected_candidate_id": match["candidate"]["candidate_id"],
        }
        return public_decision, match

    def _end_to_end_credit_summary(self) -> dict[str, Any] | None:
        path = self.config.get("credit_guided_run")
        if not path:
            return None
        run = _resolve(str(path), self.config_path)
        metrics = _read_json(run / "metrics.json")
        config = _read_json(run / "run_config.json")
        return {
            "run": str(run), "base_url": config.get("base_url"),
            "growth_mean_score": metrics["growth_mean_score"],
            "heldout_mean_score": metrics["heldout_mean_score"],
            "overall_mean_score": metrics["overall_mean_score"],
            "organization": metrics["organization"],
            "execution_validity": metrics["execution_validity"],
            "interpretation": "independent end-to-end repeat; pre-decision trajectory is not held fixed",
        }

    def _persisted_branch_usage(self) -> dict[str, Any]:
        successful_responses = 0
        tokens = 0
        successful_latency_ms = 0.0
        retry_attempts = 0
        for phase, episode_ids in (
            ("diagnostic", self.windows["online_diagnostic"]),
            ("future", self.windows["future"]),
        ):
            for candidate in self.candidates:
                if candidate.candidate_id == "keep":
                    continue
                branch = self.output / phase / candidate.candidate_id
                for episode_id in episode_ids:
                    record = _read_json(branch / "episodes" / episode_id / "episode_result.json")
                    usage_records = [
                        stage["usage"] for stage in record.get("stages", [])
                        if isinstance(stage.get("usage"), Mapping)
                    ]
                    review = record.get("review")
                    if isinstance(review, Mapping) and isinstance(review.get("usage"), Mapping) and review["usage"]:
                        usage_records.append(review["usage"])
                    for usage in usage_records:
                        successful_responses += 1
                        tokens += int(usage.get("total_tokens", 0))
                        successful_latency_ms += float(usage.get("latency_ms", 0.0))
                errors_path = branch / "retry_errors.json"
                if errors_path.is_file():
                    retry_attempts += len(_read_json(errors_path))
        return {
            "model_requests": successful_responses + retry_attempts,
            "successful_responses": successful_responses,
            "retry_attempts": retry_attempts,
            "tokens": tokens,
            "successful_response_latency_ms": successful_latency_ms,
            "source": "reconstructed_from_episode_usage_and_retry_records",
        }

    def _write_progress(self) -> None:
        _write_json(self.output / "progress.json", self.progress)


def _selection_summary(row: Mapping[str, Any], cost_weight: float, selected_by: str) -> dict[str, Any]:
    score = row[selected_by if selected_by in row else "future"]
    cost = int(row["candidate"]["transition_cost"])
    return {
        "selected_by": selected_by,
        "candidate": row["candidate"],
        "selection_score_sum": score["score_sum"],
        "selection_net_score_sum": float(score["score_sum"]) - cost_weight * cost,
        "growth_mean_score": (
            float(row["prefix_through_decision"]["score_sum"]) + float(row["future_growth"]["score_sum"])
        ) / 24,
        "heldout_mean_score": row["heldout"]["mean_score"],
        "overall_mean_score": row["full"]["mean_score"],
        "future_mean_score": row["future"]["mean_score"],
        "transition_cost": cost,
        "model_output_failure_count": row["model_output_failure_count"],
    }


def _net_mean(row: Mapping[str, Any], score_key: str, cost_weight: float, count: int) -> float:
    return (
        float(row[score_key]["score_sum"])
        - cost_weight * int(row["candidate"]["transition_cost"])
    ) / count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("organization_oracle_pilot_v01.json")))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    experiment = OracleExperiment(_read_json(config_path), config_path, workers=args.workers)
    try:
        summary = experiment.run()
    except Exception:
        experiment.progress.update({"status": "failed", "updated_at": _now()})
        experiment._write_progress()
        raise
    print(json.dumps({
        "status": summary["status"], "candidate_count": summary["scope"]["candidate_count"],
        "oracle_online": summary["oracle_online"]["candidate"]["candidate_id"],
        "oracle_clairvoyant": summary["oracle_clairvoyant"]["candidate"]["candidate_id"],
        "output": str(experiment.output),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
