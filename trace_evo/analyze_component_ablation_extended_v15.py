"""Analyze the extended TRACE-EVO v15 component ablation campaign."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "trace_evo" / "campaign_component_ablation_v15_extended_20260728.json"
DEFAULT_RUNS = ROOT / "runs" / "component_ablation_v15_extended_20260728_review_api2_pure"
DEFAULT_STAGEC = ROOT / "trace_evo" / "stageC_v15_20260721_analysis.json"
DEFAULT_PREVIOUS_ABLATION = ROOT / "reports" / "component_ablation_v15_20260727" / "component_ablation_rows.csv"
DEFAULT_OUT = ROOT / "reports" / "component_ablation_v15_extended_20260728"

STATIC = "static_growth_v15"
ROLE_ONLY = "trace_evo_no_handoff_v15"
NO_ROLLBACK = "trace_evo_no_rollback_v15"
NO_SKILL_RECERT = "trace_evo_no_skill_recert_v15"
FULL = "trace_evo_v15"

METHOD_ORDER = (STATIC, ROLE_ONLY, NO_ROLLBACK, NO_SKILL_RECERT, FULL)
NEW_METHODS = (NO_ROLLBACK, NO_SKILL_RECERT)

METHOD_LABELS = {
    STATIC: "Static-Growth",
    ROLE_ONLY: "Role Evolution Only / w-o Handoff",
    NO_ROLLBACK: "w/o Rollback",
    NO_SKILL_RECERT: "w/o Skill Re-cert.",
    FULL: "TRACE-EVO",
}

INIT_LABELS = {
    "global_fit": "global_fit",
    "partial_mismatch": "partial_mismatch",
    "global_mismatch": "global_mismatch",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value:
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get("valid") and isinstance(row.get(key), (int, float))]
    return mean(values) if values else None


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "-"
    return f"{100.0 * float(value):.1f}%"


def _signed(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{float(value):+.{digits}f}"


def _parse_run_name(name: str, method: str) -> tuple[str, str]:
    suffix = f"_{method}"
    prefix = name[: -len(suffix)] if name.endswith(suffix) else name
    marker = "_init"
    if marker not in prefix:
        return prefix, ""
    case_id, init = prefix.rsplit(marker, 1)
    return case_id, init


def _decision_counts(decisions: Any) -> dict[str, int]:
    counts = {
        "trial_count": 0,
        "commit_count": 0,
        "rollback_signal_count": 0,
        "actual_rollback_count": 0,
        "kept_failed_assignment_count": 0,
        "repeated_failed_assignment_count": 0,
        "handoff_memory_count": 0,
        "handoff_skill_count": 0,
        "self_remedial_skill_count": 0,
    }
    if not isinstance(decisions, list):
        return counts
    seen_failed: set[str] = set()
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        action = str(decision.get("action") or decision.get("executed_action") or "")
        if "trial" in action:
            counts["trial_count"] += 1
        if "commit" in action:
            counts["commit_count"] += 1
        if "rollback" in action:
            counts["rollback_signal_count"] += 1
            if not decision.get("rollback_disabled"):
                counts["actual_rollback_count"] += 1
        if decision.get("rollback_disabled") or "kept_failed_assignment" in action:
            counts["kept_failed_assignment_count"] += 1
        if decision.get("self_remediation"):
            counts["self_remedial_skill_count"] += len(
                decision.get("self_remediation", {}).get("created_skills", []) or []
            )
        resources = decision.get("resources", {})
        if isinstance(resources, dict):
            for role_resources in resources.values():
                if not isinstance(role_resources, dict):
                    continue
                counts["handoff_memory_count"] += len(role_resources.get("memories", []) or [])
                counts["handoff_skill_count"] += len(role_resources.get("skills", []) or [])
        proposed = decision.get("proposed_assignment")
        if isinstance(proposed, dict) and ("rollback" in action or "failed" in action):
            signature = json.dumps(proposed, sort_keys=True, ensure_ascii=True)
            if signature in seen_failed:
                counts["repeated_failed_assignment_count"] += 1
            seen_failed.add(signature)
    return counts


def _trace_tool_counts(trace_path: Path) -> dict[str, int]:
    counts = {
        "procedure_invokes": 0,
        "procedure_failures": 0,
        "invalid_procedure_usage_count": 0,
        "memory_copy_count": 0,
        "skill_copy_count": 0,
        "skill_create_count": 0,
        "skill_recertify_count": 0,
    }
    if not trace_path.is_file():
        return counts
    for line in trace_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        payload = event.get("payload", {})
        tool_results = []
        if isinstance(payload, dict):
            if isinstance(payload.get("tool_results"), list):
                tool_results.extend(payload["tool_results"])
            if payload.get("tool"):
                tool_results.append(payload)
        for result in tool_results:
            if not isinstance(result, dict):
                continue
            tool = str(result.get("tool") or "")
            if tool == "procedure.invoke":
                counts["procedure_invokes"] += 1
                accepted = result.get("result", {}).get("result", {}).get("accepted")
                if result.get("ok") is False or accepted is False:
                    counts["procedure_failures"] += 1
                reason = str(result.get("result", {}).get("reason") or result.get("result", {}).get("error") or "")
                if "invalid" in reason.lower():
                    counts["invalid_procedure_usage_count"] += 1
            elif tool == "memory.copy":
                counts["memory_copy_count"] += 1
            elif tool == "skill.copy":
                counts["skill_copy_count"] += 1
            elif tool == "skill.create":
                counts["skill_create_count"] += 1
            elif tool == "skill.recertify":
                counts["skill_recertify_count"] += 1
    return counts


def _metric_row(run_dir: Path, method: str, source: str) -> dict[str, Any]:
    metrics = _load_json(run_dir / "metrics.json")
    case_id, init = _parse_run_name(run_dir.name, method)
    scorecard = metrics.get("scorecard", {})
    hard = scorecard.get("hard_outcomes", {}) if isinstance(scorecard, dict) else {}
    transfer = hard.get("transfer", {}) if isinstance(hard, dict) else {}
    heldout = hard.get("heldout", {}) if isinstance(hard, dict) else {}
    robustness = hard.get("heldout_role_robustness", {}) if isinstance(hard, dict) else {}
    accounting = metrics.get("execution_accounting", {})
    paid = accounting.get("paid_provider_usage_this_invocation", {}) if isinstance(accounting, dict) else {}
    usage = metrics.get("usage", {})
    diagnostics = metrics.get("method_diagnostics", {})
    decisions = diagnostics.get("decisions", []) if isinstance(diagnostics, dict) else []
    decision_counts = _decision_counts(decisions)
    trace_counts = _trace_tool_counts(run_dir / "trace.jsonl")
    validity = metrics.get("execution_validity", {})
    skill_statuses = metrics.get("skill_statuses", {})
    operational_skills = sum(
        1 for item in skill_statuses.values()
        if isinstance(item, dict) and item.get("status") == "operational"
    ) if isinstance(skill_statuses, dict) else 0
    return {
        "run_id": run_dir.name,
        "source": source,
        "case_id": case_id or str(metrics.get("case_id", "")),
        "initialization_profile": init,
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "valid": bool(validity.get("valid_for_comparison")),
        "work": _float(metrics.get("growth_mean_score")),
        "heldout": _float(metrics.get("heldout_mean_score")),
        "overall": _float(metrics.get("overall_mean_score")),
        "balanced_transfer": _float(transfer.get("balanced_transfer_score")),
        "heldout_catastrophic_failure_rate": _float(heldout.get("catastrophic_failure_rate")),
        "weakest_role_score": _float(robustness.get("weakest_role_score")),
        "role_dispersion": _float(robustness.get("role_gap")),
        "organization_cost": _float(metrics.get("organization", {}).get("change_cost")),
        "tokens": _float(paid.get("tokens"), _float(usage.get("total_tokens"))),
        "requests": _float(paid.get("model_requests"), _float(usage.get("model_requests"))),
        "execution_channel_failures": int(_float(validity.get("execution_channel_failure_count"))),
        "model_output_failures": int(_float(validity.get("model_output_failure_count"))),
        "operational_skill_count": operational_skills,
        **decision_counts,
        **trace_counts,
    }


def _stagec_rows(path: Path) -> list[dict[str, Any]]:
    data = _load_json(path)
    rows: list[dict[str, Any]] = []
    for row in data.get("rows", []):
        method = row.get("method")
        if method not in {STATIC, FULL}:
            continue
        rows.append({
            "run_id": row.get("run_id", ""),
            "source": str(path),
            "case_id": row.get("case_id"),
            "initialization_profile": row.get("initialization_profile"),
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "valid": bool(row.get("valid")),
            "work": _float(row.get("growth")),
            "heldout": _float(row.get("heldout")),
            "overall": _float(row.get("overall")),
            "balanced_transfer": _float(row.get("balanced_transfer")),
            "heldout_catastrophic_failure_rate": _float(row.get("heldout_catastrophic_failure_rate")),
            "weakest_role_score": _float(row.get("weakest_role_score")),
            "role_dispersion": _float(row.get("role_gap")),
            "organization_cost": _float(row.get("change_cost")),
            "trial_count": int(_float(row.get("trial_assigns"))),
            "commit_count": int(_float(row.get("commits"))),
            "rollback_signal_count": int(_float(row.get("rollbacks"))),
            "actual_rollback_count": int(_float(row.get("rollbacks"))),
            "kept_failed_assignment_count": 0,
            "repeated_failed_assignment_count": 0,
            "procedure_invokes": int(_float(row.get("procedure_invokes"))),
            "procedure_failures": 0,
            "invalid_procedure_usage_count": 0,
            "handoff_memory_count": int(_float(row.get("handoff_memories"))),
            "handoff_skill_count": int(_float(row.get("handoff_skills"))),
            "memory_copy_count": int(_float(row.get("handoff_memories"))),
            "skill_copy_count": 0,
            "skill_create_count": 0,
            "skill_recertify_count": 0,
            "operational_skill_count": int(_float(row.get("self_remedial_skills"))),
            "tokens": _float(row.get("paid_tokens")),
            "requests": _float(row.get("paid_requests")),
            "execution_channel_failures": int(_float(row.get("execution_channel_failures"))),
            "model_output_failures": int(_float(row.get("model_output_failures"))),
            "self_remedial_skill_count": int(_float(row.get("self_remedial_skills"))),
        })
    return rows


def _previous_ablation_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("method") != ROLE_ONLY:
                continue
            rows.append({
                "run_id": "",
                "source": str(path),
                "case_id": row.get("case_id"),
                "initialization_profile": row.get("init"),
                "method": ROLE_ONLY,
                "method_label": METHOD_LABELS[ROLE_ONLY],
                "valid": str(row.get("valid")) == "True",
                "work": _float(row.get("work")),
                "heldout": _float(row.get("heldout")),
                "overall": _float(row.get("overall")),
                "balanced_transfer": _float(row.get("bt")),
                "heldout_catastrophic_failure_rate": _float(row.get("heldout_cat")),
                "weakest_role_score": 0.0,
                "role_dispersion": 0.0,
                "organization_cost": _float(row.get("org_cost")),
                "trial_count": 0,
                "commit_count": 0,
                "rollback_signal_count": 0,
                "actual_rollback_count": 0,
                "kept_failed_assignment_count": 0,
                "repeated_failed_assignment_count": 0,
                "procedure_invokes": 0,
                "procedure_failures": 0,
                "invalid_procedure_usage_count": 0,
                "handoff_memory_count": 0,
                "handoff_skill_count": 0,
                "memory_copy_count": 0,
                "skill_copy_count": 0,
                "skill_create_count": 0,
                "skill_recertify_count": 0,
                "operational_skill_count": 0,
                "tokens": _float(row.get("tokens")),
                "requests": _float(row.get("requests")),
                "execution_channel_failures": int(_float(row.get("exec_failures"))),
                "model_output_failures": int(_float(row.get("model_failures"))),
                "self_remedial_skill_count": 0,
            })
    return rows


def collect(config_path: Path, runs_root: Path, stagec_path: Path, previous_ablation_path: Path) -> dict[str, Any]:
    config = _load_json(config_path)
    rows = _stagec_rows(stagec_path) + _previous_ablation_rows(previous_ablation_path)
    for method in NEW_METHODS:
        for metrics_path in sorted(runs_root.glob(f"*_{method}/metrics.json")):
            rows.append(_metric_row(metrics_path.parent, method, str(runs_root)))
    expected_new = [
        (case["case_id"], init, method)
        for case in config["cases"]
        for init in config["initialization_profiles"]
        for method in NEW_METHODS
    ]
    valid_keys = {
        (row["case_id"], row["initialization_profile"], row["method"])
        for row in rows if row.get("valid")
    }
    missing_new = [
        {"case_id": case, "initialization_profile": init, "method": method}
        for case, init, method in expected_new
        if (case, init, method) not in valid_keys
    ]
    invalid_new = [
        row for row in rows
        if row["method"] in NEW_METHODS and not row.get("valid")
    ]
    return {
        "config": config,
        "rows": rows,
        "expected_new_runs": len(expected_new),
        "missing_new_runs": missing_new,
        "invalid_new_runs": invalid_new,
    }


def summarize(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    valid = [row for row in rows if row.get("valid")]
    aggregate: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        selected = [row for row in valid if row["method"] == method]
        aggregate.append({
            "method": method,
            "method_label": METHOD_LABELS[method],
            "runs": len(selected),
            "work": _avg(selected, "work"),
            "heldout": _avg(selected, "heldout"),
            "overall": _avg(selected, "overall"),
            "balanced_transfer": _avg(selected, "balanced_transfer"),
            "heldout_catastrophic_failure_rate": _avg(selected, "heldout_catastrophic_failure_rate"),
            "organization_cost": _avg(selected, "organization_cost"),
            "trial_count": _avg(selected, "trial_count"),
            "commit_count": _avg(selected, "commit_count"),
            "rollback_signal_count": _avg(selected, "rollback_signal_count"),
            "actual_rollback_count": _avg(selected, "actual_rollback_count"),
            "kept_failed_assignment_count": _avg(selected, "kept_failed_assignment_count"),
            "procedure_invokes": _avg(selected, "procedure_invokes"),
            "procedure_failures": _avg(selected, "procedure_failures"),
            "handoff_memory_count": _avg(selected, "handoff_memory_count"),
            "handoff_skill_count": _avg(selected, "handoff_skill_count"),
            "operational_skill_count": _avg(selected, "operational_skill_count"),
            "avg_tokens": _avg(selected, "tokens"),
            "avg_requests": _avg(selected, "requests"),
        })

    by_cell = {
        (row["case_id"], row["initialization_profile"], row["method"]): row
        for row in valid
    }
    full_cells = {
        (row["case_id"], row["initialization_profile"]): row
        for row in valid if row["method"] == FULL
    }
    paired: list[dict[str, Any]] = []
    for method in NEW_METHODS:
        method_rows = [row for row in valid if row["method"] == method]
        wins = 0
        non_worse = 0
        deltas: list[dict[str, Any]] = []
        for row in method_rows:
            key = (row["case_id"], row["initialization_profile"])
            full = full_cells.get(key)
            if not full:
                continue
            delta = {
                "valid": True,
                "case_id": row["case_id"],
                "initialization_profile": row["initialization_profile"],
                "method": method,
                "method_heldout": row["heldout"],
                "trace_evo_heldout": full["heldout"],
                "delta_heldout_vs_trace_evo": row["heldout"] - full["heldout"],
                "method_balanced_transfer": row["balanced_transfer"],
                "trace_evo_balanced_transfer": full["balanced_transfer"],
                "delta_balanced_transfer_vs_trace_evo": row["balanced_transfer"] - full["balanced_transfer"],
                "method_cat": row["heldout_catastrophic_failure_rate"],
                "trace_evo_cat": full["heldout_catastrophic_failure_rate"],
                "delta_cat_vs_trace_evo": (
                    row["heldout_catastrophic_failure_rate"]
                    - full["heldout_catastrophic_failure_rate"]
                ),
            }
            deltas.append(delta)
            if delta["delta_heldout_vs_trace_evo"] > 0:
                wins += 1
            if delta["delta_heldout_vs_trace_evo"] >= 0:
                non_worse += 1
        paired.extend(deltas)
        paired.append({
            "valid": True,
            "case_id": "__summary__",
            "initialization_profile": "__all__",
            "method": method,
            "method_heldout": _avg(method_rows, "heldout"),
            "trace_evo_heldout": _avg(list(full_cells.values()), "heldout"),
            "delta_heldout_vs_trace_evo": _avg(deltas, "delta_heldout_vs_trace_evo"),
            "method_balanced_transfer": _avg(method_rows, "balanced_transfer"),
            "trace_evo_balanced_transfer": _avg(list(full_cells.values()), "balanced_transfer"),
            "delta_balanced_transfer_vs_trace_evo": _avg(deltas, "delta_balanced_transfer_vs_trace_evo"),
            "method_cat": _avg(method_rows, "heldout_catastrophic_failure_rate"),
            "trace_evo_cat": _avg(list(full_cells.values()), "heldout_catastrophic_failure_rate"),
            "delta_cat_vs_trace_evo": _avg(deltas, "delta_cat_vs_trace_evo"),
            "win_count_over_trace_evo": wins,
            "non_worse_count_against_trace_evo": non_worse,
            "paired_units": len(deltas),
        })

    init_rows: list[dict[str, Any]] = []
    for init in INIT_LABELS:
        for method in METHOD_ORDER:
            selected = [
                row for row in valid
                if row["method"] == method and row["initialization_profile"] == init
            ]
            init_rows.append({
                "initialization_profile": init,
                "method": method,
                "method_label": METHOD_LABELS[method],
                "runs": len(selected),
                "heldout": _avg(selected, "heldout"),
                "overall": _avg(selected, "overall"),
                "balanced_transfer": _avg(selected, "balanced_transfer"),
                "heldout_catastrophic_failure_rate": _avg(selected, "heldout_catastrophic_failure_rate"),
                "organization_cost": _avg(selected, "organization_cost"),
                "trial_count": _avg(selected, "trial_count"),
                "commit_count": _avg(selected, "commit_count"),
                "actual_rollback_count": _avg(selected, "actual_rollback_count"),
            })
    return aggregate, paired, init_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _method_summary_lookup(aggregate: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["method"]: row for row in aggregate}


def write_report(
    data: dict[str, Any],
    aggregate: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    init_rows: list[dict[str, Any]],
    out_dir: Path,
    runs_root: Path,
    config_path: Path,
    stagec_path: Path,
    previous_ablation_path: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = out_dir / "component_ablation_extended_rows.csv"
    aggregate_csv = out_dir / "component_ablation_extended_aggregate.csv"
    paired_csv = out_dir / "component_ablation_extended_paired_deltas.csv"
    init_csv = out_dir / "component_ablation_extended_init_stratified.csv"
    summary_md = out_dir / "component_ablation_extended_summary.md"
    status_md = out_dir / "run_status_20260728.md"

    _write_csv(rows_csv, data["rows"])
    _write_csv(aggregate_csv, aggregate)
    _write_csv(paired_csv, paired)
    _write_csv(init_csv, init_rows)

    valid_new = [
        row for row in data["rows"]
        if row["method"] in NEW_METHODS and row.get("valid")
    ]
    by_method = _method_summary_lookup(aggregate)
    paired_summary = {
        row["method"]: row for row in paired
        if row.get("case_id") == "__summary__"
    }

    lines = [
        "# Component Ablation v15 Extended Summary",
        "",
        "本报告汇总两个新增 TRACE-EVO 消融变体：`w/o Rollback` 与 `w/o Skill Re-certification`。对照组复用已有 Dola Seed / Doubao Seed 主实验结果，不重复运行。",
        "",
        "## 有效性摘要",
        "",
        f"- 新增预期 run：`{data['expected_new_runs']}`",
        f"- 新增有效 run：`{len(valid_new)}`",
        f"- 新增无效 run：`{len(data['invalid_new_runs'])}`",
        f"- 新增缺失 run：`{len(data['missing_new_runs'])}`",
        "- Replay：`disabled`，本批新增变体为真实模型调用。",
        "- 论文模型名：`Dola Seed 2.0 Pro / Dola Seed 2.0 Lite`。",
        "- 实际调用模型：`doubao-seed-2.0-pro / doubao-seed-2.0-lite`。",
        "- API：纯目录结果使用 `review-api2` / `TRACEBENCH_LLM_TOKEN_2`；报告不保存也不输出 key。",
        "",
        "## 聚合结果",
        "",
        "| Variant | Runs | Work | Heldout | Overall | BT | Heldout Cat. | Org. | Trial | Commit | RollbackSignal | ActualRollback | KeptFailed | ProcInvoke | Handoff M/S | OperationalSkill | Avg Tokens | Avg Requests |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['method_label']} | {row['runs']} | {_fmt(row['work'])} | {_fmt(row['heldout'])} | "
            f"{_fmt(row['overall'])} | {_fmt(row['balanced_transfer'])} | "
            f"{_pct(row['heldout_catastrophic_failure_rate'])} | {_fmt(row['organization_cost'])} | "
            f"{_fmt(row['trial_count'])} | {_fmt(row['commit_count'])} | "
            f"{_fmt(row['rollback_signal_count'])} | {_fmt(row['actual_rollback_count'])} | "
            f"{_fmt(row['kept_failed_assignment_count'])} | {_fmt(row['procedure_invokes'])} | "
            f"{_fmt(row['handoff_memory_count'])}/{_fmt(row['handoff_skill_count'])} | "
            f"{_fmt(row['operational_skill_count'])} | {_fmt(row['avg_tokens'], 0)} | "
            f"{_fmt(row['avg_requests'], 1)} |"
        )

    lines.extend([
        "",
        "## 相对完整 TRACE-EVO 的配对比较",
        "",
        "| Variant | Paired | ΔHeldout | ΔBT | ΔCat. | Win | Non-worse |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for method in NEW_METHODS:
        item = paired_summary.get(method, {})
        lines.append(
            f"| {METHOD_LABELS[method]} | {item.get('paired_units', 0)} | "
            f"{_signed(item.get('delta_heldout_vs_trace_evo'))} | "
            f"{_signed(item.get('delta_balanced_transfer_vs_trace_evo'))} | "
            f"{_signed(item.get('delta_cat_vs_trace_evo'))} | "
            f"{item.get('win_count_over_trace_evo', 0)} | "
            f"{item.get('non_worse_count_against_trace_evo', 0)} |"
        )

    lines.extend([
        "",
        "## 初始化分层结果",
        "",
        "| Init | Method | Runs | Heldout | Overall | BT | Heldout Cat. | Org. | Trial | Commit | ActualRollback |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in init_rows:
        lines.append(
            f"| {row['initialization_profile']} | {row['method_label']} | {row['runs']} | "
            f"{_fmt(row['heldout'])} | {_fmt(row['overall'])} | {_fmt(row['balanced_transfer'])} | "
            f"{_pct(row['heldout_catastrophic_failure_rate'])} | {_fmt(row['organization_cost'])} | "
            f"{_fmt(row['trial_count'])} | {_fmt(row['commit_count'])} | "
            f"{_fmt(row['actual_rollback_count'])} |"
        )

    no_rollback_stats = by_method.get(NO_ROLLBACK, {})
    no_recert_stats = by_method.get(NO_SKILL_RECERT, {})
    full_stats = by_method.get(FULL, {})
    no_rollback_delta_cat = None
    no_recert_delta_cat = None
    if no_rollback_stats and full_stats:
        no_rollback_delta_cat = (
            no_rollback_stats["heldout_catastrophic_failure_rate"]
            - full_stats["heldout_catastrophic_failure_rate"]
        )
    if no_recert_stats and full_stats:
        no_recert_delta_cat = (
            no_recert_stats["heldout_catastrophic_failure_rate"]
            - full_stats["heldout_catastrophic_failure_rate"]
        )

    lines.extend([
        "",
        "## 解释",
        "",
        f"- 去掉 rollback 后，检测到回滚信号但保留失败分配的均值为 `{_fmt(no_rollback_stats.get('kept_failed_assignment_count'))}`；相对完整 TRACE-EVO 的灾难失败率差值为 `{_signed(no_rollback_delta_cat)}`。如果该值高于 0，说明失败试岗变成持久拓扑错误会带来下游风险；如果接近或低于 0，则说明当前 benchmark 对永久错误换岗的惩罚仍可能不够强，或匹配器在本设置下已较准确。",
        f"- 去掉 Skill re-certification 后，operational skill 均值为 `{_fmt(no_recert_stats.get('operational_skill_count'))}`，相对完整 TRACE-EVO 的灾难失败率差值为 `{_signed(no_recert_delta_cat)}`。若分数下降或灾难失败上升，说明 Skill 不是可无条件复制的 memory；若分数相近或上升，只能解释为更激进的短期效率变体，而不能说明它更安全。",
        "",
        "## 文件索引",
        "",
        f"- 明细：`{rows_csv}`",
        f"- 聚合：`{aggregate_csv}`",
        f"- 配对差值：`{paired_csv}`",
        f"- 初始化分层：`{init_csv}`",
        f"- 运行状态：`{status_md}`",
        f"- 纯 review-api2 run 目录：`{runs_root}`",
        f"- 配置：`{config_path}`",
        f"- 复用 Stage C：`{stagec_path}`",
        f"- 复用旧消融：`{previous_ablation_path}`",
    ])
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    status_lines = [
        "# Run Status 20260728",
        "",
        f"- 配置文件：`{config_path}`",
        f"- 纯 review-api2 run 目录：`{runs_root}`",
        f"- 新增预期 run：`{data['expected_new_runs']}`",
        f"- 新增有效 run：`{len(valid_new)}`",
        f"- 新增缺失 run：`{len(data['missing_new_runs'])}`",
        f"- 新增无效 run：`{len(data['invalid_new_runs'])}`",
        "- 运行方式：先复用同一实验中已由 `review-api2` 完成的 42 个单元，再用 `review-api2` 9 并发补跑剩余 30 个单元。",
        "- 备注：混合 failover 目录保留在 `TRACEBench/runs/component_ablation_v15_extended_20260728/`，不作为纯 `review-api2` 主结果。",
        "- API key 未写入报告或 CSV。",
    ]
    if data["missing_new_runs"]:
        status_lines.extend(["", "## Missing Runs", ""])
        for item in data["missing_new_runs"]:
            status_lines.append(
                f"- `{item['case_id']}` / `{item['initialization_profile']}` / `{item['method']}`"
            )
    if data["invalid_new_runs"]:
        status_lines.extend(["", "## Invalid Runs", ""])
        for item in data["invalid_new_runs"]:
            status_lines.append(
                f"- `{item.get('run_id')}` / `{item.get('method')}` / source=`{item.get('source')}`"
            )
    status_md.write_text("\n".join(status_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--stagec-analysis", type=Path, default=DEFAULT_STAGEC)
    parser.add_argument("--previous-ablation", type=Path, default=DEFAULT_PREVIOUS_ABLATION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    data = collect(args.config, args.runs_root, args.stagec_analysis, args.previous_ablation)
    aggregate, paired, init_rows = summarize(data["rows"])
    write_report(
        data, aggregate, paired, init_rows, args.out_dir, args.runs_root,
        args.config, args.stagec_analysis, args.previous_ablation,
    )
    print(json.dumps({
        "expected_new_runs": data["expected_new_runs"],
        "valid_new_runs": sum(
            1 for row in data["rows"] if row["method"] in NEW_METHODS and row.get("valid")
        ),
        "missing_new_runs": len(data["missing_new_runs"]),
        "invalid_new_runs": len(data["invalid_new_runs"]),
        "out_dir": str(args.out_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
