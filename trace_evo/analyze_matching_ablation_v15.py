"""Analyze TRACE-EVO v1.5 capability-first matching ablations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGEC_ROOT = ROOT / "runs" / "research_v15_stageC_main_20260721"
DEFAULT_ABLATION_ROOT = ROOT / "runs" / "matching_ablation_v15_review_api2_20260727"
DEFAULT_OUT_DIR = ROOT / "paper" / "aaai2027" / "分析实验" / "Capability_First_Matching_Ablation_20260727"

FULL = "trace_evo_v15"
VARIANTS = (
    FULL,
    "trace_evo_experience_first_v15",
    "trace_evo_capability_only_v15",
    "trace_evo_static_demand_v15",
    "trace_evo_no_capacity_align_v15",
)

LABELS = {
    FULL: "Full TRACE-EVO",
    "trace_evo_experience_first_v15": "Experience-First",
    "trace_evo_capability_only_v15": "Capability-Only",
    "trace_evo_static_demand_v15": "Static-Demand",
    "trace_evo_no_capacity_align_v15": "No-CapacityAlign",
}

INIT_LABELS = {
    "global_fit": "整体匹配",
    "partial_mismatch": "局部错配",
    "global_mismatch": "整体错配",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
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
    prefix = name[:-len(suffix)] if name.endswith(suffix) else name
    marker = "_init"
    if marker not in prefix:
        return prefix, ""
    case_id, init = prefix.rsplit(marker, 1)
    return case_id, init


def _decision_counts(diagnostics: dict[str, Any]) -> dict[str, int]:
    decisions = diagnostics.get("decisions", [])
    counts = {
        "trial_assign": 0,
        "commit": 0,
        "rollback": 0,
        "keep": 0,
        "self_remediation": 0,
        "handoff_memory": 0,
        "handoff_skill": 0,
    }
    if not isinstance(decisions, list):
        return counts
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        action = str(decision.get("action") or decision.get("executed_action") or "")
        if "trial" in action:
            counts["trial_assign"] += 1
        if "commit" in action:
            counts["commit"] += 1
        if "rollback" in action:
            counts["rollback"] += 1
        if action.startswith("keep"):
            counts["keep"] += 1
        if decision.get("self_remediation"):
            counts["self_remediation"] += 1
        resources = decision.get("resources", {})
        if isinstance(resources, dict):
            for role_resources in resources.values():
                if isinstance(role_resources, dict):
                    counts["handoff_memory"] += len(role_resources.get("memories", []) or [])
                    counts["handoff_skill"] += len(role_resources.get("skills", []) or [])
    return counts


def _row(root: Path, run_dir: Path, method: str) -> dict[str, Any]:
    metrics = _load(run_dir / "metrics.json")
    case_id, init = _parse_run_name(run_dir.name, method)
    scorecard = metrics.get("scorecard", {})
    hard = scorecard.get("hard_outcomes", {}) if isinstance(scorecard, dict) else {}
    transfer = hard.get("transfer", {}) if isinstance(hard, dict) else {}
    heldout = hard.get("heldout", {}) if isinstance(hard, dict) else {}
    robustness = hard.get("heldout_role_robustness", {}) if isinstance(hard, dict) else {}
    accounting = metrics.get("execution_accounting", {})
    paid = accounting.get("paid_provider_usage_this_invocation", {}) if isinstance(accounting, dict) else {}
    logical = accounting.get("logical_successful_response_usage", {}) if isinstance(accounting, dict) else {}
    replay = accounting.get("response_replay_stats", {}) if isinstance(accounting, dict) else {}
    decisions = _decision_counts(metrics.get("method_diagnostics", {}))
    return {
        "run_id": run_dir.name,
        "source_root": str(root),
        "case_id": case_id or str(metrics.get("case_id", "")),
        "init_profile": init,
        "init_label": INIT_LABELS.get(init, init),
        "method": method,
        "method_label": LABELS.get(method, method),
        "valid": bool(metrics.get("execution_validity", {}).get("valid_for_comparison")),
        "growth": _num(metrics.get("growth_mean_score")),
        "heldout": _num(metrics.get("heldout_mean_score")),
        "overall": _num(metrics.get("overall_mean_score")),
        "balanced_transfer": _num(transfer.get("balanced_transfer_score")),
        "transfer_gap": _num(transfer.get("heldout_minus_growth")),
        "retention": _num(transfer.get("retention_ratio")),
        "catfail": _num(heldout.get("catastrophic_failure_rate")),
        "weakest_role": str(robustness.get("weakest_role", "")),
        "weakest_role_score": _num(robustness.get("weakest_role_score")),
        "org_cost": _num(metrics.get("organization", {}).get("change_cost")),
        "paid_requests": _num(paid.get("model_requests")),
        "paid_tokens": _num(paid.get("tokens")),
        "logical_requests": _num(logical.get("model_requests")),
        "logical_tokens": _num(logical.get("total_tokens")),
        "replay_hits": _num(replay.get("cache_hits")),
        "replay_misses": _num(replay.get("cache_misses")),
        **decisions,
    }


def collect(stagec_root: Path, ablation_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root, methods in ((stagec_root, (FULL,)), (ablation_root, VARIANTS[1:])):
        for method in methods:
            for metrics_path in sorted(root.glob(f"*_{method}/metrics.json")):
                rows.append(_row(root, metrics_path.parent, method))
    return rows


def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get("valid") and isinstance(row.get(key), (int, float))]
    return mean(values) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row["valid"]]
    summary: dict[str, Any] = {}
    for method in VARIANTS:
        selected = [row for row in valid if row["method"] == method]
        summary[method] = {
            "label": LABELS[method],
            "n": len(selected),
            "growth": _avg(selected, "growth"),
            "heldout": _avg(selected, "heldout"),
            "overall": _avg(selected, "overall"),
            "balanced_transfer": _avg(selected, "balanced_transfer"),
            "catfail": _avg(selected, "catfail"),
            "weakest_role": _avg(selected, "weakest_role_score"),
            "org_cost": _avg(selected, "org_cost"),
            "trial_assign": _avg(selected, "trial_assign"),
            "commit": _avg(selected, "commit"),
            "rollback": _avg(selected, "rollback"),
            "self_remediation": _avg(selected, "self_remediation"),
            "handoff_memory": _avg(selected, "handoff_memory"),
            "handoff_skill": _avg(selected, "handoff_skill"),
            "paid_requests": _avg(selected, "paid_requests"),
            "paid_tokens": _avg(selected, "paid_tokens"),
            "replay_hit_rate": (
                sum(row["replay_hits"] for row in selected)
                / max(1.0, sum(row["replay_hits"] + row["replay_misses"] for row in selected))
                if selected else None
            ),
        }
    full = summary[FULL]
    for method, item in summary.items():
        item["delta_heldout_vs_full"] = (
            None if item["heldout"] is None or full["heldout"] is None else item["heldout"] - full["heldout"]
        )
        item["delta_bt_vs_full"] = (
            None if item["balanced_transfer"] is None or full["balanced_transfer"] is None
            else item["balanced_transfer"] - full["balanced_transfer"]
        )
        item["delta_catfail_vs_full"] = (
            None if item["catfail"] is None or full["catfail"] is None else item["catfail"] - full["catfail"]
        )

    by_init: dict[str, dict[str, Any]] = defaultdict(dict)
    for init in INIT_LABELS:
        init_rows = [row for row in valid if row["init_profile"] == init]
        for method in VARIANTS:
            selected = [row for row in init_rows if row["method"] == method]
            by_init[init][method] = {
                "n": len(selected),
                "heldout": _avg(selected, "heldout"),
                "balanced_transfer": _avg(selected, "balanced_transfer"),
                "catfail": _avg(selected, "catfail"),
                "org_cost": _avg(selected, "org_cost"),
            }

    expected = 36 * len(VARIANTS)
    observed_keys = {(row["case_id"], row["init_profile"], row["method"]) for row in valid}
    missing = [
        {"case_id": case, "init_profile": init, "method": method}
        for case in sorted({row["case_id"] for row in rows})
        for init in INIT_LABELS
        for method in VARIANTS
        if (case, init, method) not in observed_keys
    ]
    return {
        "valid_rows": len(valid),
        "all_rows": len(rows),
        "expected_rows": expected,
        "missing_cells": missing,
        "invalid_rows": [row for row in rows if not row["valid"]],
        "method_summary": summary,
        "init_summary": by_init,
    }


def write_outputs(rows: list[dict[str, Any]], report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "matching_ablation_cells.csv"
    json_path = out_dir / "matching_ablation_summary.json"
    md_path = out_dir / "matching_ablation_report.md"
    fields = [
        "run_id", "case_id", "init_profile", "method", "valid", "growth", "heldout",
        "overall", "balanced_transfer", "catfail", "weakest_role", "weakest_role_score",
        "org_cost", "trial_assign", "commit", "rollback", "self_remediation",
        "handoff_memory", "handoff_skill", "paid_requests", "paid_tokens",
        "logical_requests", "logical_tokens", "replay_hits", "replay_misses",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    json_path.write_text(json.dumps({"rows": rows, **report}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Capability-First Matching Ablation v15",
        "",
        "本报告比较 Full TRACE-EVO 与 4 个只改变岗位匹配矩阵的消融变体。Full TRACE-EVO 复用已有 Stage C Doubao Pro/Lite 结果；新增变体按 12 case x 3 初始化执行，当前报告反映已经完成且有效的运行。",
        "",
        "## 完整性",
        "",
        f"- 有效行数：{report['valid_rows']} / {report['expected_rows']}",
        f"- 无效行数：{len(report['invalid_rows'])}",
        f"- 缺失 cell：{len(report['missing_cells'])}",
        "",
        "## 方法均值",
        "",
        "| 方法 | N | Growth | Heldout | BT | CatFail | WeakestRole | OrgCost | Trial | Commit | Rollback | SelfRepair | Handoff M/S | ΔHeldout vs Full | ΔBT vs Full | ΔCatFail vs Full | PaidReq | PaidTok | ReplayHit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in VARIANTS:
        item = report["method_summary"][method]
        lines.append(
            "| "
            + " | ".join([
                item["label"], str(item["n"]), _fmt(item["growth"]), _fmt(item["heldout"]),
                _fmt(item["balanced_transfer"]), _pct(item["catfail"]), _fmt(item["weakest_role"]),
                _fmt(item["org_cost"]), _fmt(item["trial_assign"]), _fmt(item["commit"]),
                _fmt(item["rollback"]), _fmt(item["self_remediation"]),
                f"{_fmt(item['handoff_memory'])}/{_fmt(item['handoff_skill'])}",
                _signed(item["delta_heldout_vs_full"]), _signed(item["delta_bt_vs_full"]),
                _signed(item["delta_catfail_vs_full"]), _fmt(item["paid_requests"], 1),
                _fmt(item["paid_tokens"], 0), _pct(item["replay_hit_rate"]),
            ])
            + " |"
        )
    lines.extend([
        "",
        "## 初始化分层",
        "",
        "| 初始化 | 方法 | N | Heldout | BT | CatFail | OrgCost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for init, label in INIT_LABELS.items():
        for method in VARIANTS:
            item = report["init_summary"][init][method]
            lines.append(
                f"| {label} | {LABELS[method]} | {item['n']} | {_fmt(item['heldout'])} | "
                f"{_fmt(item['balanced_transfer'])} | {_pct(item['catfail'])} | {_fmt(item['org_cost'])} |"
            )
    lines.extend([
        "",
        "## 文件",
        "",
        f"- 明细 CSV：`{csv_path}`",
        f"- 结构化 JSON：`{json_path}`",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stagec-root", type=Path, default=DEFAULT_STAGEC_ROOT)
    parser.add_argument("--ablation-root", type=Path, default=DEFAULT_ABLATION_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    rows = collect(args.stagec_root, args.ablation_root)
    report = summarize(rows)
    write_outputs(rows, report, args.out_dir)
    print(json.dumps({
        "valid_rows": report["valid_rows"],
        "expected_rows": report["expected_rows"],
        "invalid_rows": len(report["invalid_rows"]),
        "missing_cells": len(report["missing_cells"]),
        "out_dir": str(args.out_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
