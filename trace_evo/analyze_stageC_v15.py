"""Analyze TRACE-EVO v1.5 Stage C 12-case main campaign results."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any

from trace_evo.analyze_stageB_v15 import (
    PROFILE_LABELS,
    _fmt,
    _fmt_list,
    _load_json,
    _mean,
    _row,
)
from trace_evo.campaign_runner import _jobs


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "trace_evo" / "campaign_stageC_v15_20260721.json"
DEFAULT_RUNS = ROOT / "runs" / "research_v15_stageC_main_20260721"
DEFAULT_REPORT = ROOT / "reports" / "TRACE_EVO_V15_StageC主实验_20260721.md"
DEFAULT_ANALYSIS = ROOT / "trace_evo" / "stageC_v15_20260721_analysis.json"

METHOD_LABELS = {
    "static_growth_v15": "Static-Growth v15",
    "shared_workflow_memory_v15": "Shared-Workflow-Memory v15",
    "skill_library_transfer_v15": "Skill-Library-Transfer v15",
    "trace_evo_v15": "TRACE-EVO v15",
}

BASELINES = (
    "static_growth_v15",
    "shared_workflow_memory_v15",
    "skill_library_transfer_v15",
)
TRACE = "trace_evo_v15"


def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
    return mean(values) if values else None


def analyze(config_path: Path, runs_root: Path) -> dict[str, Any]:
    config = _load_json(config_path)
    rows = [_row(job, config, runs_root) for job in _jobs(config)]
    valid_rows = [row for row in rows if row.get("valid")]
    missing = [row["run_id"] for row in rows if not row.get("present")]
    invalid = [row for row in rows if row.get("present") and not row.get("valid")]

    by_method: dict[str, dict[str, Any]] = {}
    for method in config["methods"]:
        selected = [row for row in valid_rows if row["method"] == method]
        by_method[method] = {
            "valid_runs": len(selected),
            "growth": _avg(selected, "growth"),
            "heldout": _avg(selected, "heldout"),
            "overall": _avg(selected, "overall"),
            "balanced_transfer": _avg(selected, "balanced_transfer"),
            "catastrophic_failure_rate": _avg(selected, "heldout_catastrophic_failure_rate"),
            "change_cost": _avg(selected, "change_cost"),
            "procedure_invokes": _avg(selected, "procedure_invokes"),
            "paid_requests": _avg(selected, "paid_requests"),
            "paid_tokens": _avg(selected, "paid_tokens"),
            "handoff_memories": _avg(selected, "handoff_memories"),
            "handoff_skills": _avg(selected, "handoff_skills"),
            "self_remedial_skills": _avg(selected, "self_remedial_skills"),
        }

    valid_by_method_cell = {
        method: {
            (row["case_id"], row["initialization_profile"]): row
            for row in valid_rows if row["method"] == method
        }
        for method in config["methods"]
    }
    trace_cells = valid_by_method_cell.get(TRACE, {})
    comparisons: dict[str, list[dict[str, Any]]] = {baseline: [] for baseline in BASELINES}
    cell_rows: list[dict[str, Any]] = []

    for key, trace in sorted(trace_cells.items()):
        case_id, profile = key
        cell: dict[str, Any] = {
            "case_id": case_id,
            "family": trace["family"],
            "initialization_profile": profile,
            "trace_growth": trace.get("growth"),
            "trace_heldout": trace.get("heldout"),
            "trace_catastrophic_failure_rate": trace.get("heldout_catastrophic_failure_rate"),
            "trace_change_cost": trace.get("change_cost"),
            "trace_trial_assigns": trace.get("trial_assigns"),
            "trace_rollbacks": trace.get("rollbacks"),
            "trace_commits": trace.get("commits"),
            "trace_handoff_memories": trace.get("handoff_memories"),
            "trace_handoff_skills": trace.get("handoff_skills"),
            "trace_self_remedial_skills": trace.get("self_remedial_skills"),
            "trace_procedure_invokes": trace.get("procedure_invokes"),
            "trace_final_roles": trace.get("final_roles"),
        }
        strong_candidates = []
        for method in BASELINES:
            base = valid_by_method_cell.get(method, {}).get(key)
            if base is None:
                continue
            cell[f"{method}_growth"] = base.get("growth")
            cell[f"{method}_heldout"] = base.get("heldout")
            delta = float(trace["heldout"]) - float(base["heldout"])
            comp = {
                "case_id": case_id,
                "family": trace["family"],
                "initialization_profile": profile,
                "baseline": method,
                "baseline_heldout": base.get("heldout"),
                "trace_heldout": trace.get("heldout"),
                "heldout_delta": delta,
                "growth_delta": float(trace["growth"]) - float(base["growth"]),
                "catastrophic_failure_rate_delta": (
                    float(trace["heldout_catastrophic_failure_rate"])
                    - float(base["heldout_catastrophic_failure_rate"])
                ),
            }
            comparisons[method].append(comp)
            cell[f"delta_vs_{method}"] = delta
            if method in {"shared_workflow_memory_v15", "skill_library_transfer_v15"}:
                strong_candidates.append(base)
        if strong_candidates:
            best = max(strong_candidates, key=lambda row: float(row["heldout"]))
            cell["best_strong_baseline"] = best["method"]
            cell["best_strong_heldout"] = best["heldout"]
            cell["delta_vs_best_strong"] = float(trace["heldout"]) - float(best["heldout"])
        cell_rows.append(cell)

    by_case: dict[str, dict[str, Any]] = {}
    for case in config["cases"]:
        case_id = case["case_id"]
        selected = [row for row in cell_rows if row["case_id"] == case_id]
        by_case[case_id] = {
            "family": case.get("family"),
            "variant": case.get("variant"),
            "cells": len(selected),
            "delta_vs_static": _avg(selected, "delta_vs_static_growth_v15"),
            "delta_vs_shared": _avg(selected, "delta_vs_shared_workflow_memory_v15"),
            "delta_vs_skill": _avg(selected, "delta_vs_skill_library_transfer_v15"),
            "delta_vs_best_strong": _avg(selected, "delta_vs_best_strong"),
            "trace_better_static_cells": sum(1 for row in selected if float(row.get("delta_vs_static_growth_v15", -999)) > 0),
            "trace_better_best_strong_cells": sum(1 for row in selected if float(row.get("delta_vs_best_strong", -999)) > 0),
        }

    by_profile: dict[str, dict[str, Any]] = {}
    for profile in config["initialization_profiles"]:
        selected = [row for row in cell_rows if row["initialization_profile"] == profile]
        by_profile[profile] = {
            "cells": len(selected),
            "delta_vs_static": _avg(selected, "delta_vs_static_growth_v15"),
            "delta_vs_best_strong": _avg(selected, "delta_vs_best_strong"),
            "trace_change_cost": _avg(selected, "trace_change_cost"),
            "trace_trial_assigns": _avg(selected, "trace_trial_assigns"),
            "trace_rollbacks": _avg(selected, "trace_rollbacks"),
            "trace_commits": _avg(selected, "trace_commits"),
            "trace_handoff_memories": _avg(selected, "trace_handoff_memories"),
            "trace_handoff_skills": _avg(selected, "trace_handoff_skills"),
            "trace_self_remedial_skills": _avg(selected, "trace_self_remedial_skills"),
        }

    paired_summary = {
        baseline: {
            "paired_units": len(items),
            "heldout_delta": _avg(items, "heldout_delta"),
            "growth_delta": _avg(items, "growth_delta"),
            "trace_better_units": sum(1 for row in items if row["heldout_delta"] > 0),
            "trace_nonnegative_units": sum(1 for row in items if row["heldout_delta"] >= 0),
            "catastrophic_failure_rate_delta": _avg(items, "catastrophic_failure_rate_delta"),
        }
        for baseline, items in comparisons.items()
    }
    best_strong_values = [
        {"heldout_delta": row["delta_vs_best_strong"]}
        for row in cell_rows
        if isinstance(row.get("delta_vs_best_strong"), (int, float))
    ]
    best_strong_summary = {
        "paired_units": len(best_strong_values),
        "heldout_delta": _avg(best_strong_values, "heldout_delta"),
        "trace_better_units": sum(1 for row in best_strong_values if row["heldout_delta"] > 0),
        "trace_nonnegative_units": sum(1 for row in best_strong_values if row["heldout_delta"] >= 0),
    }

    failure_summary = {
        "execution_channel_failures": sum(int(row.get("execution_channel_failures") or 0) for row in rows),
        "model_output_failures": sum(int(row.get("model_output_failures") or 0) for row in rows),
        "persistent_stage_failures": sum(int(row.get("persistent_stage_failures") or 0) for row in rows),
        "valid_rows_with_channel_failures": sum(1 for row in valid_rows if int(row.get("execution_channel_failures") or 0) > 0),
        "valid_rows_with_model_output_failures": sum(1 for row in valid_rows if int(row.get("model_output_failures") or 0) > 0),
    }

    static_summary = paired_summary["static_growth_v15"]
    static_case_wins = sum(
        1 for item in by_case.values()
        if isinstance(item.get("delta_vs_static"), (int, float)) and float(item["delta_vs_static"]) > 0
    )
    best_case_wins = sum(
        1 for item in by_case.values()
        if isinstance(item.get("delta_vs_best_strong"), (int, float)) and float(item["delta_vs_best_strong"]) > 0
    )
    global_fit = by_profile.get("global_fit", {})
    partial = by_profile.get("partial_mismatch", {})
    mismatch = by_profile.get("global_mismatch", {})
    mismatch_org_signal = (
        float(partial.get("trace_change_cost") or 0) + float(mismatch.get("trace_change_cost") or 0)
        + float(partial.get("trace_handoff_memories") or 0) + float(mismatch.get("trace_handoff_memories") or 0)
        + float(partial.get("trace_handoff_skills") or 0) + float(mismatch.get("trace_handoff_skills") or 0)
    )
    gates = {
        "complete_144_runs": len(valid_rows) == len(rows) == 144,
        "paired_36_trace_static_units": static_summary["paired_units"] == 36,
        "trace_vs_static_heldout_delta_at_least_0_75": (
            isinstance(static_summary["heldout_delta"], (int, float))
            and static_summary["heldout_delta"] >= 0.75
        ),
        "trace_vs_best_strong_delta_at_least_0_30": (
            isinstance(best_strong_summary["heldout_delta"], (int, float))
            and best_strong_summary["heldout_delta"] >= 0.30
        ),
        "catastrophic_not_higher_than_static": (
            isinstance(static_summary["catastrophic_failure_rate_delta"], (int, float))
            and static_summary["catastrophic_failure_rate_delta"] <= 0
        ),
        "at_least_8_of_12_cases_better_static": static_case_wins >= 8,
        "at_least_6_of_12_cases_better_best_strong": best_case_wins >= 6,
        "global_fit_not_large_reorg": (
            isinstance(global_fit.get("trace_change_cost"), (int, float))
            and float(global_fit["trace_change_cost"]) <= 1.5
        ),
        "mismatch_has_org_or_knowledge_signal": mismatch_org_signal > 0,
    }
    gates["stageC_passed"] = all(gates.values())
    return {
        "config": str(config_path),
        "config_cases": config.get("cases", []),
        "models": config.get("models", {}),
        "api": config.get("api", {}),
        "scheduler_workers": config.get("scheduler_workers"),
        "runs_root": str(runs_root),
        "expected_runs": len(rows),
        "observed_metrics": sum(1 for row in rows if row.get("present")),
        "valid_runs": len(valid_rows),
        "missing_runs": missing,
        "invalid_runs": invalid,
        "rows": rows,
        "by_method": by_method,
        "cell_rows": cell_rows,
        "by_case": by_case,
        "by_profile": by_profile,
        "paired_summary": paired_summary,
        "best_strong_summary": best_strong_summary,
        "failure_summary": failure_summary,
        "gates": gates,
    }


def _api_description(api: dict[str, Any]) -> str:
    base_url = api.get("base_url", "-")
    accounts = api.get("api_accounts") or api.get("api_key_envs")
    if isinstance(accounts, list) and accounts:
        parts = []
        for index, item in enumerate(accounts, start=1):
            if isinstance(item, str):
                name = "review-api" if index == 1 else f"review-api{index}"
                env = item
                limit = None
            elif isinstance(item, dict):
                name = item.get("name") or ("review-api" if index == 1 else f"review-api{index}")
                env = item.get("api_key_env", "-")
                limit = item.get("max_active")
            else:
                continue
            suffix = f"，max_active={limit}" if limit else ""
            parts.append(f"`{name}` 使用 `{env}`{suffix}")
        account_text = "；".join(parts)
    else:
        account_text = f"`review-api` 使用 `{api.get('api_key_env', 'TRACEBENCH_LLM_TOKEN')}`"
    return f"- API：Base URL 为 `{base_url}`；账号池：{account_text}；报告不保存 key。"


def _model_description(models: dict[str, Any]) -> str:
    strong = models.get("strong", "-")
    light = models.get("light", "-")
    thinking = models.get("thinking")
    suffix = f"；thinking=`{thinking}`" if thinking is not None else ""
    return (
        f"- 模型绑定：E1/E2 为 `{strong}`，E3/E4/E5 为 `{light}`"
        f"{suffix}；本实验不允许模型升级。"
    )


def _replay_description(api: dict[str, Any], result: dict[str, Any]) -> str:
    replay = result.get("response_replay")
    if not isinstance(replay, dict):
        config_path = Path(str(result["config"]))
        if config_path.is_file():
            try:
                replay = _load_json(config_path).get("response_replay")
            except Exception:
                replay = None
    if isinstance(replay, dict) and replay.get("enabled"):
        cache_dir = replay.get("cache_dir", "cache")
        source = replay.get("source_method", "static_growth_v15")
        targets = replay.get("target_methods", [])
        return (
            f"- response replay：enabled=true；cache_dir=`{cache_dir}`；"
            f"source_method=`{source}`；target_methods=`{', '.join(map(str, targets))}`。"
        )
    return "- response replay：enabled=false；本批次所有方法均直接调用真实模型，不使用 exact response replay。"


def write_report(result: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = str(result["config"])
    runs_root = str(result["runs_root"])
    analysis_json = str(result.get("analysis_json") or DEFAULT_ANALYSIS)
    report = str(result.get("report") or report_path)
    lines = [
        "# TRACE-EVO v1.5 Stage C 主实验",
        "",
        "生成说明：本报告由 `trace_evo/analyze_stageC_v15.py` 从当前 run 目录自动汇总。",
        "",
        "## 运行状态",
        "",
        f"- 配置文件：`{result['config']}`",
        f"- 运行目录：`{result['runs_root']}`",
        f"- 预期 run 数：`{result['expected_runs']}`",
        f"- 已发现 metrics：`{result['observed_metrics']}`",
        f"- 有效 run 数：`{result['valid_runs']}`",
        f"- 缺失 run 数：`{len(result['missing_runs'])}`",
        f"- 无效 run 数：`{len(result['invalid_runs'])}`",
        "",
        "## 实验配置",
        "",
        "- 任务规模：12 个 v15 case，每个 run 包含 24 个成长任务和 12 个冻结业务任务。",
        "- 初始化方案：`global_fit`、`partial_mismatch`、`global_mismatch`。",
        "- 方法：`static_growth_v15`、`shared_workflow_memory_v15`、`skill_library_transfer_v15`、`trace_evo_v15`。",
        _model_description(result.get("models", {})),
        _api_description(result.get("api", {})),
        _replay_description(result.get("api", {}), result),
        "",
        "运行命令：",
        "",
        "```bash",
        f"PYTHONPATH=TRACEBench PYTHONPYCACHEPREFIX=/tmp/tracebench_pycache PYTHONDONTWRITEBYTECODE=1 python3 -m trace_evo.campaign_runner --config {config_path} --output-root {runs_root} --workers {result.get('scheduler_workers') or 9}",
        "```",
        "",
        "报告生成命令：",
        "",
        "```bash",
        f"PYTHONPATH=TRACEBench PYTHONPYCACHEPREFIX=/tmp/tracebench_pycache PYTHONDONTWRITEBYTECODE=1 python3 -m trace_evo.analyze_stageC_v15 --config {config_path} --runs-root {runs_root} --analysis-json {analysis_json} --report {report}",
        "```",
        "",
        "## Case 与任务族",
        "",
        "| Case | 业务族 | 变体 | 任务说明 |",
        "|---|---|---:|---|",
    ]
    for case in result["config_cases"]:
        lines.append(
            f"| `{case['case_id']}` | {case.get('family', '-')} | {case.get('variant', '-')} | {case.get('question', '-')} |"
        )

    lines.extend([
        "",
        "## 方法聚合",
        "",
        "| 方法 | 有效 run | 工作期均分 | 冻结均分 | 综合均分 | 平衡迁移分 | 灾难失败率 | OrgCost | procedure.invoke | 平均请求 | 平均 token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for method, stats in result["by_method"].items():
        lines.append(
            f"| {METHOD_LABELS.get(method, method)} | {stats['valid_runs']} | {_fmt(stats['growth'])} | "
            f"{_fmt(stats['heldout'])} | {_fmt(stats['overall'])} | {_fmt(stats['balanced_transfer'])} | "
            f"{_fmt(stats['catastrophic_failure_rate'])} | {_fmt(stats['change_cost'])} | "
            f"{_fmt(stats['procedure_invokes'])} | {_fmt(stats['paid_requests'])} | {_fmt(stats['paid_tokens'], 0)} |"
        )

    lines.extend(["", "## TRACE-EVO 配对差值", ""])
    for baseline, summary in result["paired_summary"].items():
        lines.extend([
            f"### vs {METHOD_LABELS.get(baseline, baseline)}",
            "",
            f"- 配对单元：`{summary['paired_units']} / 36`",
            f"- 平均工作期提升：`{_fmt(summary['growth_delta'])}`",
            f"- 平均冻结期提升：`{_fmt(summary['heldout_delta'])}`",
            f"- 冻结高于基线：`{summary['trace_better_units']} / {summary['paired_units']}`",
            f"- 冻结不低于基线：`{summary['trace_nonnegative_units']} / {summary['paired_units']}`",
            f"- 灾难失败率差值：`{_fmt(summary['catastrophic_failure_rate_delta'])}`",
            "",
        ])
    best = result["best_strong_summary"]
    lines.extend([
        "### vs 两个强知识基线中的最佳者",
        "",
        f"- 配对单元：`{best['paired_units']} / 36`",
        f"- 平均冻结期提升：`{_fmt(best['heldout_delta'])}`",
        f"- 冻结高于最佳强基线：`{best['trace_better_units']} / {best['paired_units']}`",
        f"- 冻结不低于最佳强基线：`{best['trace_nonnegative_units']} / {best['paired_units']}`",
        "",
        "## Case 级结果",
        "",
        "| Case | 业务族 | 变体 | 单元 | Δ vs Static | Δ vs Shared | Δ vs Skill | Δ vs 最佳强基线 | Static胜出单元 | 最佳强基线胜出单元 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for case_id, stats in result["by_case"].items():
        lines.append(
            f"| `{case_id}` | {stats['family']} | {stats.get('variant', '-')} | {stats['cells']} | "
            f"{_fmt(stats['delta_vs_static'])} | {_fmt(stats['delta_vs_shared'])} | "
            f"{_fmt(stats['delta_vs_skill'])} | {_fmt(stats['delta_vs_best_strong'])} | "
            f"{stats['trace_better_static_cells']} | {stats['trace_better_best_strong_cells']} |"
        )

    lines.extend([
        "",
        "## 单元明细",
        "",
        "| Case | 初始化 | Static 冻结 | Shared 冻结 | Skill 冻结 | TRACE 冻结 | ΔStatic | ΔBestStrong | OrgCost | 试岗 | 回滚 | 保留 | handoff memory | handoff skill | 自救 skill | procedure.invoke |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in result["cell_rows"]:
        profile = PROFILE_LABELS.get(str(row["initialization_profile"]), str(row["initialization_profile"]))
        lines.append(
            f"| `{row['case_id']}` | {profile} | {_fmt(row.get('static_growth_v15_heldout'))} | "
            f"{_fmt(row.get('shared_workflow_memory_v15_heldout'))} | "
            f"{_fmt(row.get('skill_library_transfer_v15_heldout'))} | {_fmt(row.get('trace_heldout'))} | "
            f"{_fmt(row.get('delta_vs_static_growth_v15'))} | {_fmt(row.get('delta_vs_best_strong'))} | "
            f"{_fmt(row.get('trace_change_cost'), 0)} | {row.get('trace_trial_assigns')} | "
            f"{row.get('trace_rollbacks')} | {row.get('trace_commits')} | "
            f"{row.get('trace_handoff_memories')} | {row.get('trace_handoff_skills')} | "
            f"{row.get('trace_self_remedial_skills')} | {row.get('trace_procedure_invokes')} |"
        )

    lines.extend([
        "",
        "## 组织行为与知识演化",
        "",
        "| 初始化 | 单元 | ΔStatic | ΔBestStrong | TRACE OrgCost | 试岗 | 回滚 | 保留 | handoff memory | handoff skill | 自救 skill |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for profile, stats in result["by_profile"].items():
        lines.append(
            f"| {PROFILE_LABELS.get(profile, profile)} | {stats['cells']} | {_fmt(stats['delta_vs_static'])} | "
            f"{_fmt(stats['delta_vs_best_strong'])} | {_fmt(stats['trace_change_cost'])} | "
            f"{_fmt(stats['trace_trial_assigns'])} | {_fmt(stats['trace_rollbacks'])} | "
            f"{_fmt(stats['trace_commits'])} | {_fmt(stats['trace_handoff_memories'])} | "
            f"{_fmt(stats['trace_handoff_skills'])} | {_fmt(stats['trace_self_remedial_skills'])} |"
        )

    failures = result["failure_summary"]
    lines.extend([
        "",
        "## 异常与失败样本",
        "",
        f"- 缺失 run：`{len(result['missing_runs'])}`。",
        f"- 无效 run：`{len(result['invalid_runs'])}`。",
        f"- execution channel failure 总数：`{failures['execution_channel_failures']}`。",
        f"- model output failure 总数：`{failures['model_output_failures']}`。",
        f"- persistent stage failure 总数：`{failures['persistent_stage_failures']}`。",
        "",
    ])
    if not result["missing_runs"] and not result["invalid_runs"]:
        lines.append("当前没有需要排除的网络失败、执行链路失败或结构化输出失败样本。")
    else:
        lines.append("存在缺失或无效 run；这些样本不能混入有效均值，必须修复或在结论中标记。")
    if result["invalid_runs"]:
        lines.extend(["", "### 无效 run 明细", ""])
        for row in result["invalid_runs"][:80]:
            lines.append(f"- `{row['run_id']}`：{row.get('invalid_reason')}")
    if result["missing_runs"]:
        lines.extend(["", "### 缺失 run 明细", ""])
        for run_id in result["missing_runs"][:80]:
            lines.append(f"- `{run_id}`")

    lines.extend([
        "",
        "## Stage C 通过门槛",
        "",
        "| 门槛 | 是否满足 |",
        "|---|---:|",
    ])
    for key, value in result["gates"].items():
        lines.append(f"| `{key}` | {'是' if value else '否'} |")

    lines.extend(["", "## 结论与下一步", ""])
    if result["gates"].get("stageC_passed"):
        lines.extend([
            "Stage C 通过。当前证据支持 TRACE-EVO v1.5 在 12 case、三初始化、两个强知识基线共同存在的主实验设置中仍然具备组织演化优势。",
            "",
            "下一步应进入机制消融：去岗位调整、去 Skill 迁移、去 Memory 治理、去灾难修复、去组织成本门控，以及只允许 Leader 调整的对照。",
        ])
    else:
        lines.extend([
            "Stage C 尚未通过或尚未完整。不要直接进入论文主结果整理；应根据上方缺失/无效 run、case 级失败和组织行为表定位原因。",
        ])
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--analysis-json", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    result = analyze(args.config, args.runs_root)
    result["analysis_json"] = str(args.analysis_json)
    result["report"] = str(args.report)
    args.analysis_json.parent.mkdir(parents=True, exist_ok=True)
    args.analysis_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_report(result, args.report)
    print(json.dumps({
        "analysis_json": str(args.analysis_json),
        "report": str(args.report),
        "observed_metrics": result["observed_metrics"],
        "valid_runs": result["valid_runs"],
        "trace_static_paired_units": result["paired_summary"]["static_growth_v15"]["paired_units"],
        "stageC_passed": result["gates"]["stageC_passed"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
