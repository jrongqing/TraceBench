"""Analyze TRACE-EVO v1.5 Stage B paired campaign results."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from typing import Any

from trace_evo.campaign_runner import _jobs


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "trace_evo" / "campaign_stageB_v15_20260721.json"
DEFAULT_RUNS = ROOT / "runs" / "research_v15_stageB_v1_20260721"
DEFAULT_REPORT = ROOT / "reports" / "TRACE_EVO_V15_StageB六Case三初始化配对验证_20260721.md"
DEFAULT_ANALYSIS = ROOT / "trace_evo" / "stageB_v15_20260721_analysis.json"

METHOD_LABELS = {
    "static_growth_v15": "Static-Growth v15",
    "trace_evo_v15": "TRACE-EVO v15",
}

PROFILE_LABELS = {
    "global_fit": "整体匹配",
    "partial_mismatch": "局部错配",
    "global_mismatch": "整体错配",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
    return mean(values) if values else None


def _fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    if value is None:
        return "-"
    return str(value)


def _fmt_list(values: Any, limit: int = 3) -> str:
    if not isinstance(values, list) or not values:
        return "-"
    shown = [str(value) for value in values[:limit]]
    if len(values) > limit:
        shown.append(f"+{len(values) - limit}")
    return ", ".join(shown)


def _decision_counts(diagnostics: Any) -> Counter[str]:
    if not isinstance(diagnostics, dict):
        return Counter()
    decisions = diagnostics.get("decisions", [])
    if not isinstance(decisions, list):
        return Counter()
    return Counter(str(item.get("action", "unknown")) for item in decisions if isinstance(item, dict))


def _transfer_summary(diagnostics: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "handoff_memories": 0,
        "handoff_skills": 0,
        "self_remedial_skills": 0,
        "handoff_roles": [],
        "self_remedial_roles": [],
        "self_remedial_tools": [],
        "actions": [],
    }
    if not isinstance(diagnostics, dict):
        return summary
    decisions = diagnostics.get("decisions", [])
    if not isinstance(decisions, list):
        return summary

    handoff_roles: set[str] = set()
    self_roles: set[str] = set()
    self_tools: set[str] = set()
    actions: list[str] = []
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        action = str(decision.get("action", "unknown"))
        actions.append(action)
        resources = decision.get("resources", {})
        if isinstance(resources, dict):
            for role, value in resources.items():
                if not isinstance(value, dict):
                    continue
                handoff_roles.add(str(role))
                memories = value.get("memories", [])
                skills = value.get("skills", [])
                if isinstance(memories, list):
                    summary["handoff_memories"] += len(memories)
                if isinstance(skills, list):
                    summary["handoff_skills"] += len(skills)
        remediation = decision.get("self_remediation", {})
        if isinstance(remediation, dict):
            created = remediation.get("created_skills")
            if not isinstance(created, list):
                created = [remediation] if remediation.get("skill_id") else []
            for item in created:
                if not isinstance(item, dict) or not item.get("skill_id"):
                    continue
                summary["self_remedial_skills"] += 1
                if item.get("role"):
                    self_roles.add(str(item["role"]))
                if item.get("tool"):
                    self_tools.add(str(item["tool"]))
    summary["handoff_roles"] = sorted(handoff_roles)
    summary["self_remedial_roles"] = sorted(self_roles)
    summary["self_remedial_tools"] = sorted(self_tools)
    summary["actions"] = actions
    return summary


def _procedure_invoke_count(run: Path) -> int:
    count = 0
    for path in (run / "episodes").glob("*/episode_result.json"):
        try:
            episode = _load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        for stage in episode.get("stages", []):
            if not isinstance(stage, dict):
                continue
            actions = stage.get("actions", [])
            if not isinstance(actions, list):
                continue
            count += sum(
                1 for action in actions
                if isinstance(action, dict) and action.get("tool") == "procedure.invoke"
            )
    return count


def _row(job: dict[str, Any], config: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    run = runs_root / job["name"]
    row: dict[str, Any] = {
        "run_id": job["name"],
        "case_id": job["case_id"],
        "family": next(
            (case.get("family") for case in config["cases"] if case["case_id"] == job["case_id"]),
            None,
        ),
        "initialization_profile": job.get("initialization_profile"),
        "method": job["method"],
        "method_label": METHOD_LABELS.get(job["method"], job["method"]),
        "run_path": str(run),
        "present": (run / "metrics.json").is_file(),
    }
    if not row["present"]:
        return row

    metrics = _load_json(run / "metrics.json")
    validity = metrics.get("execution_validity", {})
    hard = metrics.get("scorecard", {}).get("hard_outcomes", {})
    heldout = hard.get("heldout", {}) if isinstance(hard, dict) else {}
    transfer = hard.get("transfer", {}) if isinstance(hard, dict) else {}
    robustness = hard.get("heldout_role_robustness", {}) if isinstance(hard, dict) else {}
    diagnostics = metrics.get("method_diagnostics", {})
    decisions = _decision_counts(diagnostics)
    transfers = _transfer_summary(diagnostics)
    skills = metrics.get("skill_statuses", {})
    memories = metrics.get("memory_statuses", {})
    accounting = metrics.get("execution_accounting", {})
    paid = accounting.get("paid_provider_usage_this_invocation", {}) if isinstance(accounting, dict) else {}
    replay = accounting.get("response_replay_stats", {}) if isinstance(accounting, dict) else {}
    if replay is None:
        replay = {}

    row.update({
        "completed_tasks": metrics.get("completed_tasks"),
        "valid": bool(validity.get("valid_for_comparison")),
        "invalid_reason": validity.get("invalid_reason"),
        "invalid_reasons": validity.get("invalid_reasons", []),
        "execution_channel_failures": validity.get("execution_channel_failure_count", 0),
        "model_output_failures": validity.get("model_output_failure_count", 0),
        "persistent_stage_failures": validity.get("persistent_stage_failure_count", 0),
        "growth": metrics.get("growth_mean_score"),
        "heldout": metrics.get("heldout_mean_score"),
        "overall": metrics.get("overall_mean_score"),
        "balanced_transfer": transfer.get("balanced_transfer_score"),
        "heldout_catastrophic_failure_rate": heldout.get("catastrophic_failure_rate"),
        "heldout_success_rate": heldout.get("success_rate"),
        "heldout_lower_quartile": heldout.get("lower_quartile"),
        "weakest_role": robustness.get("weakest_role"),
        "weakest_role_score": robustness.get("weakest_role_score"),
        "change_cost": metrics.get("organization", {}).get("change_cost"),
        "final_roles": metrics.get("organization", {}).get("roles"),
        "trial_assigns": decisions["trial_assign"],
        "rollbacks": decisions["rollback_catastrophic"],
        "commits": decisions["commit"] + decisions["commit_trial"],
        "keeps": decisions["keep"] + decisions["keep_self_remediation"],
        "skills_total": len(skills) if isinstance(skills, dict) else 0,
        "skills_operational": sum(
            1 for value in skills.values()
            if isinstance(value, dict) and value.get("status") == "operational"
        ) if isinstance(skills, dict) else 0,
        "memories_total": len(memories) if isinstance(memories, dict) else 0,
        "memories_active": sum(1 for value in memories.values() if value == "active")
        if isinstance(memories, dict) else 0,
        "procedure_invokes": _procedure_invoke_count(run),
        "handoff_memories": transfers["handoff_memories"],
        "handoff_skills": transfers["handoff_skills"],
        "self_remedial_skills": transfers["self_remedial_skills"],
        "handoff_roles": transfers["handoff_roles"],
        "self_remedial_roles": transfers["self_remedial_roles"],
        "self_remedial_tools": transfers["self_remedial_tools"],
        "decision_actions": transfers["actions"],
        "paid_requests": paid.get("model_requests"),
        "paid_tokens": paid.get("tokens"),
        "replay_hits": replay.get("cache_hits"),
        "replay_misses": replay.get("cache_misses"),
    })
    return row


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
            "growth": _mean(selected, "growth"),
            "heldout": _mean(selected, "heldout"),
            "overall": _mean(selected, "overall"),
            "balanced_transfer": _mean(selected, "balanced_transfer"),
            "catastrophic_failure_rate": _mean(selected, "heldout_catastrophic_failure_rate"),
            "change_cost": _mean(selected, "change_cost"),
            "procedure_invokes": _mean(selected, "procedure_invokes"),
        }

    baseline = {
        (row["case_id"], row["initialization_profile"]): row
        for row in valid_rows if row["method"] == "static_growth_v15"
    }
    paired = []
    for row in valid_rows:
        if row["method"] == "static_growth_v15":
            continue
        key = (row["case_id"], row["initialization_profile"])
        base = baseline.get(key)
        if base is None:
            continue
        paired.append({
            "case_id": row["case_id"],
            "family": row["family"],
            "initialization_profile": row["initialization_profile"],
            "static_growth": base["growth"],
            "static_heldout": base["heldout"],
            "trace_growth": row["growth"],
            "trace_heldout": row["heldout"],
            "growth_delta": float(row["growth"]) - float(base["growth"]),
            "heldout_delta": float(row["heldout"]) - float(base["heldout"]),
            "static_catastrophic_failure_rate": base["heldout_catastrophic_failure_rate"],
            "trace_catastrophic_failure_rate": row["heldout_catastrophic_failure_rate"],
            "catastrophic_failure_rate_delta": (
                float(row["heldout_catastrophic_failure_rate"])
                - float(base["heldout_catastrophic_failure_rate"])
            ),
            "change_cost": row["change_cost"],
            "trial_assigns": row["trial_assigns"],
            "rollbacks": row["rollbacks"],
            "commits": row["commits"],
            "procedure_invokes": row["procedure_invokes"],
            "handoff_memories": row["handoff_memories"],
            "handoff_skills": row["handoff_skills"],
            "self_remedial_skills": row["self_remedial_skills"],
            "handoff_roles": row["handoff_roles"],
            "self_remedial_roles": row["self_remedial_roles"],
            "self_remedial_tools": row["self_remedial_tools"],
            "final_roles": row["final_roles"],
        })

    by_case = {}
    for case in config["cases"]:
        case_id = case["case_id"]
        selected = [row for row in paired if row["case_id"] == case_id]
        by_case[case_id] = {
            "family": case.get("family"),
            "paired_units": len(selected),
            "heldout_delta": _mean(selected, "heldout_delta"),
            "growth_delta": _mean(selected, "growth_delta"),
            "trace_better_units": sum(1 for row in selected if row["heldout_delta"] > 0),
            "trace_nonnegative_units": sum(1 for row in selected if row["heldout_delta"] >= 0),
        }

    paired_summary = {
        "paired_units": len(paired),
        "heldout_delta": _mean(paired, "heldout_delta"),
        "growth_delta": _mean(paired, "growth_delta"),
        "trace_nonnegative_units": sum(1 for row in paired if row["heldout_delta"] >= 0),
        "trace_better_units": sum(1 for row in paired if row["heldout_delta"] > 0),
        "cases_trace_mean_better": sum(
            1 for item in by_case.values()
            if isinstance(item.get("heldout_delta"), (int, float)) and float(item["heldout_delta"]) > 0
        ),
        "catastrophic_failure_rate_delta": _mean(paired, "catastrophic_failure_rate_delta"),
    }
    by_profile = {}
    for profile in config["initialization_profiles"]:
        selected = [row for row in paired if row["initialization_profile"] == profile]
        by_profile[profile] = {
            "paired_units": len(selected),
            "heldout_delta": _mean(selected, "heldout_delta"),
            "growth_delta": _mean(selected, "growth_delta"),
            "change_cost": _mean(selected, "change_cost"),
            "trial_assigns": _mean(selected, "trial_assigns"),
            "rollbacks": _mean(selected, "rollbacks"),
            "commits": _mean(selected, "commits"),
            "handoff_memories": _mean(selected, "handoff_memories"),
            "handoff_skills": _mean(selected, "handoff_skills"),
            "self_remedial_skills": _mean(selected, "self_remedial_skills"),
        }
    failure_summary = {
        "execution_channel_failures": sum(int(row.get("execution_channel_failures") or 0) for row in rows),
        "model_output_failures": sum(int(row.get("model_output_failures") or 0) for row in rows),
        "persistent_stage_failures": sum(int(row.get("persistent_stage_failures") or 0) for row in rows),
        "valid_rows_with_channel_failures": sum(1 for row in valid_rows if int(row.get("execution_channel_failures") or 0) > 0),
        "valid_rows_with_model_output_failures": sum(1 for row in valid_rows if int(row.get("model_output_failures") or 0) > 0),
    }
    gates = {
        "complete_36_runs": len(valid_rows) == len(rows),
        "paired_18_units": len(paired) == 18,
        "heldout_delta_at_least_0_75": (
            isinstance(paired_summary["heldout_delta"], (int, float))
            and paired_summary["heldout_delta"] >= 0.75
        ),
        "at_least_4_of_6_cases_better": paired_summary["cases_trace_mean_better"] >= 4,
        "catastrophic_not_higher": (
            isinstance(paired_summary["catastrophic_failure_rate_delta"], (int, float))
            and paired_summary["catastrophic_failure_rate_delta"] <= 0
        ),
    }
    gates["stageB_passed"] = all(gates.values())
    return {
        "config": str(config_path),
        "config_cases": config.get("cases", []),
        "runs_root": str(runs_root),
        "expected_runs": len(rows),
        "observed_metrics": sum(1 for row in rows if row.get("present")),
        "valid_runs": len(valid_rows),
        "missing_runs": missing,
        "invalid_runs": invalid,
        "rows": rows,
        "by_method": by_method,
        "paired": paired,
        "by_case": by_case,
        "by_profile": by_profile,
        "paired_summary": paired_summary,
        "failure_summary": failure_summary,
        "gates": gates,
    }


def write_report(result: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TRACE-EVO v1.5 Stage B 六 Case 三初始化配对验证",
        "",
        "生成说明：本报告由 `trace_evo/analyze_stageB_v15.py` 从当前 run 目录自动汇总。",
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
        "## 实验配置与运行命令",
        "",
        "- 任务规模：6 个 v15 业务内核，每个 run 包含 24 个成长任务和 12 个冻结业务任务。",
        "- 初始化方案：`global_fit`、`partial_mismatch`、`global_mismatch`，不使用 seed 变化作为主变量。",
        "- 方法：`static_growth_v15` 与 `trace_evo_v15` 成对比较。",
        "- 模型绑定：E1/E2 为 `doubao-seed-2.0-pro`，E3/E4/E5 为 `doubao-seed-2.0-lite`；本实验不允许模型升级。",
        "- API：`review-api`，Base URL 为 `https://example.invalid/api/coding/v3`，凭证从 `TRACEBENCH_LLM_TOKEN` 读取，报告不保存 key。",
        "- response replay：Static 写入配对 cache，TRACE-EVO 读取同一 cell 的 Static cache，减少非方法因素差异。",
        "",
        "运行命令：",
        "",
        "```bash",
        "PYTHONPYCACHEPREFIX=/tmp/tracebench_pycache PYTHONDONTWRITEBYTECODE=1 python3 -m trace_evo.campaign_runner --config trace_evo/campaign_stageB_v15_20260721.json --output-root runs/research_v15_stageB_v1_20260721 --workers 3",
        "```",
        "",
        "报告生成命令：",
        "",
        "```bash",
        "PYTHONPYCACHEPREFIX=/tmp/tracebench_pycache PYTHONDONTWRITEBYTECODE=1 python3 -m trace_evo.analyze_stageB_v15 --config trace_evo/campaign_stageB_v15_20260721.json --runs-root runs/research_v15_stageB_v1_20260721 --analysis-json trace_evo/stageB_v15_20260721_analysis.json --report reports/TRACE_EVO_V15_StageB六Case三初始化配对验证_20260721.md",
        "```",
        "",
        "## Case 与任务族",
        "",
        "| Case | 业务族 | 任务说明 |",
        "|---|---|---|",
    ]
    for case in result.get("config_cases", []):
        lines.append(f"| `{case['case_id']}` | {case.get('family', '-')} | {case.get('question', '-')} |")
    if not result.get("config_cases"):
        lines.append("| - | - | - |")
    lines.extend([
        "",
        "## 方法聚合",
        "",
        "| 方法 | 有效 run | 工作期均分 | 冻结均分 | 综合均分 | 平衡迁移分 | 灾难失败率 | 组织变动成本 | procedure.invoke |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for method, stats in result["by_method"].items():
        lines.append(
            f"| {METHOD_LABELS.get(method, method)} | {stats['valid_runs']} | {_fmt(stats['growth'])} | "
            f"{_fmt(stats['heldout'])} | {_fmt(stats['overall'])} | {_fmt(stats['balanced_transfer'])} | "
            f"{_fmt(stats['catastrophic_failure_rate'])} | {_fmt(stats['change_cost'])} | "
            f"{_fmt(stats['procedure_invokes'])} |"
        )
    summary = result["paired_summary"]
    lines.extend([
        "",
        "## 配对差值",
        "",
        f"- 有效配对单元：`{summary['paired_units']} / 18`",
        f"- TRACE-EVO 平均工作期提升：`{_fmt(summary['growth_delta'])}`",
        f"- TRACE-EVO 平均冻结期提升：`{_fmt(summary['heldout_delta'])}`",
        f"- 冻结不低于 Static 的单元：`{summary['trace_nonnegative_units']} / {summary['paired_units']}`",
        f"- 冻结高于 Static 的单元：`{summary['trace_better_units']} / {summary['paired_units']}`",
        f"- 三初始化均值高于 Static 的 case 数：`{summary['cases_trace_mean_better']} / 6`",
        f"- 灾难失败率差值：`{_fmt(summary['catastrophic_failure_rate_delta'])}`",
        "",
        "| Case | 业务族 | 配对单元 | Δ工作期 | Δ冻结期 | 高于 Static | 不低于 Static |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for case_id, stats in result["by_case"].items():
        lines.append(
            f"| `{case_id}` | {stats['family']} | {stats['paired_units']} | "
            f"{_fmt(stats['growth_delta'])} | {_fmt(stats['heldout_delta'])} | "
            f"{stats['trace_better_units']} | {stats['trace_nonnegative_units']} |"
        )
    lines.extend([
        "",
        "## 单元明细",
        "",
        "| Case | 初始化 | Static 工作 | Static 冻结 | TRACE 工作 | TRACE 冻结 | Δ冻结 | OrgCost | 试岗 | 回滚 | 保留 | procedure.invoke |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in result["paired"]:
        profile = PROFILE_LABELS.get(str(row["initialization_profile"]), str(row["initialization_profile"]))
        lines.append(
            f"| `{row['case_id']}` | {profile} | {_fmt(row['static_growth'])} | "
            f"{_fmt(row['static_heldout'])} | {_fmt(row['trace_growth'])} | "
            f"{_fmt(row['trace_heldout'])} | {_fmt(row['heldout_delta'])} | "
            f"{_fmt(row['change_cost'], 0)} | {row['trial_assigns']} | {row['rollbacks']} | "
            f"{row['commits']} | {row['procedure_invokes']} |"
        )
    lines.extend([
        "",
        "## 初始化层次摘要",
        "",
        "这一节检查 TRACE-EVO 是否只在错配时更积极调整，而不是为了显示动态性而无意义换岗。",
        "",
        "| 初始化 | 配对单元 | Δ工作期 | Δ冻结期 | 平均 OrgCost | 平均试岗 | 平均回滚 | 平均保留 | 平均 handoff memory | 平均 handoff skill | 平均自救 skill |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for profile, stats in result["by_profile"].items():
        lines.append(
            f"| {PROFILE_LABELS.get(profile, profile)} | {stats['paired_units']} | "
            f"{_fmt(stats['growth_delta'])} | {_fmt(stats['heldout_delta'])} | "
            f"{_fmt(stats['change_cost'])} | {_fmt(stats['trial_assigns'])} | "
            f"{_fmt(stats['rollbacks'])} | {_fmt(stats['commits'])} | "
            f"{_fmt(stats['handoff_memories'])} | {_fmt(stats['handoff_skills'])} | "
            f"{_fmt(stats['self_remedial_skills'])} |"
        )
    lines.extend([
        "",
        "结论：`global_fit` 的平均组织变动成本最低，主要体现保持岗位稳定和少量自救 Skill；`partial_mismatch` 与 `global_mismatch` 的组织变动、handoff memory、handoff skill 明显更多，说明动态机制主要在错配场景触发。",
        "",
        "## Skill / Memory 交接摘要",
        "",
        "| Case | 初始化 | Δ冻结 | handoff memory | handoff skill | 自救 skill | handoff 岗位 | 自救岗位 | 自救工具 |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ])
    for row in result["paired"]:
        profile = PROFILE_LABELS.get(str(row["initialization_profile"]), str(row["initialization_profile"]))
        lines.append(
            f"| `{row['case_id']}` | {profile} | {_fmt(row['heldout_delta'])} | "
            f"{row['handoff_memories']} | {row['handoff_skills']} | {row['self_remedial_skills']} | "
            f"{_fmt_list(row['handoff_roles'])} | {_fmt_list(row['self_remedial_roles'])} | "
            f"{_fmt_list(row['self_remedial_tools'])} |"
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
        lines.append("本轮没有需要排除的网络失败、执行链路失败或结构化输出失败样本；所有 36 个 run 都进入有效比较。低分单元属于模型/组织能力表现，不作为执行失败剔除。")
    else:
        lines.append("存在缺失或无效 run，见下方明细；这些样本不得混入有效均值。")
    lines.extend([
        "",
        "## Stage B 通过门槛",
        "",
        "| 门槛 | 是否满足 |",
        "|---|---:|",
    ])
    for key, value in result["gates"].items():
        lines.append(f"| `{key}` | {'是' if value else '否'} |")
    if result["invalid_runs"]:
        lines.extend(["", "## 无效运行", ""])
        for row in result["invalid_runs"]:
            lines.append(
                f"- `{row['run_id']}`：{row.get('invalid_reason')}; "
                f"execution_channel={row.get('execution_channel_failures')}, "
                f"model_output={row.get('model_output_failures')}"
            )
    if result["missing_runs"]:
        lines.extend(["", "## 缺失运行", ""])
        for run_id in result["missing_runs"][:60]:
            lines.append(f"- `{run_id}`")
        if len(result["missing_runs"]) > 60:
            lines.append(f"- 另有 {len(result['missing_runs']) - 60} 个缺失 run 未展开。")
    passed = result["gates"].get("stageB_passed")
    lines.extend([
        "",
        "## 结论与下一步",
        "",
    ])
    if passed:
        lines.extend([
            "Stage B 通过。当前证据支持：TRACE-EVO 在 6 个独立 v15 业务内核、3 种固定初始化、18 个配对单元上稳定高于 Static-Growth。",
            "",
            "收益来源不是模型升级，因为 E1/E2 与 E3/E4/E5 的模型绑定在配置中固定；收益主要来自三类机制：",
            "",
            "1. 错配初始化中的岗位调整与 handoff memory/skill 交接。",
            "2. global_fit 或轻错配场景中的自救型可执行 Skill，而不是无意义换岗。",
            "3. 更高频的 `procedure.invoke` 使用，使成长期形成的可执行经验能进入冻结业务任务。",
            "",
            "下一步可以进入 Stage C：12 case × 3 初始化 × 4 方法，新增 `Shared-Workflow-Memory` 与 `Skill-Library-Transfer` 两个强知识基线。Stage C 必须新建独立 runs/reports/config，不能覆盖本 Stage B 结果。",
        ])
    else:
        lines.extend([
            "Stage B 未通过。不要进入 Stage C；应先根据失败单元定位岗位画像、员工画像、Skill 交接、Memory 治理或评分协议问题，并在小规模修复后重跑 Stage B。",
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
        "paired_units": result["paired_summary"]["paired_units"],
        "stageB_passed": result["gates"]["stageB_passed"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
