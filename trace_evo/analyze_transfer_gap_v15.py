"""Analyze growth-to-heldout transfer gaps for TRACE-EVO v1.5 campaigns."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS = ROOT / "runs" / "terra_seedlite_12case_144run_20260726" / "analysis.json"
DEFAULT_OUT_DIR = ROOT / "paper" / "aaai2027" / "formal_paper" / "data"
DEFAULT_OUTPUT_JSON = DEFAULT_OUT_DIR / "transfer_gap_terra_seedlite_20260726.json"
DEFAULT_OUTPUT_MD = DEFAULT_OUT_DIR / "transfer_gap_terra_seedlite_20260726.md"
DEFAULT_OUTPUT_CSV = DEFAULT_OUT_DIR / "transfer_gap_cells_terra_seedlite_20260726.csv"

STATIC = "static_growth_v15"
SHARED = "shared_workflow_memory_v15"
SKILL = "skill_library_transfer_v15"
TRACE = "trace_evo_v15"
METHODS = (STATIC, SHARED, SKILL, TRACE)

METHOD_LABELS = {
    STATIC: "Static-Growth v15",
    SHARED: "Shared-Workflow-Memory v15",
    SKILL: "Skill-Library-Transfer v15",
    TRACE: "TRACE-EVO v15",
}

INIT_LABELS = {
    "global_fit": "整体匹配",
    "partial_mismatch": "局部错配",
    "global_mismatch": "整体错配",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [_num(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
    return _mean(values)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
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


def _signed_pp(value: Any) -> str:
    if value is None:
        return "-"
    return f"{100.0 * float(value):+.1f} pp"


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or abs(den) < 1e-12:
        return None
    return num / den


def _bootstrap_ci(values: list[float], *, seed: int = 7, rounds: int = 10000) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    n = len(values)
    estimates: list[float] = []
    for _ in range(rounds):
        estimates.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    estimates.sort()
    low = estimates[int(0.025 * (rounds - 1))]
    high = estimates[int(0.975 * (rounds - 1))]
    return {"mean": mean(values), "ci_low": low, "ci_high": high}


def _mode(values: list[str]) -> str:
    clean = [value for value in values if value]
    if not clean:
        return "-"
    return Counter(clean).most_common(1)[0][0]


def _canonical_row(row: dict[str, Any]) -> dict[str, Any]:
    init = row.get("init_profile") or row.get("initialization_profile")
    method = str(row.get("method"))
    return {
        "run_id": row.get("run_id"),
        "case_id": row.get("case_id"),
        "family": row.get("family"),
        "variant": row.get("variant"),
        "init_profile": init,
        "init_label": row.get("init_label") or INIT_LABELS.get(str(init), str(init)),
        "method": method,
        "method_label": row.get("method_label") or METHOD_LABELS.get(method, method),
        "valid": bool(row.get("valid", True)),
        "growth": _num(row.get("growth")),
        "heldout": _num(row.get("heldout")),
        "overall": _num(row.get("overall")),
        "balanced_transfer": _num(row.get("balanced_transfer")),
        "catfail": _num(row.get("heldout_catastrophic_failure_rate")),
        "change_cost": _num(row.get("change_cost")),
        "trials": _num(row.get("trials", row.get("trial_assigns"))),
        "commits": _num(row.get("commits")),
        "rollbacks": _num(row.get("rollbacks")),
        "handoff_memory": _num(row.get("handoff_memory", row.get("handoff_memories"))),
        "handoff_skill": _num(row.get("handoff_skill", row.get("handoff_skills"))),
        "self_remedial_skill": _num(row.get("self_remedial_skill", row.get("self_remedial_skills"))),
        "weakest_role": str(row.get("weakest_role") or ""),
        "weakest_role_score": _num(row.get("weakest_role_score")),
        "paid_requests": _num(row.get("paid_requests")),
        "paid_tokens": _num(row.get("paid_tokens")),
        "initial_roles": row.get("initial_roles"),
        "final_roles": row.get("final_roles"),
    }


def _validate_input(data: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [row for row in rows if row["valid"]]
    methods = sorted({row["method"] for row in valid_rows})
    checks = data.get("checks") if isinstance(data.get("checks"), dict) else {}
    missing_methods = [method for method in METHODS if method not in methods]
    key_method = {
        (row["case_id"], row["init_profile"], row["method"])
        for row in valid_rows
    }
    cells = sorted({(row["case_id"], row["init_profile"]) for row in valid_rows})
    incomplete_cells: list[str] = []
    for case_id, init in cells:
        missing = [method for method in METHODS if (case_id, init, method) not in key_method]
        if missing:
            incomplete_cells.append(f"{case_id}/{init}: {','.join(missing)}")
    return {
        "checks_from_source": checks,
        "valid_rows": len(valid_rows),
        "methods": methods,
        "missing_methods": missing_methods,
        "paired_cells": len(cells),
        "incomplete_cells": incomplete_cells,
        "source_complete": (
            not missing_methods
            and not incomplete_cells
            and (
                not checks
                or (
                    int(checks.get("observed_runs", len(valid_rows))) == int(checks.get("expected_runs", len(valid_rows)))
                    and not checks.get("missing_runs")
                    and not checks.get("invalid_runs")
                )
            )
        ),
    }


def _method_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method and row["valid"]]
        growth = _avg(selected, "growth")
        heldout = _avg(selected, "heldout")
        gap = None if growth is None or heldout is None else growth - heldout
        out[method] = {
            "label": METHOD_LABELS[method],
            "n": len(selected),
            "growth": growth,
            "heldout": heldout,
            "transfer_gap": gap,
            "retention": _ratio(heldout, growth),
            "balanced_transfer": _avg(selected, "balanced_transfer"),
            "catfail": _avg(selected, "catfail"),
            "org_cost": _avg(selected, "change_cost"),
            "paid_requests": _avg(selected, "paid_requests"),
            "paid_tokens": _avg(selected, "paid_tokens"),
        }
    return out


def _label_trace_cell(cell: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    if cell["transfer_gap"] <= 0.5 and cell["heldout_delta_vs_static"] >= 0:
        labels.append("Robust Transfer")
    if (
        cell["transfer_gap"] >= 1.5
        and cell["growth_delta_vs_static"] > 1.0
        and cell["heldout_delta_vs_static"] <= 0.5
    ):
        labels.append("Process-Only Gain")
    if cell["heldout_delta_vs_skill"] <= -1.0:
        labels.append("Skill-Dominant Transfer")
    if (
        cell["init_profile"] != "global_fit"
        and cell["commits"] > 0
        and cell["heldout_delta_vs_static"] >= 1.0
    ):
        labels.append("Successful Reorganization")
    if cell["catfail_delta_vs_static"] <= -0.25 and cell["heldout_delta_vs_static"] >= 0:
        labels.append("Risk-Control Win")
    if cell["weakest_role_score"] <= 2.0:
        labels.append("Residual Bottleneck")
    return labels or ["Mixed / Neutral"]


def _primary_label(labels: list[str]) -> str:
    priority = [
        "Successful Reorganization",
        "Robust Transfer",
        "Risk-Control Win",
        "Process-Only Gain",
        "Skill-Dominant Transfer",
        "Residual Bottleneck",
        "Mixed / Neutral",
    ]
    for label in priority:
        if label in labels:
            return label
    return labels[0] if labels else "Mixed / Neutral"


def _trace_cells(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {
        (row["case_id"], row["init_profile"], row["method"]): row
        for row in rows if row["valid"]
    }
    cells = sorted({
        (row["case_id"], row["init_profile"])
        for row in rows if row["valid"] and row["method"] == TRACE
    })
    out: list[dict[str, Any]] = []
    for case_id, init in cells:
        trace = by_key[(case_id, init, TRACE)]
        static = by_key[(case_id, init, STATIC)]
        shared = by_key[(case_id, init, SHARED)]
        skill = by_key[(case_id, init, SKILL)]
        best = max([shared, skill], key=lambda row: row["heldout"])
        growth_delta = trace["growth"] - static["growth"]
        heldout_delta = trace["heldout"] - static["heldout"]
        gap = trace["growth"] - trace["heldout"]
        skill_gap = trace["heldout"] - skill["heldout"]
        cell = {
            "case_id": case_id,
            "family": trace["family"],
            "variant": trace["variant"],
            "init_profile": init,
            "init_label": trace["init_label"],
            "trace_growth": trace["growth"],
            "trace_heldout": trace["heldout"],
            "transfer_gap": gap,
            "trace_retention": _ratio(trace["heldout"], trace["growth"]),
            "static_growth": static["growth"],
            "static_heldout": static["heldout"],
            "static_transfer_gap": static["growth"] - static["heldout"],
            "skill_growth": skill["growth"],
            "skill_heldout": skill["heldout"],
            "skill_transfer_gap": skill["growth"] - skill["heldout"],
            "shared_growth": shared["growth"],
            "shared_heldout": shared["heldout"],
            "shared_transfer_gap": shared["growth"] - shared["heldout"],
            "best_knowledge_method": best["method"],
            "best_knowledge_heldout": best["heldout"],
            "growth_delta_vs_static": growth_delta,
            "heldout_delta_vs_static": heldout_delta,
            "transfer_efficiency_vs_static": (
                heldout_delta / growth_delta if growth_delta > 0.25 else None
            ),
            "heldout_delta_vs_shared": trace["heldout"] - shared["heldout"],
            "heldout_delta_vs_skill": skill_gap,
            "heldout_delta_vs_best_knowledge": trace["heldout"] - best["heldout"],
            "gap_delta_vs_skill": gap - (skill["growth"] - skill["heldout"]),
            "catfail_trace": trace["catfail"],
            "catfail_static": static["catfail"],
            "catfail_delta_vs_static": trace["catfail"] - static["catfail"],
            "balanced_transfer_trace": trace["balanced_transfer"],
            "balanced_transfer_delta_vs_static": trace["balanced_transfer"] - static["balanced_transfer"],
            "org_cost": trace["change_cost"],
            "trials": trace["trials"],
            "commits": trace["commits"],
            "rollbacks": trace["rollbacks"],
            "handoff_memory": trace["handoff_memory"],
            "handoff_skill": trace["handoff_skill"],
            "self_remedial_skill": trace["self_remedial_skill"],
            "weakest_role": trace["weakest_role"],
            "weakest_role_score": trace["weakest_role_score"],
            "initial_roles": trace["initial_roles"],
            "final_roles": trace["final_roles"],
        }
        labels = _label_trace_cell(cell)
        cell["labels"] = labels
        cell["primary_label"] = _primary_label(labels)
        out.append(cell)
    return out


def _aggregate_trace_cells(cells: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        grouped[str(cell.get(key))].append(cell)
    out: dict[str, dict[str, Any]] = {}
    for value, selected in sorted(grouped.items()):
        out[value] = {
            "n": len(selected),
            "family": _mode([str(row.get("family") or "") for row in selected]) if key == "case_id" else None,
            "trace_growth": _avg(selected, "trace_growth"),
            "trace_heldout": _avg(selected, "trace_heldout"),
            "transfer_gap": _avg(selected, "transfer_gap"),
            "trace_retention": _avg(selected, "trace_retention"),
            "transfer_efficiency_vs_static": _avg(selected, "transfer_efficiency_vs_static"),
            "heldout_delta_vs_static": _avg(selected, "heldout_delta_vs_static"),
            "heldout_delta_vs_skill": _avg(selected, "heldout_delta_vs_skill"),
            "heldout_delta_vs_best_knowledge": _avg(selected, "heldout_delta_vs_best_knowledge"),
            "gap_delta_vs_skill": _avg(selected, "gap_delta_vs_skill"),
            "catfail_delta_vs_static": _avg(selected, "catfail_delta_vs_static"),
            "balanced_transfer_delta_vs_static": _avg(selected, "balanced_transfer_delta_vs_static"),
            "org_cost": _avg(selected, "org_cost"),
            "trials": _avg(selected, "trials"),
            "commits": _avg(selected, "commits"),
            "rollbacks": _avg(selected, "rollbacks"),
            "handoff_memory": _avg(selected, "handoff_memory"),
            "handoff_skill": _avg(selected, "handoff_skill"),
            "self_remedial_skill": _avg(selected, "self_remedial_skill"),
            "weakest_role_score": _avg(selected, "weakest_role_score"),
            "weakest_role_mode": _mode([str(row.get("weakest_role") or "") for row in selected]),
            "robust_transfer_cells": sum(1 for row in selected if "Robust Transfer" in row["labels"]),
            "process_only_cells": sum(1 for row in selected if "Process-Only Gain" in row["labels"]),
            "skill_dominant_cells": sum(1 for row in selected if "Skill-Dominant Transfer" in row["labels"]),
            "successful_reorg_cells": sum(1 for row in selected if "Successful Reorganization" in row["labels"]),
            "risk_control_cells": sum(1 for row in selected if "Risk-Control Win" in row["labels"]),
            "residual_bottleneck_cells": sum(1 for row in selected if "Residual Bottleneck" in row["labels"]),
        }
    return out


def _label_summary(cells: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    labels = [
        "Robust Transfer",
        "Process-Only Gain",
        "Skill-Dominant Transfer",
        "Successful Reorganization",
        "Risk-Control Win",
        "Residual Bottleneck",
        "Mixed / Neutral",
    ]
    out: dict[str, dict[str, Any]] = {}
    for label in labels:
        selected = [cell for cell in cells if label in cell["labels"]]
        out[label] = {
            "n": len(selected),
            "mean_heldout": _avg(selected, "trace_heldout"),
            "mean_gap": _avg(selected, "transfer_gap"),
            "mean_org_cost": _avg(selected, "org_cost"),
            "mean_delta_vs_static": _avg(selected, "heldout_delta_vs_static"),
            "mean_delta_vs_skill": _avg(selected, "heldout_delta_vs_skill"),
            "examples": [
                f"{cell['case_id']}:{cell['init_profile']}"
                for cell in sorted(selected, key=lambda row: abs(row["heldout_delta_vs_static"]), reverse=True)[:3]
            ],
        }
    return out


def _bootstrap_summary(cells: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    metrics = {
        "trace_transfer_gap": [cell["transfer_gap"] for cell in cells],
        "trace_minus_static_heldout": [cell["heldout_delta_vs_static"] for cell in cells],
        "trace_minus_skill_heldout": [cell["heldout_delta_vs_skill"] for cell in cells],
        "trace_minus_best_knowledge_heldout": [cell["heldout_delta_vs_best_knowledge"] for cell in cells],
        "trace_gap_minus_skill_gap": [cell["gap_delta_vs_skill"] for cell in cells],
        "trace_minus_static_catfail": [cell["catfail_delta_vs_static"] for cell in cells],
    }
    return {name: _bootstrap_ci(values) for name, values in metrics.items()}


def analyze(analysis_path: Path) -> dict[str, Any]:
    data = _load_json(analysis_path)
    source_rows = data.get("runs") or data.get("rows") or []
    rows = [_canonical_row(row) for row in source_rows]
    validation = _validate_input(data, rows)
    if not validation["source_complete"]:
        raise RuntimeError(f"incomplete input for transfer-gap analysis: {validation}")
    trace_cells = _trace_cells(rows)
    method_summary = _method_summary(rows)
    return {
        "version": "transfer_gap_v15_20260726",
        "source_analysis": str(analysis_path),
        "validation": validation,
        "method_summary": method_summary,
        "trace_by_init": _aggregate_trace_cells(trace_cells, "init_profile"),
        "trace_by_family": _aggregate_trace_cells(trace_cells, "family"),
        "trace_by_case": _aggregate_trace_cells(trace_cells, "case_id"),
        "label_summary": _label_summary(trace_cells),
        "bootstrap": _bootstrap_summary(trace_cells),
        "trace_cells": trace_cells,
    }


def _write_csv(cells: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in cells:
        row = dict(cell)
        row["labels"] = "; ".join(cell["labels"])
        rows.append(row)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def _table_method_summary(result: dict[str, Any]) -> list[str]:
    lines = [
        "| Method | N | Growth | Heldout | TransferGap | Retention | BT | CatFail | OrgCost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = result["method_summary"][method]
        lines.append(
            f"| {item['label']} | {item['n']} | {_fmt(item['growth'])} | "
            f"{_fmt(item['heldout'])} | {_fmt(item['transfer_gap'])} | "
            f"{_pct(item['retention'])} | {_fmt(item['balanced_transfer'])} | "
            f"{_pct(item['catfail'])} | {_fmt(item['org_cost'])} |"
        )
    return lines


def _table_bootstrap(result: dict[str, Any]) -> list[str]:
    names = {
        "trace_transfer_gap": "TRACE-EVO TransferGap",
        "trace_minus_static_heldout": "TRACE-EVO - Static Heldout",
        "trace_minus_skill_heldout": "TRACE-EVO - Skill Heldout",
        "trace_minus_best_knowledge_heldout": "TRACE-EVO - BestKnowledge Heldout",
        "trace_gap_minus_skill_gap": "TRACE Gap - Skill Gap",
        "trace_minus_static_catfail": "TRACE-EVO - Static CatFail",
    }
    lines = [
        "| Metric | Mean | 95% CI Low | 95% CI High |",
        "|---|---:|---:|---:|",
    ]
    for key, label in names.items():
        item = result["bootstrap"][key]
        if key.endswith("catfail"):
            lines.append(
                f"| {label} | {_signed_pp(item['mean'])} | "
                f"{_signed_pp(item['ci_low'])} | {_signed_pp(item['ci_high'])} |"
            )
        else:
            lines.append(
                f"| {label} | {_signed(item['mean'])} | "
                f"{_signed(item['ci_low'])} | {_signed(item['ci_high'])} |"
            )
    return lines


def _table_by_init(result: dict[str, Any]) -> list[str]:
    lines = [
        "| Init | N | Growth | Heldout | Gap | Retention | Eff vs Static | Delta Static | Delta Skill | OrgCost | Trial/Commit/Rollback | Handoff M/S | Weakest |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for init in ("global_fit", "partial_mismatch", "global_mismatch"):
        item = result["trace_by_init"][init]
        lines.append(
            f"| {INIT_LABELS.get(init, init)} | {item['n']} | {_fmt(item['trace_growth'])} | "
            f"{_fmt(item['trace_heldout'])} | {_fmt(item['transfer_gap'])} | "
            f"{_pct(item['trace_retention'])} | {_pct(item['transfer_efficiency_vs_static'])} | "
            f"{_signed(item['heldout_delta_vs_static'])} | "
            f"{_signed(item['heldout_delta_vs_skill'])} | {_fmt(item['org_cost'])} | "
            f"{_fmt(item['trials'], 2)}/{_fmt(item['commits'], 2)}/{_fmt(item['rollbacks'], 2)} | "
            f"{_fmt(item['handoff_memory'], 2)}/{_fmt(item['handoff_skill'], 2)} | "
            f"{_fmt(item['weakest_role_score'])} |"
        )
    return lines


def _table_by_family(result: dict[str, Any]) -> list[str]:
    lines = [
        "| Family | N | TRACE Gap | Eff vs Static | Delta Static | Delta Skill | Delta BestKnowledge | Delta CatFail | OrgCost | Successful Reorg | Residual Bottleneck |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, item in sorted(result["trace_by_family"].items()):
        lines.append(
            f"| {family} | {item['n']} | {_fmt(item['transfer_gap'])} | "
            f"{_pct(item['transfer_efficiency_vs_static'])} | "
            f"{_signed(item['heldout_delta_vs_static'])} | {_signed(item['heldout_delta_vs_skill'])} | "
            f"{_signed(item['heldout_delta_vs_best_knowledge'])} | {_signed_pp(item['catfail_delta_vs_static'])} | "
            f"{_fmt(item['org_cost'])} | {item['successful_reorg_cells']} | {item['residual_bottleneck_cells']} |"
        )
    return lines


def _table_by_case(result: dict[str, Any]) -> list[str]:
    lines = [
        "| Case | Family | N | TRACE Gap | Eff vs Static | Delta Static | Delta Skill | Delta BestKnowledge | OrgCost | Weakest Mode | ProcessOnly | Robust | SkillDominant |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    items = sorted(
        result["trace_by_case"].items(),
        key=lambda kv: float(kv[1]["transfer_gap"] or 0.0),
        reverse=True,
    )
    for case_id, item in items:
        lines.append(
            f"| `{case_id}` | {item['family']} | {item['n']} | {_fmt(item['transfer_gap'])} | "
            f"{_pct(item['transfer_efficiency_vs_static'])} | "
            f"{_signed(item['heldout_delta_vs_static'])} | {_signed(item['heldout_delta_vs_skill'])} | "
            f"{_signed(item['heldout_delta_vs_best_knowledge'])} | {_fmt(item['org_cost'])} | "
            f"{item['weakest_role_mode']} | {item['process_only_cells']} | "
            f"{item['robust_transfer_cells']} | {item['skill_dominant_cells']} |"
        )
    return lines


def _table_labels(result: dict[str, Any]) -> list[str]:
    descriptions = {
        "Robust Transfer": "工作期收益稳定迁移，且冻结不低于 Static。",
        "Process-Only Gain": "工作期明显变强，但冻结收益没有等比例保留。",
        "Skill-Dominant Transfer": "Skill-Transfer 冻结期明显更稳。",
        "Successful Reorganization": "错配场景中换岗后冻结收益明显。",
        "Risk-Control Win": "严重失败明显减少，且冻结不低于 Static。",
        "Residual Bottleneck": "冻结阶段仍有得分极低的岗位短板。",
        "Mixed / Neutral": "未命中上述强标签。",
    }
    lines = [
        "| Label | Count / 36 | Mean Heldout | Mean Gap | Mean OrgCost | Delta Static | Delta Skill | Examples | Meaning |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for label, item in result["label_summary"].items():
        lines.append(
            f"| {label} | {item['n']} | {_fmt(item['mean_heldout'])} | "
            f"{_fmt(item['mean_gap'])} | {_fmt(item['mean_org_cost'])} | "
            f"{_signed(item['mean_delta_vs_static'])} | {_signed(item['mean_delta_vs_skill'])} | "
            f"{', '.join(item['examples']) if item['examples'] else '-'} | {descriptions[label]} |"
        )
    return lines


def _table_examples(result: dict[str, Any]) -> list[str]:
    cells = result["trace_cells"]
    robust = sorted(
        [cell for cell in cells if "Robust Transfer" in cell["labels"]],
        key=lambda cell: cell["heldout_delta_vs_static"],
        reverse=True,
    )[:5]
    process_only = sorted(
        [cell for cell in cells if "Process-Only Gain" in cell["labels"]],
        key=lambda cell: cell["transfer_gap"],
        reverse=True,
    )[:5]
    skill_dominant = sorted(
        [cell for cell in cells if "Skill-Dominant Transfer" in cell["labels"]],
        key=lambda cell: cell["heldout_delta_vs_skill"],
    )[:5]
    selected = [("Robust / successful", cell) for cell in robust]
    selected += [("Process-only", cell) for cell in process_only]
    selected += [("Skill-dominant", cell) for cell in skill_dominant]
    lines = [
        "| Group | Case | Init | Growth | Heldout | Gap | Delta Static | Delta Skill | OrgCost | Trial/Commit/Rollback | Weakest | Labels |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for group, cell in selected:
        lines.append(
            f"| {group} | `{cell['case_id']}` | {INIT_LABELS.get(cell['init_profile'], cell['init_profile'])} | "
            f"{_fmt(cell['trace_growth'])} | {_fmt(cell['trace_heldout'])} | {_fmt(cell['transfer_gap'])} | "
            f"{_signed(cell['heldout_delta_vs_static'])} | {_signed(cell['heldout_delta_vs_skill'])} | "
            f"{_fmt(cell['org_cost'])} | {_fmt(cell['trials'], 0)}/{_fmt(cell['commits'], 0)}/{_fmt(cell['rollbacks'], 0)} | "
            f"{cell['weakest_role']} / {_fmt(cell['weakest_role_score'])} | {'; '.join(cell['labels'])} |"
        )
    return lines


def _write_markdown(result: dict[str, Any], path: Path, *, output_json: Path, output_csv: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    validation = result["validation"]
    trace = result["method_summary"][TRACE]
    skill = result["method_summary"][SKILL]
    static = result["method_summary"][STATIC]
    lines: list[str] = [
        "# Growth-to-Heldout Transfer Gap 分析结果",
        "",
        "## 一句话结论",
        "",
        (
            f"本分析复用已完成的 Terra + Doubao Lite 12case/144run 主实验，不新增模型调用。"
            f"TRACE-EVO 的工作期均分为 `{_fmt(trace['growth'])}`，冻结均分为 `{_fmt(trace['heldout'])}`，"
            f"迁移落差为 `{_fmt(trace['transfer_gap'])}`；这个落差明显高于 Static 的 `{_fmt(static['transfer_gap'])}` "
            f"和 Skill-Transfer 的 `{_fmt(skill['transfer_gap'])}`。这说明 TRACE-EVO 的在线组织收益很强，"
            "但其中一部分没有一比一迁移到冻结任务。"
        ),
        "",
        "## 数据与完整性",
        "",
        f"- 输入分析文件：`{result['source_analysis']}`",
        f"- 结构化输出：`{output_json}`",
        f"- 单元 CSV：`{output_csv}`",
        f"- 有效行：`{validation['valid_rows']}`；配对单元：`{validation['paired_cells']}`。",
        f"- 缺失方法：`{validation['missing_methods'] or []}`；不完整单元：`{validation['incomplete_cells'] or []}`。",
        f"- 源数据完整性：`{validation['source_complete']}`。",
        "",
        "## Table 1. 方法级迁移落差",
        "",
        *_table_method_summary(result),
        "",
        "解释：`TransferGap = Growth - Heldout`，越大表示工作期表现越不能完整保留到冻结任务；`Retention = Heldout / Growth`。",
        "",
        "## Table 2. 配对 Bootstrap 置信区间",
        "",
        *_table_bootstrap(result),
        "",
        "解释：bootstrap 单元为 36 个 `case + initialization` 配对单元，随机种子固定为 `7`，重采样 `10000` 次。",
        "",
        "## Table 3. TRACE-EVO 按初始化层拆分",
        "",
        *_table_by_init(result),
        "",
        "观察：`global_fit` 的 TRACE-EVO 工作期最高，但迁移落差也最大；`global_mismatch` 的组织动作更多，落差反而更小。",
        "",
        "## Table 4. 任务族级分析",
        "",
        *_table_by_family(result),
        "",
        "解释：`Delta Skill` 为 TRACE-EVO 冻结均分减去 Skill-Library-Transfer 冻结均分；负值表示 Skill-Transfer 在该任务族冻结阶段更稳。",
        "",
        "## Table 5. Case 级迁移落差",
        "",
        *_table_by_case(result),
        "",
        "说明：按 TRACE-EVO 的 `TransferGap` 从高到低排序，便于定位“工作期强但冻结掉分”的 case。",
        "",
        "## Table 6. TRACE-EVO 单元标签分布",
        "",
        *_table_labels(result),
        "",
        "标签可以重叠，所以 Count 之和不等于 36。`Mixed / Neutral` 表示未命中强规则。",
        "",
        "## Table 7. 典型单元",
        "",
        *_table_examples(result),
        "",
        "## 论文可用解释",
        "",
        (
            "TRACE-EVO 的结果表明，在线组织演化和可冻结迁移的程序知识不是同一件事。"
            "TRACE-EVO 更擅长在连续工作中根据失败信号调整组织、压低灾难失败率，并在严重错配时通过换岗和 handoff 修复结构；"
            "但在初始组织已经合理或任务需要稳定流程复用时，Skill-Library-Transfer 的冻结迁移可能更强。"
            "因此，论文中应把 TRACE-EVO 的贡献表述为“提升在线组织适配和风险控制，并揭示组织收益到可迁移知识之间的落差”，"
            "而不是简单声称它在所有冻结均分上超过所有知识基线。"
        ),
        "",
        "## 后续动作",
        "",
        "1. 如果要提升 TRACE-EVO 冻结均分，应优先把 Skill-Transfer 的稳定 skill 认证机制并入 handoff 后的跨情境再认证。",
        "2. 对 `Process-Only Gain` 和 `Skill-Dominant Transfer` 单元做人工 trace 审计，检查 handoff memory 是否过于局部。",
        "3. 这项分析本身不得用冻结结果反向调整工作期策略；如果要改方法，必须另开预注册消融或小规模 pilot。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    result = analyze(args.analysis)
    _write_json(result, args.output_json)
    _write_csv(result["trace_cells"], args.output_csv)
    _write_markdown(result, args.output_md, output_json=args.output_json, output_csv=args.output_csv)
    print(json.dumps({
        "output_json": str(args.output_json),
        "output_md": str(args.output_md),
        "output_csv": str(args.output_csv),
        "validation": result["validation"],
        "trace_transfer_gap": result["method_summary"][TRACE]["transfer_gap"],
        "trace_heldout_delta_vs_skill_mean": result["bootstrap"]["trace_minus_skill_heldout"]["mean"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
