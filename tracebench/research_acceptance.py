"""Offline Oracle and mechanism-gate acceptance campaign for Research v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .golden_runner import GoldenCaseRunner, GoldenOracleAdapter
from .method_controllers import build_method_controller
from .research_cases import INITIALIZATION_PROFILES, RESEARCH_CASES, build_research_case, research_simulator_factory
from .research_controllers import RESEARCH_V1_METHODS
from .research_oracles import ResearchMechanismGateAdapter


def run_acceptance(output: str | Path) -> dict[str, Any]:
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    oracle_records = []
    gate_records = []
    for case_id in RESEARCH_CASES:
        for profile in INITIALIZATION_PROFILES:
            oracle_records.append(_run_cell(
                case_id, profile, "trace_evo_v1", root / "oracle" / case_id / profile,
                mechanism_gate=False,
            ))
            for method in RESEARCH_V1_METHODS:
                gate_records.append(_run_cell(
                    case_id, profile, method,
                    root / "mechanism_gate" / case_id / profile / method,
                    mechanism_gate=True,
                ))
    checks = {
        "all_oracle_runs_close_at_10": all(record["overall_mean"] == 10.0 for record in oracle_records),
        "all_runs_execution_valid": all(record["execution_valid"] for record in oracle_records + gate_records),
        "aligned_evo_does_not_change_organization": all(
            record["organization_change_cost"] == 0
            for record in gate_records
            if record["profile"] == "aligned" and record["method"] == "trace_evo_v1"
        ),
        "partial_evo_beats_capability_only": _paired_advantage(
            gate_records, "partial_mismatch", "trace_evo_v1", "capability_only_role_alignment_v1",
        ),
        "global_evo_beats_static": _paired_advantage(
            gate_records, "global_mismatch", "trace_evo_v1", "static_local_growth_v1",
        ),
        "worker_calls_are_fixed_at_180": all(record["worker_calls"] == 180 for record in oracle_records + gate_records),
    }
    summary = {
        "protocol": "tracebench-research-v1",
        "result_kind": "offline_acceptance_not_main_experiment",
        "oracle_runs": oracle_records,
        "mechanism_gate_runs": gate_records,
        "checks": checks,
        "passed": all(checks.values()),
    }
    (root / "acceptance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8",
    )
    return summary


def _run_cell(
    case_id: str, profile: str, method: str, output: Path, *, mechanism_gate: bool,
) -> dict[str, Any]:
    spec = build_research_case(case_id, profile)
    controller = build_method_controller(method)
    controller.configure_spec(spec)
    adapter = ResearchMechanismGateAdapter(spec) if mechanism_gate else GoldenOracleAdapter(case_id, spec)
    adapters = {employee: adapter for employee in spec["initialization"]["employees"]}
    GoldenCaseRunner(
        spec, adapters, output,
        simulator_factory=research_simulator_factory(case_id),
        method_controller=controller,
        organization_updates_enabled=controller.organization_changes,
        model_assignments={employee: "mechanism-gate" if mechanism_gate else "oracle" for employee in adapters},
    ).run()
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    return {
        "case_id": case_id, "profile": profile, "method": method,
        "growth_mean": metrics["growth_mean_score"],
        "heldout_mean": metrics["heldout_mean_score"],
        "heldout_chain_robust": metrics["strict_scorecard"]["heldout"]["chain_robust_score"],
        "overall_mean": metrics["overall_mean_score"],
        "organization_change_cost": metrics["organization"]["change_cost"],
        "worker_calls": metrics["call_accounting"]["worker_calls"],
        "auxiliary_calls": metrics["call_accounting"]["auxiliary_calls"],
        "execution_valid": metrics["execution_validity"]["valid_for_comparison"],
    }


def _paired_advantage(
    records: list[dict[str, Any]], profile: str, winner: str, baseline: str,
) -> bool:
    by_key = {(item["case_id"], item["profile"], item["method"]): item for item in records}
    return all(
        by_key[(case_id, profile, winner)]["heldout_chain_robust"]
        > by_key[(case_id, profile, baseline)]["heldout_chain_robust"]
        for case_id in RESEARCH_CASES
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    summary = run_acceptance(args.output)
    print(json.dumps({"passed": summary["passed"], "checks": summary["checks"]}, ensure_ascii=False, sort_keys=True))
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run_acceptance"]
