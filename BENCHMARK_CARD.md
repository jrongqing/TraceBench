# TRACEBench Benchmark Card

## Purpose

TRACEBench evaluates long-horizon heterogeneous multi-agent organizations. The
benchmark asks whether a multi-agent team can use work-phase evidence to form a
better organization that transfers to held-out business tasks after learning and
role changes are frozen.

## Version

The current benchmark suite is Research v1.5.

## Task structure

- 12 enterprise cases grouped into 6 families.
- 5 fixed agent identities per run.
- 5 case-specific roles per team.
- 24 work-phase tasks followed by 12 held-out tasks.
- 3 fixed initialization profiles per case: `global_fit`,
  `partial_mismatch`, and `global_mismatch`.

The held-out phase freezes the organization: no learning, role reassignment, or
knowledge editing is allowed.

## Metrics

The primary metric is the held-out mean score. Additional metrics include work
score, overall score, BalancedTransfer, catastrophic failure rate, organization
action count, trial assignments, commits, rollbacks, and knowledge-handoff
counts. Metric definitions are implemented in `tracebench/scorecard.py`,
`tracebench/strict_scorecard.py`, and the analysis scripts under `trace_evo/`.

## Data and labels

Benchmark cases and deterministic checkers are implemented as structured Python
case definitions and manifests. The simulator checks business operations against private task contracts.

## Intended use

TRACEBench is intended for studying role assignment, organizational adaptation,
memory governance, skill transfer, and long-horizon multi-agent evaluation.

## Limitations

The benchmark is a controlled enterprise simulation rather than a deployment
benchmark. API-based LLM runs can vary with provider snapshots and service
conditions. The organization cost reported by the benchmark is an action-count
proxy, not a direct dollar, latency, or token-cost measure.
