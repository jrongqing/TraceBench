# TRACEBench

TRACEBench evaluates how heterogeneous multi-agent teams adapt to changing work. TRACE-EVO uses observed work outcomes to reassign roles, transfer role-specific knowledge, and validate changes on subsequent tasks.

## Benchmark

Each of 12 enterprise cases covers 24 work tasks followed by 12 held-out tasks. Two agents use a stronger model and three use a lighter model. Model identities stay fixed. During held-out evaluation, the team can use existing knowledge, but roles, memory, and skills are frozen.

The six task families cover release artifacts, incident response, data reconciliation, configuration changes, evidence synthesis, and resource allocation. Each case has three initial assignments with identical task streams. The primary metric is mean held-out score on a 0–10 scale.

## Quick start

Use Python 3.10 or later on Linux, macOS, or WSL. The run-directory lock uses the Unix fcntl module. Run commands from the repository root.

~~~sh
python -m pip install -e .
python -m unittest discover -s tests -p 'test_research_v15_cases.py'
~~~

Inspect one v1.5 case offline without credentials or model calls.

~~~python
from tracebench.research_v15_cases import RESEARCH_V15_CASES, build_research_v15_case

case = build_research_v15_case(RESEARCH_V15_CASES[0], "partial_mismatch")
print(case["case_id"], len(case["episodes"]), len(case["heldout"]))
print(case["initialization"]["roles"])
~~~

## Repository guide

- [Benchmark card](BENCHMARK_CARD.md) describes the protocol and metrics.
- [Case generator](tracebench/research_v15_cases.py) and [simulator](tracebench/research_v15_simulator.py) define the business tasks and validation rules.
- [Controllers](tracebench/research_v15_controllers.py) implement TRACE-EVO, baselines, and ablations. They inherit shared behavior from v1.3 and v1.1.
- [Campaign configurations](configs/trace_evo_campaigns/) define model pairs and experimental conditions.
- [Campaign and analysis utilities](trace_evo/) orchestrate paired runs and summarize run directories.

## Model experiments

Inspect scheduler options without launching a campaign.

~~~sh
python -m trace_evo.campaign_runner --config configs/trace_evo_campaigns/campaign_stageC_v15_20260721.json --help
~~~

The supplied API endpoints are placeholders. For live runs, use a private configuration copy ending in .local.json and supply credentials through environment variables. Live experiments can incur provider charges. Set a separate output directory for each campaign. Raw model responses and run logs are excluded.
