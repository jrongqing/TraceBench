# `AGENTS.md` — TRACEBench 仓库工作指南

适用于根目录及其子目录。面向维护代码和实验的编程 Agent。本文中的“员工”指被评测的模型实例，“控制器”指组织策略。先看 [项目导读](PROJECT_GUIDE.md) 理解研究动机。若只有公开代码，直接从下列入口开始。

## 1. 确定范围和证据

- 默认研究基线为 Research v1.5，代码后缀 v15。问题是固定两强三弱的模型身份，在 24 个工作任务中调整岗位并交接知识，能否提高组织冻结后 12 个任务的硬分。主比较为 `trace_evo_v15` 对 `static_growth_v15`、`shared_workflow_memory_v15`、`skill_library_transfer_v15`。
- 确认当前目录有 `pyproject.toml`、`tracebench/`、`trace_evo/`、`configs/`、`tests/`。评审包可能没有 .git，公开克隆可能没有 `results/`、论文、预注册之外的说明材料。先确认实际文件和目标副本。记录当前提交或输入文件哈希，避免把另一份克隆当作已同步。
- 复核实现从源码、测试和具体配置取证。复核论文数字从结果明细取证。新运行写入独立目录，保留原始基线和预注册哈希。缺少运行数据时说明能完成的层级。评审文档中的 suite-list、suite-generate 和 suite-smoke 走旧 `scenario_suite` 路径，不能用来证明 v15 通过。
- 以下命令都从根目录执行。Python ≥3.10。`pyproject.toml` 只发现 tracebench*，`trace_evo` 的命令用 python -m 从仓库根目录运行。确定性检查只依赖标准库。需要安装包时在虚拟环境执行 python -m pip install -e .。

## 2. 优先运行的离线检查

### A. 规格与配对检查，Windows 也可运行

将 Python 代码块整体交给解释器。Bash 可用 python -B - 后接 here-document，PowerShell 可把多行 here-string 通过管道传给 python -B -。不要开启 -O，下面使用了 assert。此检查读取私有规格做一致性断言，只打印计数。

~~~python
from tracebench.research_v15_cases import (
    RESEARCH_V15_CASES, INITIALIZATION_PROFILES_V15, build_research_v15_case,
)
from tracebench.research_protocol import controller_configuration_view

distance = {"global_fit": 0, "partial_mismatch": 3, "global_mismatch": 5}
assert len(set(RESEARCH_V15_CASES)) == 12
assert set(INITIALIZATION_PROFILES_V15) == set(distance)
count = 0
for case in RESEARCH_V15_CASES:
    base = build_research_v15_case(case, "global_fit")
    original = base["initialization"]["roles"]
    for profile, expected in distance.items():
        spec = build_research_v15_case(case, profile)
        init = spec["initialization"]
        assert sorted(init["roles"].values()) == ["E1", "E2", "E3", "E4", "E5"]
        assert sum(init["roles"][r] != original[r] for r in original) == expected
        assert init["employees"] == base["initialization"]["employees"]
        assert init["documents"] == base["initialization"]["documents"]
        for key in ("episodes", "heldout", "_v15_runtime", "oracle_actions"):
            assert spec[key] == base[key], (case, profile, key)
        assert (len(spec["episodes"]), len(spec["heldout"])) == (24, 12)
        assert all(t["heldout"] and not t["rke_mutation_allowed"] for t in spec["heldout"])
        view = controller_configuration_view(spec)
        assert not {"oracle_actions", "_v15_runtime"} & view.keys()
        assert "documents" not in view["initialization"]
        assert all("checks" not in t for t in view["episodes"] + view["heldout"])
        count += 1
assert count == 36
print("v15 specs OK:", count)
~~~

预期 v15 specs OK: 36。这只能验证生成和部分可见性约束，不能证明模型执行正确。

### B. 离线执行测试，使用 Linux、macOS 或 WSL

~~~sh
python -B -m unittest discover -s tests -p 'test_research_v15_cases.py'
python -B -m unittest discover -s tests -p 'test_research_protocol.py'
python -B -m unittest discover -s tests -p 'test_scorecard.py'
python -B -m unittest discover -s tests
~~~

- `golden_runner.py` 顶层导入 fcntl。原生 Windows 无此模块，导入错误应报告为平台限制。不要用空锁绕过并发保护。WSL 已安装时可从 /`mnt/d/TRACEBench` 进入，选择当地可用的 Python 3.10+ 解释器。
- 基线 v15 专项有 40 个测试。`test_oracle_closes_both_stateful_streams_and_redacts_persisted_truth` 虽然名字中写 both，实际循环所有 12 个案例。它用 GoldenOracleAdapter 在 `global_mismatch` 下检查每例 36 题、均分 10 及落盘脱敏。Oracle 使用参考答案，只衡量任务能否按设计完成。
- 历史检查记录为 Windows 临时适配文件锁后 258/259 通过。`tests/test_research_v11_cases.py` 的 `test_calibration_configuration_matches_executable_specs` 中，AtlasPay 与 ShieldSOC 的 `partial_mismatch` 哈希曾与 `configs/research_v1_1/preregistration.json` 不同。遇到失败先在未改动副本对照核实，再判断是否为新回归。该记录不能替代本次实测。

### C. 可选，复算评审包主结果

输入为 `results/main/main_results_cells.csv`。不存在时跳过并说明缺少配对明细。标准库脚本不读取私密日志，也不请求模型。

~~~python
import csv
from collections import defaultdict
from math import isclose
from statistics import mean
from tracebench.research_v15_cases import RESEARCH_V15_CASES, INITIALIZATION_PROFILES_V15

with open("results/main/main_results_cells.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
groups = defaultdict(dict)
for row in rows:
    pairs = groups[row["model_pair"]]
    key = row["case_id"], row["initialization_profile"]
    assert key not in pairs, key
    trace = float(row["trace_heldout"])
    delta = trace - float(row["static_heldout"])
    best = max(float(row["shared_memory_heldout"]), float(row["skill_transfer_heldout"]))
    assert isclose(delta, float(row["delta_h_vs_static"]), abs_tol=1e-9)
    assert isclose(trace - best, float(row["delta_h_vs_best_strong"]), abs_tol=1e-9)
    pairs[key] = delta
expected = {(c, p) for c in RESEARCH_V15_CASES for p in INITIALIZATION_PROFILES_V15}
assert len(rows) == 144 and len(groups) == 4
for model, pairs in groups.items():
    assert pairs.keys() == expected
    print(model, len(pairs), round(mean(pairs.values()), 4), sum(x > 0 for x in pairs.values()))
all_deltas = [v for pairs in groups.values() for v in pairs.values()]
print("total", len(all_deltas), round(mean(all_deltas), 6), sum(v > 0 for v in all_deltas))
~~~

基线输出 total 144 1.08912 110。每组 36 对，严格胜场按 Dola、DeepSeek、MiniMax、GPT 顺序为 32、25、21、32。非负包含平局。`best_strong` 逐单元选择较高的知识基线。它与取两种方法的总体均分最大值不同。主 CSV 不含所有基线的逐题指标，不能单靠它还原 BT、所有分层灾难率或原始推理过程。

## 3. 沿真实调用顺序定位

以下省略目录时，执行模块在 `tracebench/`，调度和统计在 `trace_evo/`。

| 步骤 | 入口 | 检查内容 |
|---|---|---|
| 展开作业 | `campaign_runner.py` 的 `_jobs`、`_command`、`run_campaign` | 模型组合由配置固定，作业按案例、初始化和方法展开，子进程运行 python -m tracebench.cli suite-ark |
| 构造世界 | `research_v15_cases.py` 的 `build_research_v15_case`、`_equal_initialization`、`_episode`、`_world_for` | 规格由代码生成。v05 清单、旧版 `fixed_three_initializations` JSON 不能代替这里的初始化。r1 为工作 1–10，r2 为 11–18，r3 为 19–24，冻结轮换 `r2/r3/r1` |
| 创建控制器 | `method_controllers.py` 的 `METHOD_NAMES`、`build_method_controller`，`research_v15_controllers.py` 的 `RESEARCH_V15_METHODS` | CLI 另有 v15 白名单。保留旧方法 ID，对照检查实际实例和继承顺序 |
| 执行一题 | `golden_runner.py` 的 GoldenCaseRunner.run，`research_v15_simulator.py` 的 `_execute_business_operation` | 五阶段，每阶段先读文档，最多两轮。按岗位、前置条件和参数验收。`research_results` 中每阶段 2 分 |
| 隔离信息 | `research_protocol.py` 的 `controller_configuration_view`、`worker_public_state`、`controller_runtime_state`、`public_controller_feedback` | 控制器只看允许的配置、状态和公开历史。不能把 `_v15_runtime`、`oracle_actions`、checks、标准参数或冻结答案传入控制器与工作者。保留 CLI 禁止 guided contract repair 的检查 |
| 归因与评审 | `golden_runner.py` 的 `_annotate_blocked_attribution`、`_run_method_after_episode`，`trace_credit.py` 的 `estimate_trace_credit` | 区分直接失败、上游阻塞、已验证交接。信用估计与试岗观测两个公式分开。先处理当题反馈，再按 R1–R4 评审 |
| 试岗及知识 | `research_v11_controllers.py` 的 review、`_global_alignment_plan`、`_role_agent_match`、`_maybe_finish_trial`，`research_v13_controllers.py` 的 `after_episode`、`_handoff_actions` | v15 继承 v13、v11。v13 覆盖部分 v11 行为，避免携带旧题具体参数。v15 定义保护、补救、升级与消融开关。技能程序看 `research_v11_programs.py`，知识工具看 `rke.py` |
| 输出与聚合 | `scorecard.py`、`golden_runner.py`、`analyze_stageB_v15.py` 的 `_row`、`analyze_stageC_v15.py` 的 analyze | 先检查完成度和有效性，再作配对。区分任务、运行、配对单元和模型组合 |

维护主协议时保证员工绑定固定，换岗不换模型。同一配对控制任务、初始化、预算和重试。冻结阶段允许有效知识读取与业务状态变化，禁止继续学习、角色调整、知识编辑、认证和组织权限变化。R4 后无工作验证窗口。避免用冻结结果反复挑阈值并把同一批结果当作独立验证。

## 4. 批量实验与复现边界

### 离线预检

~~~sh
python -B -m trace_evo.campaign_runner --config configs/trace_evo_campaigns/campaign_stageC_v15_20260721.json --help
python -B -m trace_evo.analyze_stageC_v15 --help
python -B -m trace_evo.analyze_matching_ablation_v15 --help
python -B -m trace_evo.analyze_component_ablation_extended_v15 --help
python -B -m trace_evo.analyze_transfer_gap_v15 --help
~~~

调度器在解析完整参数前就读取配置，单独传 --help 可能因旧默认路径失败。下面只枚举作业，不启动调度器。

~~~python
from pathlib import Path
from trace_evo.campaign_runner import _jobs, _load_config

for path in sorted(Path("configs/trace_evo_campaigns").glob("campaign*.json")):
    cfg = _load_config(path)
    jobs = _jobs(cfg)
    assert len({j["name"] for j in jobs}) == len(jobs)
    print(path.name, len(jobs), cfg["methods"])
~~~

四份主配置每份 144 次，匹配消融 144 次，扩展组件消融 72 次。消融会复用已有对照，勿把配置数与最终表行数直接相乘。若修改实验设计，明确记录预期计数差异。

### 真实运行模板，涉及外部模型与费用

只有在任务明确需要调用相应模型、已有可用配置和预算时才启动。纯文档、代码检查和离线复算不用执行本节。以下为 Bash 示例。先把一个主配置复制到私有位置，替换 example.invalid 及对应账户和模型路由，密钥通过配置所指的环境变量提供。不要把密钥写进配置、日志或提交。示例使用独立输出目录，单个 worker 只降低并发，完整配置仍会发起整批运行。

~~~bash
CFG="$HOME/.config/tracebench/stageC.local.json"
RUN="runs/stageC-$(date +%Y%m%d-%H%M%S)"
python -m trace_evo.campaign_runner --config "$CFG" --workers 1 --output-root "$RUN"
~~~

- 小规模验证可在私有配置中保留一个案例、一种初始化和所需对照方法，同时检查 `response_replay` 依赖。它不能满足 Stage C 的 144 次验收门槛。
- 主配置下 Static-Growth 先写精确请求缓存，目标方法只在请求匹配时复用。`require_source` 开启时缺少源缓存会报错。逻辑请求数、实际付费请求数、缓存命中和重试要分别报告。
- 运行目录含 `campaign_state.json`、按作业名分组的子目录和配置指定的缓存。每个作业查看 `metrics.json`、`trace.jsonl`、`final_state.json`、`episodes/<episode_id>/episode_result.json`。不要将响应缓存及原始轨迹随代码发布。
- 只在确认配置、模型、任务与代码一致时复用旧输出目录。调度器会跳过已有效完成的作业，部分作业可能续跑，失败作业可能重启或截断无效后缀。修改条件时分开目录，避免混入旧数据。

### 从已有运行生成报告

以下 Bash 命令只适用于有真实运行目录时。沿用上面 CFG 和 RUN，或先将它们设置为已完成实验的配置路径及作业根目录。输出另存，避免覆盖历史分析。

~~~bash
OUT="reports/$(basename "$RUN")"
python -m trace_evo.analyze_stageC_v15 --config "$CFG" --runs-root "$RUN" \
  --analysis-json "$OUT/analysis.json" --report "$OUT/report.md"
~~~

- 每次检查 `completed_tasks` = 36 与 `execution_validity.valid_for_comparison`。区分无文件、传输失败、持续格式错误、有效但业务得分低。核对 `valid_runs`、缺失单元和各基线 `paired_units`。完整主配置预期每方法 36 次，四方法共 144 次。`stageC_passed` 还含性能条件，单独报告执行完整性。
- 主要字段为 `heldout_mean_score`、`growth_mean_score`、`overall_mean_score`、`scorecard.hard_outcomes.transfer.balanced_transfer_score`、`scorecard.hard_outcomes.heldout.catastrophic_failure_rate`、`organization.change_cost` 和 `method_diagnostics.decisions`。冻结均分是主指标。组织动作数与 API 成本分开。
- `analyze_transfer_gap_v15` 使用 --analysis 指向 Stage C 分析文件，另传 --output-json、--output-md、--output-csv。`analyze_matching_ablation_v15` 需要 --stagec-root、--ablation-root、--out-dir。`analyze_component_ablation_extended_v15` 需要 --config、--runs-root、--stagec-analysis、--previous-ablation、--out-dir。后者需要旧版逐运行消融表，当前 `results/` 的配对差值不能代替。缺失项被填零时先查 `_previous_ablation_rows`。
- 解释试岗数时核对 Stage B 精确匹配 `trial_assign` 与匹配消融脚本包含 trial 的不同规则。不要把继续试岗当作发起新试岗。变更统计口径时保留原定义与新定义的对应关系。

## 5. 改动与最低验证建议

| 任务 | 一起检查的实现 | 先跑哪些 `tests/` 文件 |
|---|---|---|
| 加案例或改业务规则 | `RESEARCH_V15_CASES`、`_CASE_CONFIGS`、各族构造器、文档、工具契约、模拟器、画像注册、配置与预期作业数 | `test_research_v15_cases.py`、`test_interactive_documents.py`、`test_research_protocol.py` |
| 新增控制器或单因素消融 | 新方法 ID、工厂及两个白名单、配置 methods、缓存目标和分析脚本的方法列表。修改继承层时核查其他版本 | `test_research_v15_cases.py`、`test_method_controllers.py`、`test_research_v13_cases.py`、`test_research_v11_cases.py` |
| 改记忆、技能或回滚 | 来源、所有者、版本、待认证、撤销、失败候选排除、快照恢复、可执行技能输入 | `test_rke.py`、`test_research_v11_programs.py`、`test_research_v15_cases.py` |
| 改请求、并发或缓存 | `ark_adapter.py`、`reliability.py`、`response_replay.py`、`cli.py`、`campaign_runner.py` | `test_ark_adapter.py`、`test_cli_budget.py`、`test_response_replay.py`、`test_golden_runner_lock.py` |
| 改评分或分析 | `scorecard.py`、`strict_scorecard.py`、单次 metrics、Stage B、Stage C 与消融表 | `test_scorecard.py`、`test_strict_scorecard.py`、上面的明细复算。用小样例覆盖平局、无效行和缺失对照 |

针对 unittest 文件可替换第 2 节命令的 -p 模式。`tests/test_strict_scorecard.py` 是三个函数式测试，unittest discover 会收集到 0 项。有 pytest 时用 `python -m pytest -q tests/test_strict_scorecard.py`。仅有标准库时可直接执行当前三个无参函数。

~~~sh
python -B -c "import runpy; ns=runpy.run_path('tests/test_strict_scorecard.py'); tests=[fn for k,fn in ns.items() if k.startswith('test_')]; assert len(tests)==3; [fn() for fn in tests]; print('strict scorecard OK:',len(tests))"
~~~

新实验优先保留原基线，添加一个可区分新旧行为的最小测试。例如隔离动态需求时，只改变重要性因子，保持能力、适配、证据中心化和可靠性权重不变。现有 Static-Demand 同时改变多项，不能单独回答此问题。

## 6. 交接格式

提交工作说明时，给出目标与基线、变更文件及原因、输入版本或配置、实际运行命令、通过和失败数量、产物路径、已知限制与下一项可验证问题。实验另记模型绑定、预算、初始化、缓存来源、有效运行数、配对数和排除原因。明确区分规格自检、Oracle 测试、历史明细复算和真实模型复跑。没有运行的步骤标为未运行。
